"""Numerical and schema tests for the device-side flow diagnostics."""

from typing import NamedTuple
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpsmc.normalizing_flow import diagnostics as diag


class _Affine(NamedTuple):
    scale: jax.Array
    shift: jax.Array
    inverse_offset: float = 0.0
    inverse_ld_offset: float = 0.0

    @property
    def bijection(self):
        return self

    def transform_and_log_det(self, x, condition=None):
        shift = self.shift if condition is None else self.shift + condition
        return x * self.scale + shift, jnp.broadcast_to(
            jnp.log(jnp.abs(self.scale)).sum(), x.shape[:-1]
        )

    def inverse_and_log_det(self, z, condition=None):
        shift = self.shift if condition is None else self.shift + condition
        return (z - shift) / self.scale + self.inverse_offset, jnp.broadcast_to(
            -jnp.log(jnp.abs(self.scale)).sum() + self.inverse_ld_offset, z.shape[:-1]
        )


class _Fit(NamedTuple):
    fitted: jax.Array
    flow: _Affine


class _Sinh:
    @property
    def bijection(self):
        return self

    def transform_and_log_det(self, x, condition):
        return jnp.sinh(x) + condition, jnp.log(jnp.cosh(x)).sum()

    def inverse_and_log_det(self, z, condition):
        x = jnp.arcsinh(z - condition)
        return x, -jnp.log(jnp.cosh(x)).sum() + 0.125


class _History(NamedTuple):
    x: jax.Array
    t: jax.Array


def _weighted_summary(values, weights):
    values, weights = np.asarray(values), np.asarray(weights, dtype=np.float64)
    keep = weights > 0
    result = np.full((4, values.shape[1]), np.nan)
    if not keep.any():
        return result
    values, weights = values[keep], weights[keep]
    for i, column in enumerate(values.T):
        if np.isfinite(column).all():
            order = np.argsort(column)
            cumulative = np.cumsum(weights[order])
            positions = np.searchsorted(
                cumulative, cumulative[-1] * np.array([0.05, 0.5, 0.95])
            )
            result[:, i] = [
                np.average(column, weights=weights),
                *column[order][positions],
            ]
    return result


def _assert_close(actual, expected, **kwargs):
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=3e-6, **kwargs)


def test_summary_matches_weighted_empirical_cdf_and_masks_inactive_rows():
    x = jnp.array(
        [[5, 1], [np.nan, np.inf], [1, 3], [8, -2], [-4, 0], [5, 2]], dtype=jnp.float32
    )
    weights = jnp.array([3, 0, 8, 1, -1, 4], dtype=x.dtype)

    # Nonlinear observable and different sorting order in each column.
    def observe(rows):
        return jnp.stack((rows[:, 0], rows[:, 1] ** 2), axis=1)

    summary = jax.jit(lambda values, mass: diag.summary(observe, values, mass))
    expected = _weighted_summary(observe(x), weights)
    assert expected[2, 0] == 1  # CDF hits 0.5 exactly; choose the lower value.
    _assert_close(summary(x, weights), expected)
    _assert_close(summary(x, weights * 7), expected)
    ordering = jnp.array([3, 1, 5, 2, 0, 4])
    _assert_close(summary(x[ordering], weights[ordering]), expected)


def test_summary_marks_only_nonfinite_observable_columns_and_handles_no_mass():
    x = jnp.array([[1, 4], [np.nan, 2], [3, np.inf]], dtype=jnp.float32)
    assert diag.coordinates(x) is x
    weights = jnp.array([2, 1, 0], dtype=x.dtype)
    _assert_close(
        diag.summary(diag.coordinates, x, weights),
        _weighted_summary(x, weights),
        equal_nan=True,
    )
    result = diag.summary(diag.coordinates, x, jnp.zeros_like(weights))
    assert result.shape == (4, 2)
    assert np.isnan(result).all()


def _responsibilities(rows):
    return jax.nn.one_hot(rows[:, 0].astype(jnp.int32), 3, dtype=jnp.float32)


_responsibilities.component_responsibilities = True


def test_region_counts_are_endpoint_entries_and_exits():
    before = jnp.array([[0], [0], [1], [2], [2]])
    after = jnp.array([[1], [0], [2], [0], [2]])
    counts = jax.jit(lambda a, b: diag.region_counts(_responsibilities, a, b))(
        before, after
    )
    np.testing.assert_array_equal(counts, [[1, 1, 1], [1, 1, 1]])
    assert counts.dtype == jnp.int32
    stationary = diag.region_counts(_responsibilities, before, before)
    np.testing.assert_array_equal(stationary, np.zeros((2, 3), dtype=np.int32))
    asymmetric = diag.region_counts(_responsibilities, before, jnp.zeros_like(before))
    np.testing.assert_array_equal(asymmetric, [[3, 0, 0], [0, 1, 2]])
    assert diag.region_counts(diag.coordinates, before, after).shape == (2, 0)


def test_round_trip_uses_maximum_relative_coordinate_error():
    x = jnp.array([[0, 99], [-3, -9], [0, 0]], dtype=jnp.float32)
    back = jnp.array([[0.25, 109], [-2, -6], [0, 0]], dtype=x.dtype)
    _assert_close(jax.jit(diag.round_trip)(x, back), [0.25, 0.3, 0])


def _nll(flow, x):
    d = x.shape[1]
    if flow is None:
        return np.sum(x**2, axis=1) / (2 * d) + np.log(2 * np.pi) / 2
    scale, shift = np.asarray(flow.scale), np.asarray(flow.shift)
    z = x * scale + shift
    return _nll(None, z) - np.log(np.abs(scale)).sum() / d


@pytest.mark.parametrize(("count", "old_fitted"), [(513, True), (7, False), (2, False)])
def test_fit_stats_matches_weighted_split_and_streamed_holdout(count, old_fitted):
    # 513 rows give an odd split and a 257-row validation set across two chunks.
    n = 532
    x = np.stack((np.linspace(-2, 2, n), np.cos(np.arange(n) / 17)), axis=1).astype(
        np.float32
    )
    rows = np.random.default_rng(414).permutation(n).astype(np.int32)
    weights = (np.arange(n) % 11 + 1).astype(np.float32)
    holdout = rows[count // 2 : count]
    x[holdout[-1]], weights[holdout[-1]] = [8, -5], 4000
    x[rows[count:]], weights[rows[count:]] = np.nan, 10000
    old = _Fit(
        jnp.asarray(old_fitted),
        _Affine(
            jnp.array([0.5, -1.5], jnp.float32), jnp.array([0.4, 0.8], jnp.float32)
        ),
    )
    new = _Affine(
        jnp.array([1.3, -0.6], jnp.float32),
        jnp.array([-0.4, 0.2], jnp.float32),
        0.025,
        0.125,
    )
    actual = jax.jit(diag.fit_stats)(old, new, x, weights, rows, count, 4, 9)
    assert actual.shape == (len(diag.FIT_FIELDS),)
    result = dict(zip(diag.FIT_FIELDS, np.asarray(actual), strict=True))

    train_weights = weights[rows[: count // 2]].astype(np.float64)
    valid_weights = weights[holdout].astype(np.float64)
    expected = {
        "train_rows": count // 2,
        "valid_rows": len(holdout),
        "best_epoch": 4,
        "stop_epoch": 9,
        "checked": min(32, len(holdout)),
        "nonfinite": 0,
        "logdet_max": 0.125,
    }
    for group, mass in (("train", train_weights), ("valid", valid_weights)):
        expected[group + "_ess"] = mass.sum() ** 2 / np.dot(mass, mass)
        expected[group + "_max_weight"] = mass.max() / mass.sum()
    validation = x[holdout].astype(np.float64)
    expected["previous_nll"] = np.average(
        _nll(old.flow if old_fitted else None, validation), weights=valid_weights
    )
    expected["fitted_nll"] = np.average(_nll(new, validation), weights=valid_weights)
    err = np.max(0.025 / (1 + np.abs(validation[:32])), axis=1)
    expected["roundtrip_p99"] = np.percentile(err, 99)
    expected["roundtrip_max"] = err.max()
    assert set(result) == set(expected)
    for field, value in expected.items():
        _assert_close(result[field], value, err_msg=field)


@pytest.mark.parametrize(
    ("delayed", "nonfinite_on_exact_row"),
    [(False, False), (True, False), (True, True)],
)
def test_mutation_stats_rebuild_ratios_and_aggregate_audit_fields(
    delayed, nonfinite_on_exact_row
):
    u = np.arange(20, dtype=np.float32).reshape(10, 2) / 10
    step = np.array([0.25, -0.5], dtype=np.float32)
    proposal = u + step
    proposal[9, 0] = np.nan  # Counted globally, outside the eight-walker audit.
    condition = jnp.float32(0.125)
    theta = np.sinh(u) + np.float32(condition)
    proposed = np.sinh(proposal) + np.float32(condition)
    target = -np.sum(u**2, axis=1)
    proposed_target = -np.sum(proposal**2, axis=1)
    proposed_target[3] = -np.inf

    def reference(z):
        return -0.25 * jnp.sum(z**2, axis=1)

    expected = (
        proposed_target
        - target
        + 0.25 * np.sum(proposed**2 - theta**2, axis=1)
        - np.log(np.cosh(proposal)).sum(axis=1)
        + np.log(np.cosh(u)).sum(axis=1)
    )
    kernel = expected.copy()
    kernel[0] += 0.25
    kernel[3] = np.inf
    kernel[8] += 100
    stage = expected.copy()
    stage[1] -= 0.5
    accepted = jnp.array(
        [True, False, True, False, False, False, True, False, False, False]
    )
    eligible = jnp.arange(10) != 9
    preaccepted = jnp.arange(10) < 7
    flow = _Sinh()
    previous = jnp.array(
        [2, 1, 2, 1, 1, 0, 0.25, 2, 1, 0.1, 0.1, 0.02, 0.05], dtype=jnp.float32
    )
    audited_kernel = kernel.copy()
    if delayed:
        audited_kernel[7] = np.inf  # Screened out before exact evaluation.
    if nonfinite_on_exact_row:
        audited_kernel[6] = np.inf  # Passed screening and must be audited.
    actual = jax.jit(
        lambda da, ratios: diag.mutation_stats(
            previous,
            accepted,
            eligible,
            preaccepted,
            da,
            stage,
            u,
            proposal,
            theta,
            proposed,
            target,
            proposed_target,
            reference,
            ratios,
            flow,
            condition,
        )
    )(delayed, audited_kernel)
    expected_totals = np.asarray(previous[:9]) + np.array(
        [
            10,
            3,
            7 if delayed else 9,  # Exact likelihood rows.
            9 * delayed,  # Surrogate likelihood rows.
            7,
            1,
            3 * (step @ step),
            6 if delayed else 7,  # Walkers audited with finite targets.
            int(nonfinite_on_exact_row),
        ]
    )
    expected_maxima = [
        np.inf if nonfinite_on_exact_row else 0.25,
        0.5 if delayed else 0.1,
        0.02,
        0.125,
    ]
    assert actual.shape == (len(diag.MUT_FIELDS),)
    _assert_close(actual, np.r_[expected_totals, expected_maxima])


def test_stage_stats_population_order_history_weight_and_regions():
    state = _History(
        jnp.array([[[0], [1]], [[2], [0]]], dtype=jnp.float32), jnp.int32(2)
    )
    old_mass = jnp.array([1, 2, 0, 1], dtype=jnp.float32)
    next_mass = jnp.array([1, 0, 5, 2], dtype=jnp.float32)

    def history_weights(received, *, beta_final, normalize):
        assert received is state
        assert normalize
        mass = old_mass if beta_final == 0.25 else next_mass
        return jnp.where(mass > 0, jnp.log(mass), 100.0), jnp.float32(0), mass > 0

    rw = {
        "weights": jnp.array([0.35, 0.15, 0.5], jnp.float32),
        "beta": 0.75,
        "idx": jnp.array([0, 2, 3]),
        "x": state.x.reshape(4, 1)[jnp.array([0, 2, 3])],
    }
    rs = {"x": jnp.array([[0], [2], [2]], dtype=jnp.float32)}
    moved = {"x": jnp.array([[1], [0], [2]], dtype=jnp.float32), "logl": jnp.zeros(3)}
    fit = jnp.arange(len(diag.FIT_FIELDS), dtype=jnp.float32)
    mutation = jnp.arange(len(diag.MUT_FIELDS), dtype=jnp.float32)
    with patch.object(
        diag, "compute_logw_and_logz_jax", side_effect=history_weights
    ) as compute:
        record = diag.stage_stats(
            _responsibilities, state, 0.25, rw, rs, moved, mutation, fit
        )
    assert [call.kwargs["beta_final"] for call in compute.call_args_list] == [
        0.25,
        0.75,
    ]
    history_x = state.x.reshape(4, 1)
    expected = [
        _weighted_summary(_responsibilities(x), w)
        for x, w in (
            (history_x, old_mass),
            (history_x, next_mass),
            (rw["x"], rw["weights"]),
            (rs["x"], np.ones(3)),
            (moved["x"], np.ones(3)),
        )
    ]
    _assert_close(record["population"], expected)
    _assert_close(record["history_weight"], 0.35)
    assert record["beta"] == 0.75
    np.testing.assert_array_equal(record["region_counts"], [[1, 1, 0], [1, 0, 1]])
    np.testing.assert_array_equal(record["fit"], fit)
    np.testing.assert_array_equal(record["mutation"], mutation)


@pytest.mark.parametrize("observe", [diag.coordinates, _responsibilities])
def test_empty_and_failed_stage_have_consistent_trace_schema(observe):
    x = jnp.zeros((4, 2), jnp.float32)
    fit = jnp.arange(len(diag.FIT_FIELDS), dtype=x.dtype)
    empty = jax.jit(lambda a: diag.empty_stage(observe, a))(x)
    failed = diag.failed_stage(observe, x, jnp.float32(0.3), fit)
    assert (
        set(empty)
        == set(failed)
        == {"beta", "population", "mutation", "fit", "region_counts", "history_weight"}
    )
    n = 3 if observe is _responsibilities else 2
    assert empty["population"].shape == (5, 4, n)
    assert empty["fit"].shape == fit.shape
    assert empty["mutation"].shape == (len(diag.MUT_FIELDS),)
    for key in ("beta", "population", "mutation", "fit", "history_weight"):
        assert empty[key].dtype == x.dtype
        assert np.isnan(empty[key]).all()
    assert empty["region_counts"].shape == (2, 3 if observe is _responsibilities else 0)
    assert empty["region_counts"].dtype == jnp.int32
    assert np.count_nonzero(empty["region_counts"]) == 0
    _assert_close(failed["beta"], 0.3)
    np.testing.assert_array_equal(failed["fit"], fit)
    for key in ("population", "mutation", "history_weight", "region_counts"):
        np.testing.assert_array_equal(failed[key], empty[key])

    error = diag.FlowFitError(failed)
    assert isinstance(error, FloatingPointError)
    assert error.trace is failed
    assert "before mutation" in str(error)
