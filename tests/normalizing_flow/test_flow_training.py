"""Numerical, state-transition, and integration tests for shared flow fitting."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpsmc.normalizing_flow import training
from jaxpsmc.normalizing_flow.diagnostics import FIT_FIELDS


class _Translation(NamedTuple):
    shift: jax.Array

    @property
    def config(self):
        return SimpleNamespace(n_dim=1)

    def transform_and_log_det(self, x):
        return x + self.shift, jnp.zeros(x.shape[:-1], x.dtype)

    def inverse_and_log_det(self, z):
        return z - self.shift, jnp.zeros(z.shape[:-1], z.dtype)


def _initial(effective=1, *, diagnostics=False):
    state = training.FlowFitState.initial(_Translation(jnp.float32(0)), effective)
    if diagnostics:
        state = state._replace(
            diagnostics=jnp.full(len(FIT_FIELDS), jnp.nan, jnp.float32)
        )
    return state


def _constant_gradient(flow, particles, weights, key):
    # Negative unit gradient yields a +0.001 Adam step. Positive holdout
    # coordinates make each step worse, so early stopping keeps epoch one.
    return -flow.shift


def _nonfinite_gradient(flow, particles, weights, key):
    return flow.shift * jnp.float32(jnp.nan)


def _weighted_gradient(flow, particles, weights, key):
    intensity = jax.random.uniform(key, (), dtype=jnp.float32)
    return -flow.shift * (weights @ particles[:, 0] / weights.sum() + intensity)


def _project(flow):
    return _Translation(jnp.minimum(flow.shift, jnp.float32(0.0004)))


def _fit(state, particles, weights, *, iteration=0, beta=0.5, n_active=1, **kwargs):
    return training.refresh_flow(
        state,
        particles,
        weights,
        jax.random.PRNGKey(29),
        iteration=iteration,
        beta=beta,
        n_active=n_active,
        patience=1,
        batch_loss=kwargs.pop("batch_loss", _constant_gradient),
        **kwargs,
    )


def test_initial_fit_state():
    state = _initial(9)
    assert not state.fitted
    assert state.fit_ok
    assert state.initial_n_effective.dtype == jnp.int32
    assert int(state.initial_n_effective) == 9
    assert int(state.last_fit_epochs) == 0
    assert state.diagnostics is None


@pytest.mark.parametrize(
    ("effective", "count", "expected"),
    [(1, 7, 1), (120, 3, 1), (120, 7, 3), (7, 120, 3), (10000, 3000, 512)],
)
def test_logical_batch_size(effective, count, expected):
    assert jax.jit(training._logical_batch_size)(effective, count) == expected


@pytest.mark.parametrize(
    ("losses", "patience", "limit", "selected", "epochs", "finite", "best_epoch"),
    [
        ((5, 2, 2, 3, 1), 2, 5, 2, 4, True, 2),
        ((5, 2, 3), 5, 3, 3, 3, True, 2),
        ((5, 2, 3), 1, 3, 2, 3, True, 2),
        ((5, 2, np.nan, 1), 3, 4, 3, 3, False, 2),
        ((5, -np.inf, 3), 3, 3, 2, 2, False, 2),
    ],
)
def test_epoch_policy_tracks_current_iterate_and_checkpoint(
    losses,
    patience,
    limit,
    selected,
    epochs,
    finite,
    best_epoch,
):
    values = jnp.asarray(losses, dtype=jnp.float32)

    def epoch(index, flow, moments):
        return flow + moments, moments, values[index]

    start = (jnp.int32(0), jnp.int32(1), epoch, patience, jnp.float32, limit)
    actual = training._select_epochs(*start)
    assert tuple(value.item() for value in actual) == (
        selected,
        epochs,
        finite,
        best_epoch,
    )
    assert tuple(value.item() for value in training._run_epochs(*start)) == (
        selected,
        epochs,
        finite,
    )


@pytest.mark.parametrize("projected", [False, True])
def test_refresh_uses_fixed_positive_split_and_keeps_best_map(projected):
    x = jnp.array([[0.5], [np.nan], [1.25], [2], [np.inf], [0.75], [3]], jnp.float32)
    weights = jnp.array([2, 0, 3, 1, 0, 7, 5], jnp.float32)
    kwargs = {"project": _project} if projected else {}
    result = _fit(_initial(diagnostics=True), x, weights, **kwargs)
    assert result.fitted and result.fit_ok
    assert int(result.last_fit_epochs) == 2
    # Two singleton optimizer updates occur per epoch for five positive rows.
    expected_shift = 0.0004 if projected else 0.002
    np.testing.assert_allclose(result.flow.shift, expected_shift, rtol=3e-5)

    split_key, _ = jax.random.split(jax.random.PRNGKey(29))
    order = np.asarray(jax.random.permutation(split_key, len(weights)))
    order = order[np.asarray(weights)[order] > 0]
    train, valid = order[:2], order[2:]
    stats = dict(zip(FIT_FIELDS, np.asarray(result.diagnostics), strict=True))
    assert (stats["train_rows"], stats["valid_rows"]) == (2, 3)
    assert (stats["best_epoch"], stats["stop_epoch"]) == (1, 2)
    for label, indices in (("train", train), ("valid", valid)):
        mass = np.asarray(weights)[indices].astype(np.float64)
        np.testing.assert_allclose(
            stats[label + "_ess"], mass.sum() ** 2 / (mass @ mass), rtol=2e-6
        )
        np.testing.assert_allclose(
            stats[label + "_max_weight"], mass.max() / mass.sum(), rtol=2e-6
        )
    for label, shift in (("previous", 0), ("fitted", expected_shift)):
        coordinates = np.asarray(x, dtype=np.float64)[valid, 0] + shift
        nll = np.average(
            0.5 * (coordinates**2 + np.log(2 * np.pi)),
            weights=np.asarray(weights)[valid],
        )
        np.testing.assert_allclose(stats[label + "_nll"], nll, rtol=2e-6)


def _check_partition(state, particles, weights, rows, n_train):
    # The objective depends on this initialization so leaking a holdout row
    # or a zero-mass padding row changes the selected parameters.
    slots = jnp.arange(rows.shape[0])
    train = slots < n_train
    values = particles[rows, 0]
    mass = jnp.where(train, weights[rows], 0)
    return _Translation(jnp.sum(jnp.where(train, values, 0) * mass) / mass.sum())


def test_prepare_receives_weighted_training_rows_only():
    x = jnp.array([[0.5], [np.nan], [1.25], [2], [np.inf], [0.75], [3]], jnp.float32)
    weights = jnp.array([2, 0, 3, 1, 0, 7, 5], jnp.float32)
    result = _fit(_initial(), x, weights, prepare=_check_partition)
    assert result.fit_ok
    split_key, _ = jax.random.split(jax.random.PRNGKey(29))
    order = np.asarray(jax.random.permutation(split_key, len(weights)))
    order = order[np.asarray(weights)[order] > 0][:2]
    expected = np.average(np.asarray(x)[order, 0], weights=np.asarray(weights)[order])
    np.testing.assert_allclose(result.flow.shift, expected + 0.002, rtol=2e-6)


def test_padded_minibatches_match_hand_computed_adam_updates():
    x = np.linspace(0.05, 0.9, 13, dtype=np.float32).reshape(-1, 1)
    weights = np.arange(1, 14, dtype=np.float32)
    weights[[1, 8]] = 0
    x[weights == 0] = np.nan
    result = _fit(_initial(4), x, weights, batch_loss=_weighted_gradient)
    assert result.fit_ok
    assert int(result.last_fit_epochs) == 2

    split_key, epoch_key = jax.random.split(jax.random.PRNGKey(29))
    permutation = np.asarray(jax.random.permutation(split_key, len(weights)))
    training_rows = permutation[weights[permutation] > 0][:5]
    train_key, _, noise_key = jax.random.split(jax.random.fold_in(epoch_key, 0), 3)
    permutation = np.asarray(jax.random.permutation(train_key, 6))
    shuffled = training_rows[permutation[permutation < len(training_rows)]]
    first_moment = second_moment = expected_shift = 0.0
    for batch_id, start in enumerate(range(0, len(shuffled), 2)):
        rows = shuffled[start : start + 2]
        noise = float(
            jax.random.uniform(
                jax.random.fold_in(noise_key, batch_id), (), dtype=jnp.float32
            )
        )
        gradient = -min(1.0, np.average(x[rows, 0], weights=weights[rows]) + noise)
        first_moment = 0.9 * first_moment + 0.1 * gradient
        second_moment = 0.999 * second_moment + 0.001 * gradient**2
        step = batch_id + 1
        mean = first_moment / (1 - 0.9**step)
        variance = second_moment / (1 - 0.999**step)
        expected_shift -= 0.001 * mean / (np.sqrt(variance) + 1e-8)
    np.testing.assert_allclose(result.flow.shift, expected_shift, rtol=3e-5)


@pytest.mark.parametrize(
    ("iteration", "beta", "due"), [(1, 0.5, False), (3, 0.5, True), (1, 1.0, True)]
)
def test_fitted_refresh_respects_schedule_and_forces_terminal_fit(iteration, beta, due):
    state = _initial(12)._replace(
        fitted=jnp.asarray(True), last_fit_epochs=jnp.int32(17)
    )
    x = jnp.array([[1], [2]], jnp.float32)
    result = _fit(
        state, x, jnp.ones(2, jnp.float32), iteration=iteration, beta=beta, n_active=2
    )
    assert result.fit_ok and result.fitted
    assert int(result.last_fit_epochs) == (2 if due else 17)
    np.testing.assert_allclose(result.flow.shift, 0.001 if due else 0.0, rtol=3e-5)


@pytest.mark.parametrize(
    ("weight_values", "coordinates", "effective", "n_active", "ok"),
    [
        ([1], [2], 1, 1, True),
        ([0, 1], [np.nan, 2], 1, 1, True),
        ([0, 0], [np.nan, np.inf], 1, 1, True),
        ([-1, 1], [1, 2], 1, 1, False),
        ([np.inf, 1], [1, 2], 1, 1, False),
        ([np.nan, 1], [1, 2], 1, 1, False),
        ([1, 1], [1, np.inf], 1, 1, False),
        ([1, 1], [1, 2], 0, 1, False),
        ([1, 1], [1, 2], 1, 0, False),
    ],
)
def test_invalid_or_insufficient_rows_preserve_previous_map(
    weight_values,
    coordinates,
    effective,
    n_active,
    ok,
):
    state = _initial(effective)._replace(last_fit_epochs=jnp.int32(7))
    x = jnp.asarray(coordinates, jnp.float32).reshape(-1, 1)
    result = _fit(state, x, jnp.asarray(weight_values, jnp.float32), n_active=n_active)
    assert bool(result.fit_ok) is ok
    assert not result.fitted
    assert result.flow == state.flow
    assert int(result.last_fit_epochs) == 7


@pytest.mark.parametrize("fitted", [False, True])
def test_nonfinite_optimizer_step_rolls_back_map(fitted):
    state = _initial()._replace(
        flow=_Translation(jnp.float32(0.25)), fitted=jnp.asarray(fitted)
    )
    x = jnp.array([[1], [2]], jnp.float32)
    result = _fit(state, x, jnp.ones(2, jnp.float32), batch_loss=_nonfinite_gradient)
    assert not result.fit_ok
    assert bool(result.fitted) is fitted
    assert result.flow == state.flow
    assert int(result.last_fit_epochs) == 1


@pytest.mark.parametrize(
    ("particles", "weights", "error", "message"),
    [
        (jnp.ones(2, jnp.float32), jnp.ones(2, jnp.float32), ValueError, "matrix"),
        (jnp.ones((2, 2), jnp.float32), jnp.ones(2, jnp.float32), ValueError, "n_dim"),
        (
            jnp.ones((2, 1), jnp.float32),
            jnp.ones((2, 1), jnp.float32),
            ValueError,
            "one entry",
        ),
        (
            jnp.empty((0, 1), jnp.float32),
            jnp.empty(0, jnp.float32),
            ValueError,
            "positive capacity",
        ),
        (
            jnp.ones((2, 1), jnp.float16),
            jnp.ones(2, jnp.float32),
            TypeError,
            "float32/float64",
        ),
        (
            jnp.ones((2, 1), jnp.float32),
            jnp.ones(2, jnp.int32),
            TypeError,
            "floating-point",
        ),
    ],
)
def test_refresh_rejects_invalid_static_inputs(particles, weights, error, message):
    with pytest.raises(error, match=message):
        _fit(_initial(), particles, weights)
