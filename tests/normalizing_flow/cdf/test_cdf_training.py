"""Unit tests for the CDFlow-specific training callbacks and refresh routing."""

import unittest
from typing import NamedTuple
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpsmc.normalizing_flow.cdf import training
from jaxpsmc.normalizing_flow.cdf.config import CDFlowConfig
from jaxpsmc.normalizing_flow.cdf.model import CDFlow


class _State(NamedTuple):
    """Minimal pytree implementing the state interface used by this module."""

    flow: CDFlow
    fitted: jax.Array
    initial_n_effective: jax.Array
    fit_ok: jax.Array


def _state(dimension=2, steps=2, fitted=False):
    flow = CDFlow.initialize(
        CDFlowConfig(n_dim=dimension, n_steps=steps, hidden_width=3),
        jax.random.PRNGKey(17),
    )
    return _State(flow, jnp.asarray(fitted), jnp.float32(4), jnp.asarray(False))


class TestCDFTraining(unittest.TestCase):
    def assert_same_parameters(self, actual, expected):
        self.assertEqual(actual.config, expected.config)
        self.assertEqual(
            jax.tree.structure(actual.params), jax.tree.structure(expected.params)
        )
        for actual_leaf, expected_leaf in zip(
            jax.tree.leaves(actual.params),
            jax.tree.leaves(expected.params),
            strict=True,
        ):
            np.testing.assert_array_equal(actual_leaf, expected_leaf)

    @staticmethod
    def check_weighted_loss(scale):
        flow = _state(dimension=1, steps=1).flow
        params = flow.params
        # z = -3 * (2*x + 0.25), with log|dz/dx| = log(6).
        flow = CDFlow(
            flow.config,
            params._replace(
                log_scale=jnp.array([[np.log(2)]], dtype=jnp.float32),
                shift=jnp.array([[0.25]], dtype=jnp.float32),
                diagonal=jnp.array([[[-3.0], [1.0]]], dtype=jnp.float32),
                real=jnp.ones_like(params.real),
            ),
        )
        repeats = 16
        x = jnp.tile(
            jnp.array([[-0.5], [3.5], [1.25]], dtype=jnp.float32), (repeats, 1)
        )
        key = jax.random.PRNGKey(0)
        z = -3 * (2 * np.asarray(x, dtype=np.float64)[:, 0] + 0.25)
        probabilities = np.tile([0.25, 0.0, 0.75], repeats) / repeats
        expected = 1000 * np.dot(probabilities, 0.5 * z**2 - np.log(6))
        expected_gradient = (1000 * probabilities * z * -6)[:, None]

        def objective(particles, weights):
            return training._batch_loss(flow, particles, weights, key)

        evaluate = jax.jit(jax.value_and_grad(objective))
        # At 1e37 the individual weights are finite but their raw sum overflows.
        weights = jnp.tile(jnp.array([1.0, 0.0, 3.0], dtype=jnp.float32), repeats)
        loss, gradient = evaluate(x, weights * np.float32(scale))
        assert loss.shape == ()
        np.testing.assert_allclose(loss, expected, rtol=3e-6)
        np.testing.assert_allclose(gradient, expected_gradient, rtol=3e-6, atol=1e-6)

    def test_weighted_gaussian_loss_and_coordinate_gradient(self):
        for scale in (1.0, 1e-30, 1e30):
            with self.subTest(scale=scale):
                self.check_weighted_loss(scale)

    @pytest.mark.xfail(
        reason="JAX 0.12.1 CPU JIT can return zero when the raw float32 mass sum overflows",
        raises=AssertionError,
        strict=False,
    )
    def test_weight_normalization_survives_raw_float32_mass_overflow(self):
        self.check_weighted_loss(1e37)

    def test_prepare_matches_stagewise_weighted_reference_and_ignores_holdout(self):
        state = _state()
        x = jnp.array(
            [[2, 7], [np.nan, np.inf], [4, -3], [-2, 1], [np.inf, np.nan], [9, 2]],
            dtype=jnp.float32,
        )
        weights = jnp.array([2, np.nan, 5, 3, np.inf, 9], dtype=jnp.float32)
        rows = jnp.array([3, 0, 1, 2, 4, 5])
        # Only rows 3 and 0 train. Row 1 would occupy the padded slot if gathered.
        prepare = jax.jit(training._prepare)
        result = prepare(state, x, weights, rows, jnp.int32(2))
        changed_x = x.at[jnp.array([1, 2, 4, 5])].set(-1e6)
        changed_weights = weights.at[jnp.array([1, 2, 4, 5])].set(1e30)
        self.assert_same_parameters(
            result, prepare(state, changed_x, changed_weights, rows, jnp.int32(2))
        )

        values = np.asarray(x)[[3, 0]].astype(np.float64)
        mass = np.array([3, 2], dtype=np.float64)
        for i in range(state.flow.config.n_steps):
            mean = np.average(values, axis=0, weights=mass)
            denominator = mass.sum() - (mass @ mass) / mass.sum()
            variance = (
                np.sum(mass[:, None] * (values - mean) ** 2, axis=0) / denominator
            )
            scale = np.sqrt(variance) + 1e-6
            np.testing.assert_allclose(
                result.params.log_scale[i], -np.log(scale), rtol=2e-5, atol=3e-6
            )
            np.testing.assert_allclose(
                result.params.shift[i], -mean / scale, rtol=2e-5, atol=3e-6
            )
            params = jax.tree.map(lambda a, i=i: a[i : i + 1], state.flow.params)
            params = params._replace(
                log_scale=jnp.asarray(-np.log(scale)[None, :], dtype=jnp.float32),
                shift=jnp.asarray((-mean / scale)[None, :], dtype=jnp.float32),
            )
            single_step = CDFlow(
                CDFlowConfig(n_dim=2, n_steps=1, hidden_width=3), params
            )
            values = np.asarray(
                single_step.transform_and_log_det(values.astype(np.float32))[0],
                dtype=np.float64,
            )

        for field in ("diagonal", "real", "imag", "first", "hidden", "output"):
            for actual, original in zip(
                jax.tree.leaves(getattr(result.params, field)),
                jax.tree.leaves(getattr(state.flow.params, field)),
                strict=True,
            ):
                np.testing.assert_array_equal(actual, original)

    def test_actnorm_weight_correction_survives_skew_and_constant_coordinate(self):
        state = _state(steps=1)
        x = jnp.array(
            [[0, 4], [2, 4], [np.nan, np.nan], [np.nan, np.nan]], dtype=jnp.float32
        )
        weights = jnp.array([1, 1e-9, 0, 0], dtype=jnp.float32)
        flow = training._prepare(state, x, weights, jnp.arange(4), jnp.int32(2))
        # With two positively weighted samples the unbiased variance is (a-b)^2/2.
        std = np.sqrt([2.0, 0.0]) + 1e-6
        mean = np.array([2e-9 / (1 + 1e-9), 4.0])
        np.testing.assert_allclose(flow.params.log_scale[0], -np.log(std), rtol=2e-6)
        np.testing.assert_allclose(
            flow.params.shift[0], -mean / std, rtol=2e-6, atol=1e-12
        )

    def test_prepare_preserves_fitted_flow_even_with_nonfinite_particles(self):
        state = _state(fitted=True)
        x = jnp.full((4, 2), jnp.nan, dtype=jnp.float32)
        weights = jnp.zeros(4, dtype=jnp.float32)
        result = jax.jit(training._prepare)(
            state, x, weights, jnp.arange(4), jnp.int32(2)
        )
        self.assert_same_parameters(result, state.flow)

    def test_refresh_defers_first_fit_and_validates_only_positive_rows(self):
        state = _state(dimension=3)
        x = jnp.ones((5, 3), dtype=jnp.float32).at[3, 0].set(jnp.nan)
        weights = jnp.array([1, 2, 3, 0, 0], dtype=jnp.float32)
        key = jax.random.PRNGKey(41)

        def delegated(previous, *args, **kwargs):
            # A visible runtime marker distinguishes the branches under JAX tracing.
            return previous._replace(
                fitted=jnp.asarray(True), fit_ok=jnp.asarray(False)
            )

        with patch.object(training, "refresh_flow", delegated):
            refresh = jax.jit(training.refresh_cdf.__wrapped__)
            for name, previous, particles, mass, active, expected in (
                ("ignore inactive NaN", state, x, weights, 3, True),
                ("active NaN", state, x.at[0, 0].set(jnp.nan), weights, 3, False),
                ("negative mass", state, x, weights.at[4].set(-1), 3, False),
                ("NaN mass", state, x, weights.at[4].set(jnp.nan), 3, False),
                ("infinite mass", state, x, weights.at[2].set(jnp.inf), 3, False),
                (
                    "zero effective size",
                    state._replace(initial_n_effective=jnp.float32(0)),
                    x,
                    weights,
                    3,
                    False,
                ),
                ("zero active count", state, x, weights, 0, False),
            ):
                with self.subTest(case=name):
                    result = refresh(
                        previous,
                        particles,
                        mass,
                        key,
                        iteration=0,
                        beta=0.4,
                        n_active=active,
                    )
                    self.assertFalse(result.fitted)
                    self.assertEqual(bool(result.fit_ok), expected)
                    np.testing.assert_array_equal(
                        result.initial_n_effective, previous.initial_n_effective
                    )
                    self.assert_same_parameters(result.flow, previous.flow)

    def test_refresh_delegates_at_four_positive_rows_and_when_already_fitted(self):
        state = _state(dimension=3)
        x = jnp.ones((5, 3), dtype=jnp.float32)
        weights = jnp.array([1, 1, 1, 1, 0], dtype=jnp.float32)
        key = jax.random.PRNGKey(41)

        def delegated(
            previous,
            particles,
            mass,
            rng,
            *,
            iteration,
            beta,
            n_active,
            patience,
            batch_loss,
            prepare,
            project,
        ):
            self.assertEqual(patience, 4)
            self.assertIs(batch_loss, training._batch_loss)
            self.assertIs(prepare, training._prepare)
            self.assertIs(project, CDFlow.normalize_mixer)
            np.testing.assert_array_equal(particles, x)
            np.testing.assert_array_equal(mass, expected_weights)
            np.testing.assert_array_equal(rng, key)
            self.assertEqual((iteration, beta, n_active), (7, 0.5, 4))
            return previous._replace(
                fit_ok=jnp.asarray(False), fitted=jnp.asarray(True)
            )

        expected_weights = weights
        with patch.object(training, "refresh_flow", delegated), jax.disable_jit():
            first = training.refresh_cdf(
                state, x, weights, key, iteration=7, beta=0.5, n_active=4
            )
            self.assertFalse(first.fit_ok)
            self.assertTrue(first.fitted)
            fitted = state._replace(fitted=jnp.asarray(True))
            expected_weights = weights.at[3].set(0)
            warm = training.refresh_cdf(
                fitted, x, expected_weights, key, iteration=7, beta=0.5, n_active=4
            )
            self.assertFalse(warm.fit_ok)
            self.assertTrue(warm.fitted)
