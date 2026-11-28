"""Numerical and delegation tests for the vector NFM-D training objective."""

from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpsmc.normalizing_flow.nfm import training
from jaxpsmc.normalizing_flow.nfm.config import NFMConfig
from jaxpsmc.normalizing_flow.nfm.model import NFMFlow


class _AnalyticEncoder:
    """Time-dependent affine map with a known full-event log determinant."""

    def __init__(self, s_max):
        self.config = NFMConfig(3, 8, 1, 1, s_max=s_max)

    def encode(self, source, times):
        log_scale = times[:, None] + jnp.array([-0.4, 0.05, 0.3], dtype=source.dtype)
        shift = times[:, None] * jnp.array([0.7, -0.2, 0.4], dtype=source.dtype)
        return source * jnp.exp(log_scale) + shift, log_scale.sum(axis=-1)


def _weighted_reference(particles, weights, key, s_max):
    """Replay only JAX's random draws, then use a separate FP64 NumPy oracle."""
    time_key, noise_key = jax.random.split(key)
    times = np.asarray(
        jax.random.uniform(
            time_key,
            (particles.shape[0],),
            dtype=jnp.float32,
            maxval=s_max,
        ),
        dtype=np.float64,
    )
    noise = np.asarray(
        jax.random.normal(noise_key, particles.shape, dtype=particles.dtype),
        dtype=np.float64,
    )
    host_particles = np.asarray(particles, dtype=np.float64)
    source = host_particles + times[:, None] * (noise - host_particles)
    log_scale = times[:, None] + np.array([-0.4, 0.05, 0.3])
    latent = source * np.exp(log_scale) + times[:, None] * np.array([0.7, -0.2, 0.4])
    per_row = np.sum(0.5 * latent**2 - log_scale, axis=-1) / particles.shape[-1]
    return np.average(per_row, weights=np.asarray(weights, dtype=np.float64))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("s_max", [0.0, 0.63, 1.0])
def test_loss_matches_weighted_stochastic_interpolant_reference(dtype, s_max):
    if dtype == jnp.float64 and not jax.config.x64_enabled:
        pytest.skip("enable JAX_ENABLE_X64=1 for float64 particles")
    rows = jnp.array(
        [[0.4, -1.2, 0.8], [17, -13, 25], [-2.0, 0.25, 1.1], [0.1, 0.91, -1.78]],
        dtype=dtype,
    )
    weights = jnp.array([0.7, 0, 3.0, 1.1], dtype=dtype)
    flow = _AnalyticEncoder(s_max)
    loss = jax.jit(lambda x, w, key: training._batch_loss(flow, x, w, key))
    observed = []
    for seed in (31, 88):
        key = jax.random.PRNGKey(seed)
        expected = _weighted_reference(rows, weights, key, s_max)
        value = loss(rows, weights, key)
        assert value.shape == ()
        assert value.dtype == dtype
        np.testing.assert_allclose(value, expected, rtol=2e-6, atol=2e-7)
        observed.append(float(value))

    if s_max == 0.0:
        assert observed[0] == observed[1]
    else:
        assert abs(observed[0] - observed[1]) > 1e-3


def test_loss_is_invariant_to_weight_units_and_zero_weight_rows():
    flow = _AnalyticEncoder(0.5)
    rows = jnp.array(
        [[0.3, 2, -0.4], [-1.5, 0.2, 0.9], [2, 0.1, -1]], dtype=jnp.float32
    )
    weights = jnp.array([0.4, 0, 0.9], dtype=jnp.float32)
    key = jax.random.PRNGKey(63)
    loss = jax.jit(lambda x, w: training._batch_loss(flow, x, w, key))
    expected = _weighted_reference(rows, weights, key, 0.5)
    changed = rows.at[1].set(jnp.array([100, -400, 800], dtype=rows.dtype))
    for scale in (1e-25, 1.0, 1e25):
        np.testing.assert_allclose(
            loss(changed, weights * scale), expected, rtol=2e-6, atol=2e-7
        )


def test_jitted_real_model_gradient_matches_identity_head_derivative():
    cfg = NFMConfig(3, 8, 1, 1, s_max=0)
    flow = NFMFlow.initialize(cfg, jax.random.PRNGKey(51))
    x = jnp.array(
        [[0.8, -1.3, 0.7], [-1.5, 2.1, 0.9], [0.1, -0.3, -0.4]], dtype=jnp.float32
    )
    w = jnp.array([1.0, 4.0, 2.0], dtype=jnp.float32)
    key = jax.random.PRNGKey(9)
    value, grads = jax.jit(jax.value_and_grad(training._batch_loss))(flow, x, w, key)
    host_x = np.asarray(x, dtype=np.float64)
    host_w = np.asarray(w, dtype=np.float64)
    expected_value = 0.5 * np.average(np.mean(host_x**2, axis=-1), weights=host_w)
    # Autoregressive shifting fixes coordinate 0. The shared head bias
    # contributes to both later coordinates, including their Jacobian terms.
    active = host_x[:, 1:]
    expected_bias_grad = (
        np.average(
            np.stack(
                (np.sum(1 - active**2, axis=-1), -np.sum(active, axis=-1)), axis=-1
            ),
            axis=0,
            weights=host_w,
        )
        / cfg.n_dim
    )
    assert grads.config == cfg
    assert jax.tree.structure(grads) == jax.tree.structure(flow)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(grads))
    bias_grad = grads.params[2][0]["proj_out"]["proj_out"]["bias"]
    np.testing.assert_allclose(value, expected_value, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(bias_grad, expected_bias_grad, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize(("dimension", "patience"), [(1, 1), (4, 6), (5, 7)])
def test_refresh_passes_state_schedule_and_loss_to_shared_trainer(dimension, patience):
    cfg = NFMConfig(dimension, 8, 1, 1)
    state = SimpleNamespace(flow=SimpleNamespace(config=cfg))
    particles = jnp.zeros((7, dimension), dtype=jnp.float32)
    weights = jnp.arange(7, dtype=jnp.float32)
    key = jax.random.PRNGKey(81)
    result = object()

    with patch.object(training, "refresh_flow", return_value=result) as delegate:
        actual = training.refresh_nfm(
            state,
            particles,
            weights,
            key,
            iteration=12,
            beta=0.375,
            n_active=6,
        )

    assert actual is result
    delegate.assert_called_once()
    args, kwargs = delegate.call_args
    assert len(args) == 4
    assert all(
        passed is original
        for passed, original in zip(args, (state, particles, weights, key), strict=True)
    )
    assert kwargs == {
        "iteration": 12,
        "beta": 0.375,
        "n_active": 6,
        "patience": patience,
        "batch_loss": training._batch_loss,
    }
