"""Numerical and JAX contract tests for the vector NFM-D adapter."""

from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax.core import unfreeze

from jaxpsmc.normalizing_flow.nfm.config import NFMConfig
from jaxpsmc.normalizing_flow.nfm.model import NFMFlow


@pytest.fixture(scope="module")
def initial_flow():
    config = NFMConfig(4, 8, 2, 2, clip_range=0.35)
    return NFMFlow.initialize(config, jax.random.PRNGKey(73))


def _with_heads(flow, biases, *, nonlinear=False):
    """Activate the upstream zero-initialized output projections explicitly."""
    source_time, terminal_time, blocks = flow.params
    updated = []
    for index, (params, bias) in enumerate(zip(blocks, biases, strict=True)):
        params = deepcopy(unfreeze(params))
        head = params["proj_out"]["proj_out"]
        head["bias"] = jnp.asarray(bias, dtype=jnp.float32)
        if nonlinear:
            key = jax.random.PRNGKey(104 + index)
            head["kernel"] = 0.045 * jax.random.normal(
                key, head["kernel"].shape, dtype=jnp.float32
            )
        updated.append(params)
    return NFMFlow(flow.config, (source_time, terminal_time, tuple(updated)))


@pytest.fixture(scope="module")
def nonlinear_flow(initial_flow):
    return _with_heads(initial_flow, [(0.09, -0.12), (-0.08, 0.16)], nonlinear=True)


def _assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=4e-6)


def test_initialization_is_identity_and_parameters_are_pytree_leaves(initial_flow):
    x = jnp.array([[-0.82, 0.15, 0.71, -1.33]], dtype=jnp.float32)
    assert initial_flow.bijection is initial_flow
    leaves, structure = jax.tree_util.tree_flatten(initial_flow)
    assert leaves and all(isinstance(leaf, jax.Array) for leaf in leaves)
    rebuilt = jax.tree_util.tree_unflatten(structure, leaves)
    assert rebuilt.config == initial_flow.config
    for transform in (rebuilt.transform_and_log_det, rebuilt.inverse_and_log_det):
        result, logdet = transform(x)
        np.testing.assert_array_equal(result, x)
        np.testing.assert_array_equal(logdet, np.zeros((1,), dtype=np.float32))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_clipped_affine_blocks_match_closed_form(initial_flow, dtype):
    if dtype == jnp.float64 and not jax.config.x64_enabled:
        pytest.skip("enable JAX_ENABLE_X64=1 for mixed-precision coverage")
    biases = [(-0.62, 0.19), (0.23, -0.78)]
    flow = _with_heads(initial_flow, biases)
    x = np.linspace(-1.6, 1.2, 24, dtype=dtype).reshape(2, 3, 4)
    expected = x.astype(np.float64)
    expected_logdet = 0.0
    for index, (alpha, shift) in enumerate(biases):
        # The head and its clipping threshold run in FP32 even for FP64 events.
        alpha, shift = np.clip(
            np.array([alpha, shift], dtype=np.float32),
            -np.float32(0.35),
            np.float32(0.35),
        ).astype(np.float64)
        active = slice(1, None) if index == 0 else slice(None, -1)
        expected[..., active] = (expected[..., active] - shift) * np.exp(-alpha)
        expected_logdet -= 3 * alpha
    expected_logdet = np.full(x.shape[:-1], expected_logdet)

    y, logdet = flow.transform_and_log_det(x)
    recovered, inverse_logdet = flow.inverse_and_log_det(expected.astype(dtype))
    assert y.shape == recovered.shape == x.shape
    assert logdet.shape == inverse_logdet.shape == x.shape[:-1]
    assert all(a.dtype == dtype for a in (y, logdet, recovered, inverse_logdet))
    tolerance = 3e-6 if dtype == jnp.float32 else 2e-13
    for actual, reference in (
        (y, expected),
        (logdet, expected_logdet),
        (recovered, x),
        (inverse_logdet, -expected_logdet),
    ):
        np.testing.assert_allclose(actual, reference, rtol=tolerance, atol=tolerance)


def test_nonlinear_round_trips_and_event_logdet_matches_jacobian(nonlinear_flow):
    flow = nonlinear_flow
    x = jnp.array([-0.82, 0.15, 0.71, -1.33], dtype=jnp.float32)
    y, forward_ld = flow.transform_and_log_det(x)
    recovered, inverse_ld = flow.inverse_and_log_det(y)
    assert np.linalg.norm(np.asarray(y - x)) > 0.02
    _assert_close(recovered, x)
    _assert_close(inverse_ld, -forward_ld)

    base = jnp.array([0.21, -0.53, 1.24, 0.42], dtype=jnp.float32)
    particles, back_ld = flow.inverse_and_log_det(base)
    encoded, direct_ld = flow.transform_and_log_det(particles)
    _assert_close(encoded, base)
    _assert_close(direct_ld, -back_ld)

    for transform, point in (
        (flow.transform_and_log_det, x),
        (flow.inverse_and_log_det, base),
    ):
        _, reported = transform(point)
        jacobian = np.asarray(
            jax.jacfwd(lambda z, transform=transform: transform(z)[0])(point),
            dtype=np.float64,
        )
        sign, expected = np.linalg.slogdet(jacobian)
        assert sign == 1
        assert reported.shape == ()
        _assert_close(reported, expected)


def test_source_time_broadcasting_and_endpoint_alias(nonlinear_flow):
    x = jnp.linspace(-0.97, 1.21, 16, dtype=jnp.float32).reshape(2, 2, 4)
    times = jnp.array([[0.03, 0.13], [0.23, 0.33]], dtype=jnp.float32)
    batched = nonlinear_flow.encode(x, times)
    assert (
        np.max(np.abs(np.asarray(batched[0] - nonlinear_flow.encode(x, 0)[0]))) > 1e-5
    )
    individual = [
        nonlinear_flow.encode(row, time)
        for row, time in zip(x.reshape(4, 4), times.reshape(4), strict=True)
    ]
    for actual, expected in zip(batched, zip(*individual, strict=True), strict=True):
        stacked = np.stack(expected)
        _assert_close(actual, stacked.reshape(x.shape[:2] + stacked.shape[1:]))
    scalar = nonlinear_flow.encode(x, 0.13)
    array = nonlinear_flow.encode(x, jnp.full(x.shape[:2], 0.13))
    for actual, expected in zip(scalar, array, strict=True):
        _assert_close(actual, expected)
    for actual, expected in zip(
        nonlinear_flow.encode(x, 0),
        nonlinear_flow.transform_and_log_det(x),
        strict=True,
    ):
        _assert_close(actual, expected)


def test_jit_with_model_argument_and_vmap_match_batch(nonlinear_flow):
    x = jnp.array([[-0.9, 1.1, 0.2, -0.1], [0.3, -0.4, 0.8, 1.2]], dtype=jnp.float32)
    for method in ("transform_and_log_det", "inverse_and_log_det"):

        def apply(flow, values, method=method):
            return getattr(flow, method)(values)

        expected = apply(nonlinear_flow, x)
        compiled = jax.jit(apply)(nonlinear_flow, x)
        vectorized = jax.vmap(apply, in_axes=(None, 0))(nonlinear_flow, x)
        for eager, under_jit, under_vmap in zip(
            expected, compiled, vectorized, strict=True
        ):
            _assert_close(under_jit, eager)
            _assert_close(under_vmap, eager)


def test_single_coordinate_is_fixed_even_with_nonzero_heads():
    config = NFMConfig(1, 8, 2, 1)
    flow = NFMFlow.initialize(config, jax.random.PRNGKey(19))
    flow = _with_heads(flow, [(0.3, -0.4), (-0.2, 0.5)], nonlinear=True)
    x = jnp.array([[0.12], [-1.3], [2.0]], dtype=jnp.float32)
    for transform in (flow.transform_and_log_det, flow.inverse_and_log_det):
        y, logdet = transform(x)
        np.testing.assert_array_equal(y, x)
        np.testing.assert_array_equal(logdet, np.zeros((3,), dtype=np.float32))


def test_multihead_inverse_cache():
    config = NFMConfig(3, 128, 1, 1)
    flow = NFMFlow.initialize(config, jax.random.PRNGKey(81))
    flow = _with_heads(flow, [(0.11, -0.09)], nonlinear=True)
    x = jnp.array([[0.13, -0.75, 0.39]], dtype=jnp.float32)
    base, forward_ld = flow.transform_and_log_det(x)
    assert np.linalg.norm(np.asarray(base - x)) > 0.02
    recovered, inverse_ld = flow.inverse_and_log_det(base)
    _assert_close(recovered, x)
    _assert_close(inverse_ld, -forward_ld)


@pytest.mark.parametrize("direction", ["transform_and_log_det", "inverse_and_log_det"])
def test_endpoint_rejects_condition_invalid_event_axis_and_unsupported_dtypes(
    initial_flow, direction
):
    transform = getattr(initial_flow, direction)
    with pytest.raises(ValueError, match="unconditional"):
        transform(jnp.zeros(4, jnp.float32), condition=jnp.array(0))
    for coordinates in (jnp.float32(0), jnp.zeros((4, 3), jnp.float32)):
        with pytest.raises(ValueError, match="final axis n_dim"):
            transform(coordinates)
    for dtype in (jnp.int32, jnp.bool_, jnp.float16, jnp.bfloat16, jnp.complex64):
        with pytest.raises(TypeError, match="float32 or float64"):
            transform(jnp.zeros(4, dtype))


def test_encode_rejects_time_shape_that_only_matches_flattened_batch(initial_flow):
    x = jnp.zeros((2, 3, 4), jnp.float32)
    with pytest.raises(
        ValueError, match="s must be scalar or match the leading particle axes"
    ):
        initial_flow.encode(x, jnp.zeros(6, jnp.float32))
