"""Numerical and JAX contract tests for the vector CDFlow."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from jaxpsmc.normalizing_flow.cdf.config import CDFlowConfig
from jaxpsmc.normalizing_flow.cdf.model import CDFlow


def _fixture_model(dimension, dtype=jnp.float32):
    """Build two distinct steps with bounded, nonzero mixer factors."""
    model = CDFlow.initialize(
        CDFlowConfig(n_dim=dimension, n_steps=2, hidden_width=4),
        jax.random.PRNGKey(19),
        dtype=dtype,
    )
    rng = np.random.default_rng(804)
    params = model.params
    diagonal = np.linspace(0.67, 1.24, params.diagonal.size).reshape(
        params.diagonal.shape
    )
    diagonal[0, 0, 0] *= -1
    real = np.linspace(0.72, 1.16, params.real.size).reshape(params.real.shape)
    real[0, 0] *= -1
    if dimension % 2 == 0:
        real[1, -1] *= -1
    params = params._replace(
        log_scale=jnp.asarray(rng.uniform(-0.3, 0.3, params.log_scale.shape), dtype),
        shift=jnp.asarray(rng.uniform(-0.4, 0.4, params.shift.shape), dtype),
        diagonal=jnp.asarray(diagonal, dtype),
        real=jnp.asarray(real, dtype),
        imag=jnp.full(params.imag.shape, 0.29, dtype),
    )
    return CDFlow(model.config, params)


def _dense_reference(model, inputs):
    """Evaluate in NumPy using explicit circulant matrices and scalar networks."""
    params = jax.tree_util.tree_map(
        lambda leaf: np.asarray(leaf, dtype=np.float64), model.params
    )
    x = np.asarray(inputs, dtype=np.float64)
    d = model.config.n_dim
    split = max(1, d // 2)
    offsets = np.arange(d)[:, None] - np.arange(d)[None, :]
    log_det = np.zeros(x.shape[:-1], dtype=np.float64)
    for i in range(model.config.n_steps):
        # DC and Nyquist each contribute once. Other frequencies occur in pairs.
        circulant = np.full((d, d), params.real[i, 0])
        for k, imag in enumerate(params.imag[i], start=1):
            angle = (2 * np.pi * k / d) * offsets
            circulant += 2 * (params.real[i, k] * np.cos(angle) - imag * np.sin(angle))
        if d % 2 == 0:
            circulant += params.real[i, -1] * np.cos(np.pi * offsets)
        left, right = params.diagonal[i]
        mixer = left[:, None] * (circulant / d) * right[None, :]
        linear = mixer * np.exp(params.log_scale[i])[None, :]
        mixed = x @ linear.T + mixer @ params.shift[i]
        a, b = mixed[..., :split], mixed[..., split:]
        outputs = []
        for network in range(2):
            h = np.tanh(
                a @ params.first.weight[i, network] + params.first.bias[i, network]
            )
            h = np.tanh(
                h @ params.hidden.weight[i, network] + params.hidden.bias[i, network]
            )
            outputs.append(
                h @ params.output.weight[i, network] + params.output.bias[i, network]
            )
        scale, shift = outputs
        x = np.concatenate((a, b * np.exp(scale) + shift), axis=-1)
        log_det += np.linalg.slogdet(linear)[1] + np.sum(scale, axis=-1)
    return x, log_det


class TestCDFlow(unittest.TestCase):
    def test_initialize_builds_normalized_steps_and_scalar_has_no_network_parameters(
        self,
    ):
        for dimension in (1, 4, 5):
            with self.subTest(dimension=dimension):
                config = CDFlowConfig(n_dim=dimension, n_steps=3, hidden_width=4)
                key = jax.random.PRNGKey(202)
                model = CDFlow.initialize(config, key)
                self.assertIs(model.bijection, model)
                self.assertEqual(model.config, config)
                params = model.params
                self.assertEqual(params.diagonal.shape, (3, 2, dimension))
                self.assertEqual(params.real.shape, (3, dimension // 2 + 1))
                self.assertEqual(params.imag.shape, (3, (dimension - 1) // 2))
                for leaf in jax.tree_util.tree_leaves(params):
                    self.assertEqual(leaf.shape[0], 3)
                    self.assertEqual(leaf.dtype, jnp.float32)
                    self.assertTrue(np.isfinite(leaf).all())
                np.testing.assert_array_equal(
                    params.log_scale, np.zeros((3, dimension))
                )
                np.testing.assert_array_equal(params.shift, np.zeros((3, dimension)))
                np.testing.assert_allclose(
                    np.max(np.abs(params.diagonal), axis=(1, 2)), 1.0, atol=1e-7, rtol=0
                )
                imag = np.pad(params.imag, ((0, 0), (1, int(dimension % 2 == 0))))
                np.testing.assert_allclose(
                    np.max(np.hypot(params.real, imag), axis=1), 1.0, atol=2e-7, rtol=0
                )
                if dimension == 1:
                    leaves = jax.tree_util.tree_leaves(
                        (params.first, params.hidden, params.output)
                    )
                    self.assertEqual(sum(leaf.size for leaf in leaves), 0)

    def test_dense_reference_and_inverse_across_fft_cases(self):
        for dimension in (1, 2, 3, 4, 5, 6):
            with self.subTest(dimension=dimension):
                model = _fixture_model(dimension)
                x = np.linspace(-1.35, 1.15, 6 * dimension, dtype=np.float32)
                x = x.reshape(2, 3, dimension)
                expected_y, expected_ld = _dense_reference(model, x)

                y, ld = model.transform_and_log_det(x)
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(ld.shape, x.shape[:-1])
                self.assertEqual(y.dtype, jnp.float32)
                self.assertEqual(ld.dtype, jnp.float32)
                np.testing.assert_allclose(y, expected_y, rtol=2e-5, atol=2e-6)
                np.testing.assert_allclose(ld, expected_ld, rtol=2e-5, atol=2e-6)

                # Feed the independently computed target to the inverse.
                recovered, inverse_ld = model.inverse_and_log_det(
                    expected_y.astype(x.dtype)
                )
                self.assertEqual(recovered.shape, x.shape)
                self.assertEqual(inverse_ld.shape, x.shape[:-1])
                np.testing.assert_allclose(recovered, x, rtol=3e-5, atol=3e-6)
                np.testing.assert_allclose(
                    inverse_ld, -expected_ld, rtol=2e-5, atol=2e-6
                )

    def test_log_determinants_match_autodiff_jacobians(self):
        model = _fixture_model(5)
        x = jnp.array([-1.1, 0.2, 0.7, -0.5, 1.3], dtype=jnp.float32)
        y, _ = model.transform_and_log_det(x)
        for direction, transform, points in (
            ("forward", model.transform_and_log_det, (x, -x)),
            ("inverse", model.inverse_and_log_det, (y, -y)),
        ):
            for index, point in enumerate(points):
                with self.subTest(direction=direction, index=index):
                    _, reported = transform(point)
                    jacobian = jax.jacfwd(
                        lambda z, transform=transform: transform(z)[0]
                    )(point)
                    sign, expected = np.linalg.slogdet(
                        np.asarray(jacobian, dtype=np.float64)
                    )
                    self.assertNotEqual(sign, 0)
                    self.assertEqual(reported.shape, ())
                    np.testing.assert_allclose(reported, expected, rtol=2e-5, atol=2e-6)

    def test_jit_with_flow_argument_and_vmap_match_eager_batch(self):
        model = _fixture_model(3)
        x = jnp.array([[0.4, -1.0, 0.8], [1.2, 0.1, -0.25]], dtype=jnp.float32)
        y, _ = model.transform_and_log_det(x)
        for method, points in (
            ("transform_and_log_det", x),
            ("inverse_and_log_det", y),
        ):
            with self.subTest(method=method):

                def apply(flow, coordinates, method=method):
                    return getattr(flow, method)(coordinates)

                eager = apply(model, points)
                compiled = jax.jit(apply)(model, points)
                vectorized = jax.vmap(apply, in_axes=(None, 0))(model, points)
                for expected, under_jit, under_vmap in zip(
                    eager, compiled, vectorized, strict=True
                ):
                    np.testing.assert_allclose(
                        under_jit, expected, rtol=2e-5, atol=2e-6
                    )
                    np.testing.assert_allclose(
                        under_vmap, expected, rtol=2e-5, atol=2e-6
                    )

    @unittest.skipUnless(jax.config.x64_enabled, "run with JAX_ENABLE_X64=1")
    def test_float64_coordinates_with_float32_parameters(self):
        model = _fixture_model(4)
        x = jnp.array([[0.9, -0.7, 1.1, 0.2]], dtype=jnp.float64)
        expected_y, expected_ld = _dense_reference(model, x)
        y, log_det = model.transform_and_log_det(x)
        recovered, inverse_ld = model.inverse_and_log_det(y)
        for output in (y, log_det, recovered, inverse_ld):
            self.assertEqual(output.dtype, jnp.float64)
        np.testing.assert_allclose(y, expected_y, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(log_det, expected_ld, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(recovered, x, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(inverse_ld, -expected_ld, rtol=1e-12, atol=1e-12)

    def test_mixer_normalization_projects_each_step_and_preserves_other_leaves(self):
        model = _fixture_model(5)
        normalized = model.normalize_mixer()
        again = normalized.normalize_mixer()
        self.assertEqual(normalized.config, model.config)
        for field in ("log_scale", "shift", "first", "hidden", "output"):
            before = jax.tree_util.tree_leaves(getattr(model.params, field))
            after = jax.tree_util.tree_leaves(getattr(normalized.params, field))
            for original, projected in zip(before, after, strict=True):
                np.testing.assert_array_equal(projected, original)

        diagonal = np.asarray(model.params.diagonal, dtype=np.float64)
        real = np.asarray(model.params.real, dtype=np.float64)
        imag = np.asarray(model.params.imag, dtype=np.float64)
        full_imag = np.pad(imag, ((0, 0), (1, 0)))
        spectral_max = np.max(np.hypot(real, full_imag), axis=1, keepdims=True)
        diagonal_max = np.max(np.abs(diagonal), axis=(1, 2), keepdims=True)
        for field, expected in (
            ("diagonal", diagonal / diagonal_max),
            ("real", real / spectral_max),
            ("imag", imag / spectral_max),
        ):
            projected = getattr(normalized.params, field)
            np.testing.assert_allclose(projected, expected, rtol=2e-6, atol=2e-7)
            np.testing.assert_allclose(
                getattr(again.params, field), projected, rtol=2e-6, atol=2e-7
            )

    def test_rejects_invalid_inputs_in_both_directions(self):
        model = _fixture_model(3)
        for transform in (model.transform_and_log_det, model.inverse_and_log_det):
            for value, condition, error, message in (
                (jnp.float32(1), None, ValueError, "final axis n_dim"),
                (
                    jnp.zeros((3, 2), dtype=jnp.float32),
                    None,
                    ValueError,
                    "final axis n_dim",
                ),
                (
                    jnp.zeros(3, dtype=jnp.float32),
                    jnp.zeros(1),
                    ValueError,
                    "unconditional",
                ),
                (jnp.zeros(3, dtype=jnp.int32), None, TypeError, "float32 or float64"),
                (
                    jnp.zeros(3, dtype=jnp.float16),
                    None,
                    TypeError,
                    "float32 or float64",
                ),
                (
                    jnp.zeros(3, dtype=jnp.complex64),
                    None,
                    TypeError,
                    "float32 or float64",
                ),
            ):
                with self.subTest(
                    method=transform.__name__, shape=value.shape, dtype=value.dtype
                ):
                    with self.assertRaisesRegex(error, message):
                        transform(value, condition)
