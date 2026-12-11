import chex
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from absl.testing import absltest

from jaxpsmc.delayed_acceptance.da_discrepancy_jax import (
    dependent_acceptance_mask_jax,
)
from jaxpsmc.discrepancy_jax import (
    cumulative_discrepancy_jax,
    discrepancy_resample_indices_jax,
    hardware_acceptance_mask_jax,
    systematic_round_counts_jax,
    systematic_rounding_jax,
)
from jaxpsmc.sampler.constants_jax import _ECONVERGED, _EVALUEERR
from jaxpsmc.sampler.sampler_jax import _resample_code


class DiscrepancyTest(chex.TestCase):
    def setUp(self):
        super().setUp()
        self.key = jax.random.key(0)

    def test_systematic_rounding_marginals(self):
        probabilities = jnp.asarray([0.05, 0.1, 0.15, 0.2])
        keys = jax.random.split(self.key, 4000)

        out = jax.vmap(lambda k: systematic_rounding_jax(probabilities, key=k))(keys)

        assert out.mask.shape == (4000, 4)
        assert out.selected_count.shape == (4000,)
        np.testing.assert_allclose(
            jnp.mean(out.mask.astype(probabilities.dtype), axis=0),
            probabilities,
            atol=0.02,
        )
        assert bool(jnp.all(out.selected_count <= 1))
        assert bool(jnp.all(jnp.isin(out.selected_count, jnp.asarray([0, 1]))))
        np.testing.assert_allclose(
            jnp.mean(out.selected_count.astype(probabilities.dtype)),
            jnp.sum(probabilities),
            atol=0.02,
        )

    def test_systematic_rounding_edges(self):
        out = systematic_rounding_jax(
            jnp.asarray([0.0, 1.0, 0.0, 1.0]),
            key=self.key,
        )
        np.testing.assert_array_equal(
            out.mask,
            jnp.asarray([False, True, False, True]),
        )
        assert int(out.selected_count) == 2

        empty = systematic_rounding_jax(jnp.zeros((3,)), key=self.key)
        assert not bool(jnp.any(empty.mask))
        assert int(empty.selected_count) == 0

        invalid = systematic_rounding_jax(
            jnp.asarray([jnp.nan, -1.0, 0.5]),
            key=self.key,
        )
        np.testing.assert_array_equal(
            invalid.mask,
            jnp.asarray([False, False, True]),
        )
        assert int(invalid.selected_count) == 1

    def test_systematic_rounding_deterministic(self):
        probabilities = jnp.asarray([0.2, 0.3, 0.4])
        out1 = systematic_rounding_jax(probabilities, key=self.key)
        out2 = systematic_rounding_jax(probabilities, key=self.key)

        np.testing.assert_array_equal(out1.mask, out2.mask)
        np.testing.assert_array_equal(out1.selected_count, out2.selected_count)
        assert not np.array_equal(
            np.asarray(jax.random.key_data(out1.key)),
            np.asarray(jax.random.key_data(self.key)),
        )

    def test_systematic_round_counts(self):
        expected = jnp.asarray([0.2, 1.7, 0.1, 2.0])
        keys = jax.random.split(self.key, 4000)

        out = jax.vmap(lambda k: systematic_round_counts_jax(expected, key=k))(keys)

        assert out[0].shape == (4000, 4)
        np.testing.assert_array_equal(out[1], jnp.full((4000,), 4, dtype=jnp.int32))
        floor_counts = jnp.floor(expected)
        ceil_counts = jnp.ceil(expected)
        assert bool(jnp.all(out[0] >= floor_counts.astype(jnp.int32)))
        assert bool(jnp.all(out[0] <= ceil_counts.astype(jnp.int32)))
        np.testing.assert_allclose(
            jnp.mean(out[0].astype(expected.dtype), axis=0),
            expected,
            atol=0.03,
        )

    def test_hardware_acceptance_mask(self):
        probabilities = jnp.asarray([0.0, 1.0, 0.0, 1.0])
        out = hardware_acceptance_mask_jax(
            probabilities,
            key=self.key,
            block_size=4,
        )

        np.testing.assert_array_equal(
            out.mask,
            jnp.asarray([False, True, False, True]),
        )
        assert int(out.selected_count) == 2
        assert int(out.padded_count) == 4
        assert out.mask.dtype == jnp.bool_

        unsorted = hardware_acceptance_mask_jax(
            probabilities,
            key=self.key,
            block_size=3,
            sort=False,
        )
        np.testing.assert_array_equal(unsorted.mask, out.mask)
        assert int(unsorted.padded_count) == 3

        with self.assertRaises(ValueError):
            hardware_acceptance_mask_jax(
                probabilities,
                key=self.key,
                block_size=0,
            )

    def test_hardware_acceptance_marginals(self):
        probabilities = jnp.asarray([0.1, 0.4, 0.2, 0.3])
        keys = jax.random.split(self.key, 3000)

        out = jax.vmap(
            lambda k: hardware_acceptance_mask_jax(
                probabilities,
                key=k,
                block_size=2,
            )
        )(keys)

        np.testing.assert_allclose(
            jnp.mean(out.mask.astype(probabilities.dtype), axis=0),
            probabilities,
            atol=0.025,
        )
        assert bool(jnp.all(out.padded_count % 2 == 0))

    def test_dependent_acceptance_mask(self):
        log_probabilities = jnp.log(
            jnp.asarray([0.0, 1.0, 0.0, 1.0]),
        )
        out = dependent_acceptance_mask_jax(
            log_probabilities,
            key=self.key,
            block_size=4,
        )

        np.testing.assert_array_equal(
            out.mask,
            jnp.asarray([False, True, False, True]),
        )
        assert int(out.selected_count) == 2
        assert int(out.padded_count) == 4

    def test_cumulative_discrepancy(self):
        balanced = cumulative_discrepancy_jax(
            jnp.asarray([1, 0]),
            jnp.asarray([0.5, 0.5]),
        )
        np.testing.assert_allclose(balanced, 0.5, rtol=1e-6, atol=1e-6)

        perfect = cumulative_discrepancy_jax(
            jnp.asarray([1, 1]),
            jnp.asarray([0.5, 0.5]),
        )
        np.testing.assert_allclose(perfect, 0.0, rtol=1e-6, atol=1e-6)

        empty = cumulative_discrepancy_jax(
            jnp.zeros((2,)),
            jnp.zeros((2,)),
        )
        np.testing.assert_allclose(empty, 0.0, rtol=1e-6, atol=1e-6)

    def test_discrepancy_resample_indices_concentrated(self):
        weights = jnp.asarray([0.0, 1.0, 0.0])
        log_likelihood = jnp.asarray([0.0, -1.0, -2.0])

        indices, status, key_out = discrepancy_resample_indices_jax(
            weights,
            key=self.key,
            n_active=5,
            log_likelihood=log_likelihood,
        )

        np.testing.assert_array_equal(indices, jnp.full((5,), 1, dtype=jnp.int32))
        assert int(status) == int(_ECONVERGED)
        assert not np.array_equal(
            np.asarray(jax.random.key_data(key_out)),
            np.asarray(jax.random.key_data(self.key)),
        )

    def test_discrepancy_resample_indices_marginals(self):
        weights = jnp.asarray([0.1, 0.2, 0.3, 0.4])
        log_likelihood = jnp.asarray([3.0, 2.0, 1.0, 0.0])
        keys = jax.random.split(self.key, 400)

        def run(k):
            return discrepancy_resample_indices_jax(
                weights,
                key=k,
                n_active=200,
                log_likelihood=log_likelihood,
            )[0]

        indices = jax.vmap(run)(keys)
        frequencies = jax.vmap(lambda idx: jnp.bincount(idx, length=4))(indices)
        frequencies = jnp.mean(frequencies.astype(weights.dtype), axis=0)
        frequencies = frequencies / jnp.asarray(200.0, dtype=weights.dtype)

        np.testing.assert_allclose(frequencies, weights, atol=0.01)

    def test_discrepancy_resample_indices_invalid(self):
        indices, status, _key_out = discrepancy_resample_indices_jax(
            jnp.zeros((4,)),
            key=self.key,
            n_active=6,
        )
        assert int(status) == int(_EVALUEERR)
        np.testing.assert_array_equal(
            indices,
            jnp.arange(6, dtype=jnp.int32) % 4,
        )

        _indices, status_nan, _key_out = discrepancy_resample_indices_jax(
            jnp.asarray([0.5, 0.5]),
            key=self.key,
            n_active=2,
            log_likelihood=jnp.asarray([0.0, jnp.nan]),
        )
        assert int(status_nan) == int(_EVALUEERR)

    def test_resample_code(self):
        assert int(_resample_code("disc")) == 2
        assert int(_resample_code("discrepancy")) == 2
        assert int(_resample_code("LOW_DISCREPANCY")) == 2


if __name__ == "__main__":
    absltest.main()
