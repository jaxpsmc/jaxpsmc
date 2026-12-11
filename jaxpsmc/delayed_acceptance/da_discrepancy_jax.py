"""Hardware-aware dependent rounding for delayed-acceptance decisions."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from ..discrepancy_jax import HardwareAcceptanceMask, hardware_acceptance_mask_jax

Array = jax.Array


@partial(jax.jit, static_argnames=("block_size",))
def dependent_acceptance_mask_jax(
    log_accept_probabilities: Array,
    *,
    key: Array,
    block_size: int = 32,
) -> HardwareAcceptanceMask:
    """
    Rounds stage acceptance probabilities into a dependent acceptance mask.

    The individual acceptance probabilities are recovered from their log
    values and rounded with one shared random offset. This preserves the
    marginal acceptance probability of every proposal while keeping the
    accepted set balanced. ``padded_count`` reports the block-aligned number
    of full likelihood evaluations needed by the second stage.

    Parameters:
    -----------
    log_accept_probabilities:
        log acceptance probabilities, shape (N,).
        Values are clipped at zero before exponentiation.
    key:
        JAX random key.
    block_size:
        hardware block or warp width.
        This is static for JAX compilation.

    Returns:
    --------
    HardwareAcceptanceMask:
        acceptance mask, exact count, padded count, and updated key.
    """
    log_probabilities = jnp.asarray(log_accept_probabilities)
    probabilities = jnp.exp(jnp.minimum(log_probabilities, 0.0))
    return hardware_acceptance_mask_jax(
        probabilities,
        key=key,
        block_size=block_size,
        sort=True,
    )
