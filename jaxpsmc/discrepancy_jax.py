"""Discrepancy-minimizing rounding and resampling primitives.

The routines in this module use dependent randomized rounding. A single
random offset couples the rounding decisions, so the realized counts are at
most one unit away from their expectations. This reduces both resampling
variance and the number of hardware lanes that must be launched for batched
likelihood evaluations.

The resampling routine orders particles by cached log likelihood before
rounding. For any future inverse temperature, the incremental likelihood
factor is a monotone function of that order. A shared systematic offset then
balances all likelihood thresholds simultaneously, which gives a
temperature-uniform discrepancy bound across the remaining annealing
sequence.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

Array = jax.Array

# Keep status codes local so this module can be imported before the sampler
# package finishes initializing.
_ECONVERGED = jnp.int32(0)
_EVALUEERR = jnp.int32(-3)


class SystematicRounding(NamedTuple):
    """
    Stores a dependent randomized rounding of probabilities.

    Parameters:
    -----------
    mask:
        Boolean selection mask, shape (N,).
    selected_count:
        number of selected entries.
    key:
        updated JAX random key.

    Returns:
    --------
    SystematicRounding:
        mask, realized count, and updated random key.
    """

    mask: Array
    selected_count: Array
    key: Array


class HardwareAcceptanceMask(NamedTuple):
    """
    Stores a hardware-aware acceptance mask.

    Parameters:
    -----------
    mask:
        Boolean acceptance mask in the original particle order, shape (N,).
    selected_count:
        number of accepted entries.
    padded_count:
        accepted count rounded up to a multiple of ``block_size``.
        This is the number of lanes a block-oriented execution policy
        should reserve.
    key:
        updated JAX random key.

    Returns:
    --------
    HardwareAcceptanceMask:
        acceptance mask, exact count, padded count, and updated key.
    """

    mask: Array
    selected_count: Array
    padded_count: Array
    key: Array


def _as_float_probabilities(probabilities: Array) -> tuple[Array, Array]:
    """
    Converts input values to floating point and detects invalid entries.

    Non-finite and negative entries are replaced by zero. The returned mask
    marks the inputs that were already valid.

    Parameters:
    -----------
    probabilities:
        input probabilities or expected counts.

    Returns:
    --------
    tuple:
        sanitized floating-point array and a Boolean validity flag.
    """
    values = jnp.asarray(probabilities)
    dtype = jnp.result_type(values.dtype, jnp.float32)
    values = values.astype(dtype)
    valid = jnp.all(jnp.isfinite(values)) & jnp.all(values >= 0)
    values = jnp.where(jnp.isfinite(values) & (values >= 0), values, 0.0)
    return values, valid


@jax.jit
def systematic_rounding_jax(probabilities: Array, *, key: Array) -> SystematicRounding:
    """
    Rounds probabilities to zero or one with dependent randomized rounding.

    One uniform offset is shared by all entries. Entry ``i`` is selected when
    a shifted cumulative-sum lattice crosses its interval. For probabilities
    in ``[0, 1]`` every entry is rounded to at most one, each marginal
    selection probability equals the input probability, and the total count
    is either ``floor(sum(p))`` or ``ceil(sum(p))``.

    Invalid inputs are replaced by zero. The updated key is returned so that
    callers can preserve explicit random-key management.

    Parameters:
    -----------
    probabilities:
        selection probabilities, shape (N,).
        Values must lie in ``[0, 1]`` for exact marginal preservation.
    key:
        JAX random key.

    Returns:
    --------
    SystematicRounding:
        selection mask, realized count, and updated key.
    """
    probabilities, _ = _as_float_probabilities(probabilities)
    probabilities = jnp.clip(probabilities, 0.0, 1.0)

    key_out, subkey = jax.random.split(key)
    dtype = probabilities.dtype
    offset = jax.random.uniform(subkey, (), dtype=dtype)
    eps = jnp.finfo(dtype).eps
    offset = jnp.where(offset > 0, offset, eps)

    cdf = jnp.cumsum(probabilities)
    prefixes = jnp.ceil(cdf - offset)
    previous = jnp.concatenate(
        (jnp.zeros((1,), dtype=dtype), prefixes[:-1]),
        axis=0,
    )
    counts = prefixes - previous
    mask = counts > 0

    count = jnp.sum(mask, dtype=jnp.int32)
    return SystematicRounding(mask=mask, selected_count=count, key=key_out)


@jax.jit
def systematic_round_counts_jax(
    expected_counts: Array,
    *,
    key: Array,
) -> tuple[Array, Array, Array]:
    """
    Rounds nonnegative expected counts with systematic dependent rounding.

    Integer parts are kept exactly. Fractional parts are rounded with a
    single shared offset, so every rounded count is the floor or ceiling of
    its expectation and the total is the floor or ceiling of the total
    expected count.

    Parameters:
    -----------
    expected_counts:
        nonnegative expected counts, shape (N,).
    key:
        JAX random key.

    Returns:
    --------
    tuple:
        integer rounded counts, total count, and updated random key.
    """
    expected_counts, _ = _as_float_probabilities(expected_counts)
    base = jnp.floor(expected_counts)
    fractions = expected_counts - base
    extra, _, key_out = systematic_rounding_jax(fractions, key=key)
    counts = base.astype(jnp.int32) + extra.astype(jnp.int32)
    return counts, jnp.sum(counts, dtype=jnp.int32), key_out


@partial(jax.jit, static_argnames=("block_size", "sort"))
def hardware_acceptance_mask_jax(
    probabilities: Array,
    *,
    key: Array,
    block_size: int = 32,
    sort: bool = True,
) -> HardwareAcceptanceMask:
    """
    Builds a hardware-aware acceptance mask from acceptance probabilities.

    The mask preserves individual acceptance probabilities through dependent
    rounding. When ``sort`` is true, entries are rounded in descending
    probability order and restored to particle order, which groups likely
    active particles together. ``padded_count`` reports the number of lanes
    needed if the execution policy works in blocks of ``block_size``.

    Parameters:
    -----------
    probabilities:
        individual acceptance probabilities, shape (N,).
    key:
        JAX random key.
    block_size:
        hardware block or warp width.
        This is static for JAX compilation.
    sort:
        whether to round in descending probability order.
        This is static for JAX compilation.

    Returns:
    --------
    HardwareAcceptanceMask:
        acceptance mask, exact count, padded count, and updated key.
    """
    if block_size < 1:
        raise ValueError("block_size must be positive")

    probabilities, _ = _as_float_probabilities(probabilities)
    if sort:
        order = jnp.argsort(-probabilities, stable=True)
        ordered = probabilities[order]
    else:
        order = jnp.arange(probabilities.shape[0], dtype=jnp.int32)
        ordered = probabilities

    rounding = systematic_rounding_jax(ordered, key=key)
    mask = jnp.zeros_like(rounding.mask).at[order].set(rounding.mask)
    count = rounding.selected_count
    padded_count = (
        (count + jnp.int32(block_size - 1)) // jnp.int32(block_size)
    ) * jnp.int32(block_size)
    return HardwareAcceptanceMask(
        mask=mask,
        selected_count=count,
        padded_count=padded_count,
        key=rounding.key,
    )


@jax.jit
def cumulative_discrepancy_jax(counts: Array, weights: Array) -> Array:
    """
    Computes the cumulative (star) discrepancy between counts and weights.

    Both inputs are normalized before forming cumulative distributions.
    The result is the largest absolute difference between the two cumulative
    curves. It is zero for perfectly balanced counts and is useful for
    comparing resampling schemes.

    Parameters:
    -----------
    counts:
        realized nonnegative counts, shape (N,).
    weights:
        target nonnegative weights, shape (N,).

    Returns:
    --------
    Array:
        maximum cumulative difference.
    """
    counts = jnp.asarray(counts)
    weights = jnp.asarray(weights)
    dtype = jnp.result_type(counts.dtype, weights.dtype, jnp.float32)
    counts = counts.astype(dtype)
    weights = weights.astype(dtype)

    count_total = jnp.sum(counts)
    weight_total = jnp.sum(weights)
    count_total = jnp.where(count_total > 0, count_total, jnp.asarray(1.0, dtype))
    weight_total = jnp.where(weight_total > 0, weight_total, jnp.asarray(1.0, dtype))

    count_cdf = jnp.cumsum(counts) / count_total
    weight_cdf = jnp.cumsum(weights) / weight_total
    return jnp.max(jnp.abs(count_cdf - weight_cdf))


@partial(jax.jit, static_argnames=("n_active",))
def discrepancy_resample_indices_jax(
    weights: Array,
    *,
    key: Array,
    n_active: int,
    log_likelihood: Array | None = None,
) -> tuple[Array, Array, Array]:
    """
    Draws low-discrepancy ancestor indices.

    Particles are optionally ordered by cached log likelihood. A single
    random offset then places ``n_active`` equally spaced points along the
    cumulative weight distribution. Sharing the offset across all strata
    gives a low-discrepancy empirical distribution uniformly over likelihood
    thresholds, which correspond to all future annealing temperatures.

    The output always contains exactly ``n_active`` indices. Each individual
    output draw has the original categorical probability, and a particle is
    never selected more than required to preserve the cumulative balance.

    Parameters:
    -----------
    weights:
        nonnegative particle weights, shape (N,).
        They are normalized internally.
    key:
        JAX random key.
    n_active:
        number of ancestor indices to draw.
        This is static for JAX compilation.
    log_likelihood:
        optional cached log-likelihood values, shape (N,).
        Sorting by this value makes the discrepancy uniform over the
        remaining temperature sequence.

    Returns:
    --------
    tuple:
        ancestor indices, status code, and updated random key.
        A negative status marks invalid weights.
    """
    weights = jnp.asarray(weights)
    dtype = jnp.result_type(weights.dtype, jnp.float32)
    weights = weights.astype(dtype)
    n_total = weights.shape[0]

    wsum = jnp.sum(weights)
    valid = (
        (wsum > 0)
        & jnp.isfinite(wsum)
        & jnp.all(jnp.isfinite(weights))
        & jnp.all(weights >= 0)
    )

    if log_likelihood is not None:
        log_likelihood = jnp.asarray(log_likelihood)
        valid = valid & ~jnp.any((weights > 0) & jnp.isnan(log_likelihood))
        order = jnp.argsort(log_likelihood, stable=True).astype(jnp.int32)
    else:
        order = jnp.arange(n_total, dtype=jnp.int32)

    normalized = weights / jnp.where(valid, wsum, jnp.asarray(1.0, dtype))
    cdf = jnp.cumsum(normalized[order])
    cdf = cdf / jnp.where(valid, cdf[-1], jnp.asarray(1.0, dtype))

    key_out, subkey = jax.random.split(key)
    offset = jax.random.uniform(subkey, (), dtype=dtype)
    positions = (jnp.arange(n_active, dtype=dtype) + offset) / jnp.asarray(
        n_active, dtype=dtype
    )
    upper = jnp.nextafter(jnp.asarray(1.0, dtype=dtype), jnp.asarray(0.0, dtype=dtype))
    slots = jnp.searchsorted(cdf, jnp.minimum(positions, upper), side="right")
    ancestors = order[jnp.minimum(slots, n_total - 1)]

    fallback = jnp.arange(n_active, dtype=jnp.int32) % n_total
    indices = jnp.where(valid, ancestors, fallback).astype(jnp.int32)
    status = jnp.where(valid, _ECONVERGED, _EVALUEERR).astype(jnp.int32)
    return indices, status, key_out
