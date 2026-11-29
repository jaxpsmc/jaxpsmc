"""Likelihood evaluation for Metropolis and conservative delayed acceptance."""

import jax
import jax.numpy as jnp
from jax import lax

from .da_conservative_damh_jax import _clean_log_ratio_jax, _log_accept_prob_jax


def masked_evaluate(fn, x, mask, initial):
    """Evaluate only selected rows, retaining fixed output shapes under JIT."""

    def sparse(_):
        ids = jnp.nonzero(mask, size=x.shape[0])[0]
        count = jnp.sum(mask, dtype=jnp.int32)
        width = min(8, x.shape[0])

        def batch(i, result):
            rows = lax.dynamic_slice_in_dim(ids, i * width, width)
            values = jax.vmap(fn)(x[rows])
            return jax.tree.map(lambda a, v: a.at[rows].set(v), result, values)

        def single(i, result):
            row = ids[i]
            values = fn(x[row])
            return jax.tree.map(lambda a, v: a.at[row].set(v), result, values)

        blocks = count // width
        result = lax.fori_loop(0, blocks, batch, initial)
        return lax.fori_loop(blocks * width, count, single, result)

    return lax.cond(jnp.all(mask), lambda _: jax.vmap(fn)(x), sparse, None)


def mutation_decision(
    key,
    x,
    eligible,
    exact_fn,
    approx_fn,
    logl,
    approx,
    blobs,
    shared,
    beta,
    delayed,
    c_const,
    d_const,
):
    """Screen with the surrogate, then correct with the exact tempered ratio."""

    def stage_one(_):
        proposed = masked_evaluate(
            approx_fn, x, eligible, jnp.full_like(approx, -jnp.inf)
        )
        bound = jnp.log(c_const) / (d_const - 1)
        ratio = jnp.clip(beta * (proposed - approx) + shared, bound, -bound)
        _, first, second = jax.random.split(key, 3)
        u = jax.random.uniform(first, ratio.shape, dtype=x.dtype)
        passed = eligible & (jnp.log(u) < _log_accept_prob_jax(ratio))
        return proposed, ratio, passed, second

    proposed, first_ratio, exact_mask, decision_key = lax.cond(
        delayed,
        stage_one,
        lambda _: (approx, jnp.zeros_like(logl), eligible, key),
        None,
    )
    ll, bb = masked_evaluate(
        exact_fn, x, exact_mask, (jnp.full_like(logl, -jnp.inf), blobs)
    )
    full_ratio = beta * (ll - logl) + shared
    correction = _clean_log_ratio_jax(full_ratio - first_ratio)
    log_alpha = _log_accept_prob_jax(correction)
    u = jax.random.uniform(decision_key, logl.shape, dtype=x.dtype)
    alpha = jnp.exp(log_alpha)
    accepted = exact_mask & jnp.where(delayed, jnp.log(u) < log_alpha, u < alpha)
    adaptation = jnp.mean(jnp.where(exact_mask, alpha, 0))
    return (
        ll,
        bb,
        proposed,
        full_ratio,
        accepted,
        adaptation,
        delayed & exact_mask,
        first_ratio + correction,
        exact_mask,
    )
