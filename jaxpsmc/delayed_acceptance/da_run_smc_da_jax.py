from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..geometry.geometry_jax import Geometry, geometry_fit_jax
from ..normalizing_flow.diagnostics import (
    empty_fit,
    empty_stage,
    failed_stage,
    stage_stats,
)
from ..particles_jax import ParticlesState, ParticlesStep, record_step_jax
from ..sampler.mutate_jax import mutate
from ..sampler.persistent_jax import reweight_step_persistent_jax
from ..sampler.resample_jax import resample_particles_jax
from ..sampler.reweight_jax import reweight_step_jax
from ..sampler.sampler_jax import adaptive_flow_policy, transform_flow_history
from ..sampler.termination_jax import not_termination_jax

Array = jax.Array


class SMCDACarry(NamedTuple):
    """
    Stores the state carried through the SMC-DA scan.

    This object is passed from one SMC iteration to the next.
    It contains the random key, particle history, current particles,
    fitted geometry, effective sample size information, and iteration count.

    Parameters:
    -----------
    key:
        JAX random key used by the next SMC step.
    state:
        full particle state and recorded particle history.
    current_particles:
        dictionary with the current active particles and their values.
        Expected keys include "u", "x", "logdetj", "logl", "logp",
        "blobs", "beta", "calls", and "proposal_scale".
    geom:
        fitted geometry used by the mutation kernel.
    n_effective:
        current effective sample size information used by reweighting.
    iteration:
        current outer SMC iteration counter.

    Returns:
    --------
    SMCDACarry:
        stores all values that must be carried between SMC-DA iterations.
    """

    key: Array
    state: ParticlesState
    current_particles: dict[str, Array]
    geom: Geometry
    n_effective: Array
    iteration: Array


class AdaptiveSMCDACarry(NamedTuple):
    """Adaptive scan input/output. Initialize fit with the model's fit-state initializer.

    Inspect fit.fit_ok on return. Failed fits stop this scan before mutation.
    Use the returned carry to resume with the same learned flow.
    """

    smc: SMCDACarry
    fit: Any


NFMSMCDACarry = AdaptiveSMCDACarry  # Backwards-compatible public name.


class SMCDAStepStats(NamedTuple):
    """
    Stores summary statistics from one SMC-DA step.

    These values are useful for diagnostics.
    They show whether the step was active, what beta was reached,
    and how expensive the mutation was.

    Parameters:
    -----------
    active:
        Boolean value showing whether an SMC step was actually run.
    beta:
        current annealing value after reweighting.
    logz:
        log normalizing constant estimate from the step.
    ess:
        effective sample size after reweighting.
    accept:
        mutation acceptance information.
    steps:
        number of mutation steps used.
    calls:
        number of likelihood calls used so far.

    Returns:
    --------
    SMCDAStepStats:
        stores compact diagnostics for one SMC-DA step.
    """

    active: Array
    beta: Array
    logz: Array
    ess: Array
    accept: Array
    steps: Array
    calls: Array
    flow_diagnostics: Any = None


def _step_mutated_particles_jax(
    *,
    mutated: dict[str, Array],
    iter_idx: Array,
    beta: Array,
    logz: Array,
    ess: Array,
) -> ParticlesStep:
    """
    Converts mutated particles into a recorded particle step.

    The mutation output is stored in the ParticlesStep format.
    The log weights are reset to zero because this function records
    the particles after resampling and mutation.

    Parameters:
    -----------
    mutated:
        dictionary containing mutated particles and diagnostics.
        Expected keys include "u", "x", "logdetj", "logl", "logp",
        "blobs", "calls", "steps", "efficiency", and "accept".
    iter_idx:
        iteration index to store in the particle record.
    beta:
        annealing value for this particle record.
    logz:
        log normalizing constant estimate for this step.
    ess:
        effective sample size for this step.

    Returns:
    --------
    ParticlesStep:
        particle record that can be appended to the SMC particle history.
    """
    logw = jnp.zeros_like(mutated["logl"])

    return ParticlesStep(
        u=mutated["u"],
        x=mutated["x"],
        logdetj=mutated["logdetj"],
        logl=mutated["logl"],
        logp=mutated["logp"],
        logw=logw,
        blobs=mutated["blobs"],
        iter=iter_idx.astype(jnp.int32),
        logz=logz,
        calls=mutated["calls"],
        steps=mutated["steps"],
        efficiency=mutated["efficiency"],
        ess=ess,
        accept=mutated["accept"],
        beta=beta,
    )


@partial(
    jax.jit,
    static_argnames=(
        "n_active",
        "n_outer_max_steps",
        "n_mutation_max_steps",
        "n_mutation_steps",
        "keep_max",
        "bins",
        "bisect_steps",
        "trim_ess",
        "sampling_mode",
        "stratification",
        "mutation_fn",
        "use_delayed_acceptance",
        "loglike_approx_single_fn",
        "diagnostic_observables",
        "loglike_single_fn",
        "logprior_fn",
    ),
)
def smc_da_step_jax(
    carry: SMCDACarry | AdaptiveSMCDACarry,
    *,
    n_total: Array,
    metric_id: Array,
    dynamic: Array,
    n_active: int,
    n_outer_max_steps: int,
    n_mutation_max_steps: int,
    n_mutation_steps: int,
    n_active_i32: Array,
    dynamic_ratio: Array,
    resample_code: Array,
    use_preconditioned_pcn: Array,
    keep_max: int,
    bins: int,
    bisect_steps: int,
    trim_ess: float,
    sampling_mode: str = "truncated_persistent",
    stratification: str = "off",
    flow: Any = None,
    diagnostic_observables: Callable | None = None,
    scaler_cfg: Mapping[str, Array],
    scaler_masks: Mapping[str, Array],
    use_delayed_acceptance: bool | None = None,
    loglike_approx_single_fn: Callable | None = None,
    mutation_fn: Callable[
        ..., tuple[Array, dict[str, Array], dict[str, Array]]
    ] = mutate,
    loglike_single_fn: Callable[[Array], tuple[Array, Array]],
    logprior_fn: Callable[[Array], Array],
) -> tuple[SMCDACarry | AdaptiveSMCDACarry, SMCDAStepStats]:
    """
    Runs one outer SMC delayed-acceptance step.

    The function first checks whether the sampler should continue.
    If the sampler is still active, it performs one SMC update.

    The active update has four main parts.
    First, particles are reweighted and beta is updated.
    Second, geometry is fitted from the weighted particles.
    Third, particles are resampled.
    Fourth, particles are mutated with the chosen mutation kernel.

    If the sampler is no longer active, the carry is returned unchanged.
    In that case, the statistics are marked as inactive.

    Parameters:
    -----------
    carry:
        current SMC-DA carry.
        It contains the random key, particles, geometry, ESS state,
        and iteration counter.
    n_total:
        total number of particles or target total count used
        by the termination rule.
    metric_id:
        integer code selecting the termination or progress metric.
    dynamic:
        flag controlling whether the beta update is dynamic.
    n_active:
        number of active particles as a Python integer.
        This is static for JAX compilation.
    n_outer_max_steps:
        maximum number of outer SMC iterations.
    n_mutation_max_steps:
        maximum number of mutation steps allowed inside mutation_fn.
    n_mutation_steps:
        requested number of mutation steps inside mutation_fn.
    n_active_i32:
        number of active particles as a JAX int32 scalar.
    dynamic_ratio:
        ratio used by the dynamic reweighting rule.
    resample_code:
        integer code selecting the resampling method.
    use_preconditioned_pcn:
        flag selecting whether to use the preconditioned pCN kernel.
    keep_max:
        maximum number of particles or bins kept by reweighting.
        This is static for JAX compilation.
    bins:
        number of bins used by the beta-search or reweighting routine.
        This is static for JAX compilation.
    bisect_steps:
        number of bisection steps used by the beta-search routine.
        This is static for JAX compilation.
    trim_ess:
        ESS trimming value used inside reweighting.
        This is static for JAX compilation.
    flow:
        Fixed flow for SMCDACarry. Adaptive calls use the flow in AdaptiveSMCDACarry.fit.
    scaler_cfg:
        scaler configuration passed to the mutation function.
    scaler_masks:
        scaler masks passed to the mutation function.
    use_delayed_acceptance:
        Select two-stage mutation. None preserves the settings of a supplied mutation_fn.
    loglike_approx_single_fn:
        Scalar surrogate required when use_delayed_acceptance is True.
    mutation_fn:
        mutation function used after resampling.
        It must return an updated key, mutated particles, and info.
    loglike_single_fn:
        function that evaluates the likelihood for one particle.
    logprior_fn:
        function that evaluates the prior for one particle.

    Returns:
    --------
    Tuple[SMCDACarry, SMCDAStepStats]:
        updated carry and diagnostic statistics for this SMC-DA step.
    """
    if use_delayed_acceptance and loglike_approx_single_fn is None:
        raise ValueError("Delayed acceptance requires loglike_approx_single_fn.")
    da_options = (
        {}
        if use_delayed_acceptance is None
        else {
            "use_delayed_acceptance": use_delayed_acceptance,
            "loglike_approx_single_fn": loglike_approx_single_fn,
        }
    )
    adaptive = isinstance(carry, AdaptiveSMCDACarry)
    if isinstance(carry, AdaptiveSMCDACarry):
        refresh, adaptive_steps, adaptive_cap = adaptive_flow_policy(
            carry.fit.flow, carry.smc.state.u.shape[-1]
        )

    if not adaptive and flow is None:
        raise ValueError("a fixed-flow scan requires flow")
    smc = carry.smc if isinstance(carry, AdaptiveSMCDACarry) else carry
    _key, state, cur, _geom, _n_eff, it = smc
    dtype = state.logl.dtype

    active = not_termination_jax(
        state,
        beta_current=cur["beta"],
        n_total=n_total,
        metric_code=metric_id,
        n_active=n_active_i32,
    ) & (it < jnp.asarray(n_outer_max_steps, dtype=it.dtype))

    def do_step(
        op: SMCDACarry | AdaptiveSMCDACarry,
    ) -> tuple[SMCDACarry | AdaptiveSMCDACarry, SMCDAStepStats]:
        """
        Performs one active SMC update.

        The update reweights particles, fits geometry, resamples particles,
        mutates particles, records the result, and returns new diagnostics.

        Parameters:
        -----------
        op:
            current SMC-DA carry.

        Returns:
        --------
        Tuple[SMCDACarry, SMCDAStepStats]:
            updated carry and active step statistics.
        """
        current = op.smc if isinstance(op, AdaptiveSMCDACarry) else op
        key_c, state_c, cur_c, geom_c, n_eff_c, it_c = current

        sampling_mode_l = str(sampling_mode).lower()
        if sampling_mode_l == "persistent":
            reweight_fn = reweight_step_persistent_jax
        elif sampling_mode_l == "truncated_persistent":
            reweight_fn = reweight_step_jax
        else:
            raise ValueError(
                "sampling_mode must be 'persistent' or 'truncated_persistent'."
            )

        cur_rw, n_eff_new, rw_stats = reweight_fn(
            state_c,
            n_eff_c,
            metric_id,
            dynamic,
            n_active_i32,
            dynamic_ratio,
            bins=bins,
            bisect_steps=bisect_steps,
            keep_max=keep_max,
            trim_ess=trim_ess,
        )

        if isinstance(op, AdaptiveSMCDACarry):
            key_c, fit_key = jax.random.split(key_c)
            incoming_fit = op.fit
            if diagnostic_observables is not None:
                incoming_fit = incoming_fit._replace(diagnostics=empty_fit(dtype))
            fit = refresh(
                incoming_fit,
                cur_rw["u"],
                cur_rw["weights"],
                fit_key,
                iteration=state_c.t + 1,
                beta=cur_rw["beta"],
                n_active=n_active,
            )
        stage_flow = fit.flow if adaptive else flow

        def finish_stage(key_c):
            transform = stage_flow.bijection.transform_and_log_det
            if adaptive:
                theta_keep = transform_flow_history(
                    stage_flow,
                    cur_rw["u"],
                    sampling_mode_l,
                    state_c.t,
                    state_c.u.shape[1],
                )
            else:
                theta_keep, _ = jax.vmap(lambda row: transform(row, None))(cur_rw["u"])

            geom_new, key_c, _ = geometry_fit_jax(
                geom_c,
                theta_keep,
                cur_rw["weights"],
                use_weights=jnp.asarray(True),
                key=key_c,
            )

            rs_out, _rs_status, key_c = resample_particles_jax(
                cur_rw,
                key=key_c,
                n_active=n_active,
                method_code=resample_code,
                stratification=stratification,
                reset_weights=True,
            )

            cur_for_mut = {
                "u": rs_out["u"],
                "x": rs_out["x"],
                "logdetj": rs_out["logdetj"],
                "logl": rs_out["logl"],
                "logp": rs_out["logp"],
                "logdetj_flow": jnp.zeros((n_active,), dtype=dtype),
                "blobs": rs_out["blobs"],
                "beta": cur_rw["beta"],
                "calls": cur_c["calls"],
                "proposal_scale": cur_c["proposal_scale"],
            }

            key_c, mutated, _info = mutation_fn(
                key_c,
                cur_for_mut,
                use_preconditioned_pcn=use_preconditioned_pcn,
                loglike_single_fn=loglike_single_fn,
                logprior_fn=logprior_fn,
                flow=stage_flow,
                scaler_cfg=scaler_cfg,
                scaler_masks=scaler_masks,
                geom_mu=geom_new.t_mean,
                geom_cov=geom_new.t_cov,
                geom_nu=geom_new.t_nu,
                n_max=adaptive_cap if adaptive else n_mutation_max_steps,
                n_steps=adaptive_steps if adaptive else n_mutation_steps,
                condition=None,
                **da_options,
                **(
                    {"collect_diagnostics": True}
                    if diagnostic_observables is not None
                    else {}
                ),
            )

            step = _step_mutated_particles_jax(
                mutated=mutated,
                iter_idx=state_c.t,
                beta=cur_rw["beta"],
                logz=cur_rw["logz"],
                ess=rw_stats["ess"],
            )

            state_new = record_step_jax(state_c, step)

            # cur_next = {
            #    **mutated,
            #    "beta": cur_rw["beta"],
            #    "calls": mutated["calls"],
            #    "proposal_scale": mutated["proposal_scale"],
            # }

            cur_next = {
                "u": mutated["u"],
                "x": mutated["x"],
                "logdetj": mutated["logdetj"],
                "logl": mutated["logl"],
                "logp": mutated["logp"],
                "blobs": mutated["blobs"],
                "beta": cur_rw["beta"],
                "calls": mutated["calls"],
                "proposal_scale": mutated["proposal_scale"],
            }

            carry_next = SMCDACarry(
                key=key_c,
                state=state_new,
                current_particles=cur_next,
                geom=geom_new,
                n_effective=n_eff_new,
                iteration=it_c + jnp.asarray(1, dtype=it_c.dtype),
            )

            record = None
            if diagnostic_observables is not None:
                record = stage_stats(
                    diagnostic_observables,
                    state_c,
                    cur_c["beta"],
                    cur_rw,
                    rs_out,
                    mutated,
                    _info["flow_diagnostics"],
                    fit.diagnostics if adaptive else empty_fit(dtype),
                )
            stats = SMCDAStepStats(
                flow_diagnostics=record,
                active=jnp.asarray(True),
                beta=cur_rw["beta"],
                logz=cur_rw["logz"],
                ess=rw_stats["ess"],
                accept=mutated["accept"],
                steps=mutated["steps"],
                calls=mutated["calls"],
            )

            return (
                AdaptiveSMCDACarry(
                    carry_next, fit._replace(diagnostics=op.fit.diagnostics)
                )
                if isinstance(op, AdaptiveSMCDACarry)
                else carry_next
            ), stats

        if isinstance(op, AdaptiveSMCDACarry):
            failed = AdaptiveSMCDACarry(
                op.smc._replace(key=key_c),
                fit._replace(diagnostics=op.fit.diagnostics),
            )

            def stop_stage(_):
                carry_out, stats = skip_step(failed)
                if diagnostic_observables is not None:
                    record = failed_stage(
                        diagnostic_observables,
                        cur_c["x"],
                        cur_rw["beta"],
                        fit.diagnostics,
                    )
                    stats = stats._replace(flow_diagnostics=record)
                return carry_out, stats

            return lax.cond(fit.fit_ok, finish_stage, stop_stage, key_c)
        return finish_stage(key_c)

    def skip_step(
        op: SMCDACarry | AdaptiveSMCDACarry,
    ) -> tuple[SMCDACarry | AdaptiveSMCDACarry, SMCDAStepStats]:
        """
        Returns the carry unchanged when the sampler is inactive.

        This branch is used after termination.
        It keeps scan shapes stable while avoiding extra SMC work.

        Parameters:
        -----------
        op:
            current SMC-DA carry.

        Returns:
        --------
        Tuple[SMCDACarry, SMCDAStepStats]:
            unchanged carry and inactive step statistics.
        """
        _key, _state, cur_c, _geom, _n_eff, _it = (
            op.smc if isinstance(op, AdaptiveSMCDACarry) else op
        )
        zero_f = jnp.asarray(0.0, dtype=dtype)
        zero_i = jnp.asarray(0, dtype=jnp.int32)

        stats = SMCDAStepStats(
            active=jnp.asarray(False),
            flow_diagnostics=(
                empty_stage(diagnostic_observables, cur_c["x"])
                if diagnostic_observables is not None
                else None
            ),
            beta=cur_c["beta"],
            logz=zero_f,
            ess=zero_f,
            accept=zero_f,
            steps=zero_i,
            calls=cur_c["calls"],
        )

        return op, stats

    if isinstance(carry, AdaptiveSMCDACarry):
        active = active & carry.fit.fit_ok
    return lax.cond(active, do_step, skip_step, carry)


@partial(
    jax.jit,
    static_argnames=(
        "n_scan_steps",
        "n_active",
        "n_outer_max_steps",
        "n_mutation_max_steps",
        "n_mutation_steps",
        "keep_max",
        "bins",
        "bisect_steps",
        "sampling_mode",
        "stratification",
        "trim_ess",
        "mutation_fn",
        "use_delayed_acceptance",
        "loglike_approx_single_fn",
        "diagnostic_observables",
        "loglike_single_fn",
        "logprior_fn",
    ),
)
def run_smc_da_scan_jax(
    carry0: SMCDACarry | AdaptiveSMCDACarry,
    *,
    n_scan_steps: int,
    n_total: Array,
    metric_id: Array,
    dynamic: Array,
    n_active: int,
    n_outer_max_steps: int,
    n_mutation_max_steps: int,
    n_mutation_steps: int,
    n_active_i32: Array,
    dynamic_ratio: Array,
    resample_code: Array,
    use_preconditioned_pcn: Array,
    keep_max: int,
    bins: int,
    bisect_steps: int,
    trim_ess: float,
    sampling_mode: str = "truncated_persistent",
    stratification: str = "off",
    flow: Any = None,
    diagnostic_observables: Callable | None = None,
    scaler_cfg: Mapping[str, Array],
    scaler_masks: Mapping[str, Array],
    use_delayed_acceptance: bool | None = None,
    loglike_approx_single_fn: Callable | None = None,
    mutation_fn: Callable[
        ..., tuple[Array, dict[str, Array], dict[str, Array]]
    ] = mutate,
    loglike_single_fn: Callable[[Array], tuple[Array, Array]],
    logprior_fn: Callable[[Array], Array],
) -> tuple[SMCDACarry | AdaptiveSMCDACarry, SMCDAStepStats]:
    """
    Runs several SMC-DA steps with JAX scan.

    The scan repeatedly calls smc_da_step_jax.
    Each call updates the carry and returns step statistics.
    Once the termination rule is reached, later scan steps are skipped.

    Parameters:
    -----------
    carry0:
        initial SMC-DA carry.
    n_scan_steps:
        number of scan iterations to run.
        This is static for JAX compilation.
    n_total:
        total number of particles or target total count used
        by the termination rule.
    metric_id:
        integer code selecting the termination or progress metric.
    dynamic:
        flag controlling whether the beta update is dynamic.
    n_active:
        number of active particles as a Python integer.
        This is static for JAX compilation.
    n_outer_max_steps:
        maximum number of outer SMC iterations.
    n_mutation_max_steps:
        maximum number of mutation steps allowed inside mutation_fn.
    n_mutation_steps:
        requested number of mutation steps inside mutation_fn.
    n_active_i32:
        number of active particles as a JAX int32 scalar.
    dynamic_ratio:
        ratio used by the dynamic reweighting rule.
    resample_code:
        integer code selecting the resampling method.
    use_preconditioned_pcn:
        flag selecting whether to use the preconditioned pCN kernel.
    keep_max:
        maximum number of particles or bins kept by reweighting.
        This is static for JAX compilation.
    bins:
        number of bins used by the beta-search or reweighting routine.
        This is static for JAX compilation.
    bisect_steps:
        number of bisection steps used by the beta-search routine.
        This is static for JAX compilation.
    trim_ess:
        ESS trimming value used inside reweighting.
        This is static for JAX compilation.
    flow:
        Fixed flow for SMCDACarry. Adaptive calls use the flow in AdaptiveSMCDACarry.fit.
    scaler_cfg:
        scaler configuration passed to the mutation function.
    scaler_masks:
        scaler masks passed to the mutation function.
    use_delayed_acceptance:
        Select two-stage mutation. None preserves the settings of a supplied mutation_fn.
    loglike_approx_single_fn:
        Scalar surrogate required when use_delayed_acceptance is True.
    mutation_fn:
        mutation function used after resampling.
        It must return an updated key, mutated particles, and info.
    loglike_single_fn:
        function that evaluates the likelihood for one particle.
    logprior_fn:
        function that evaluates the prior for one particle.

    Returns:
    --------
    Tuple[SMCDACarry, SMCDAStepStats]:
        final carry and statistics for all scan steps.
    """

    def scan_body(
        carry: SMCDACarry | AdaptiveSMCDACarry,
        _: Array,
    ) -> tuple[SMCDACarry | AdaptiveSMCDACarry, SMCDAStepStats]:
        """
        Runs one scan iteration.

        The second input is unused.
        It only exists because lax.scan expects a sequence input.

        Parameters:
        -----------
        carry:
            current SMC-DA carry.
        _:
            unused scan index.

        Returns:
        --------
        Tuple[SMCDACarry, SMCDAStepStats]:
            updated carry and one-step statistics.
        """
        return smc_da_step_jax(
            carry,
            n_total=n_total,
            metric_id=metric_id,
            dynamic=dynamic,
            n_active=n_active,
            n_outer_max_steps=n_outer_max_steps,
            n_mutation_max_steps=n_mutation_max_steps,
            n_mutation_steps=n_mutation_steps,
            n_active_i32=n_active_i32,
            dynamic_ratio=dynamic_ratio,
            resample_code=resample_code,
            use_preconditioned_pcn=use_preconditioned_pcn,
            keep_max=keep_max,
            bins=bins,
            bisect_steps=bisect_steps,
            trim_ess=trim_ess,
            sampling_mode=sampling_mode,
            stratification=stratification,
            flow=flow,
            scaler_cfg=scaler_cfg,
            scaler_masks=scaler_masks,
            mutation_fn=mutation_fn,
            use_delayed_acceptance=use_delayed_acceptance,
            loglike_approx_single_fn=loglike_approx_single_fn,
            diagnostic_observables=diagnostic_observables,
            loglike_single_fn=loglike_single_fn,
            logprior_fn=logprior_fn,
        )

    return lax.scan(
        scan_body,
        carry0,
        xs=jnp.arange(n_scan_steps, dtype=jnp.int32),
    )
