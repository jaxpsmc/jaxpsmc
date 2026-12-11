"""
Public API for jaxpsmc
"""

from .discrepancy_jax import (
    HardwareAcceptanceMask,
    SystematicRounding,
    cumulative_discrepancy_jax,
    discrepancy_resample_indices_jax,
    hardware_acceptance_mask_jax,
    systematic_round_counts_jax,
    systematic_rounding_jax,
)
from .geometry.dili_geometry_jax import DILIPCNGeometry, build_dili_pcn_geometry_jax
from .particles_jax import ParticlesState, ParticlesStep, compute_results_jax
from .prior_jax import NORMAL, UNIFORM, Prior
from .sampler.posterior_jax import PosteriorOut, posterior_jax
from .sampler.sampler_jax import (
    IdentityFlowJAX,
    RunOutputJAX,
    SamplerConfigJAX,
    SamplerJAX,
)

__version__ = "0.1.0"

__all__ = [
    "NORMAL",
    "UNIFORM",
    "DILIPCNGeometry",
    "HardwareAcceptanceMask",
    "IdentityFlowJAX",
    "ParticlesState",
    "ParticlesStep",
    "PosteriorOut",
    "Prior",
    "RunOutputJAX",
    "SamplerConfigJAX",
    "SamplerJAX",
    "SystematicRounding",
    "build_dili_pcn_geometry_jax",
    "compute_results_jax",
    "cumulative_discrepancy_jax",
    "discrepancy_resample_indices_jax",
    "hardware_acceptance_mask_jax",
    "posterior_jax",
    "systematic_round_counts_jax",
    "systematic_rounding_jax",
]
