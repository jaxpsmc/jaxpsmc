## **Software description**
---

[jaxpsmc](https://github.com/jaxpsmc/jaxpsmc) is an open-source software package for Bayesian inference with **preconditioned Crank–Nicolson Sequential Monte Carlo** in [JAX](https://github.com/jax-ml/jax). Given prior and likelihood, it produces weighted posterior samples and an estimate of the Bayesian evidence. It retains particles from earlier sampling stages so they can continue contributing to inference as the population moves from prior to posterior.

The implementation is based on a Sequential Monte Carlo construction: it represents the target distribution by a set of weighted particles, introduces a sequence of intermediate distributions between prior and posterior, and applies reweighting, resampling, and mutation to control weight degeneracy while transporting the particle population toward the posterior.





## How the sampler works

For parameters $x$, prior density $p(x)$, and likelihood $L(x)$, the sampler follows a sequence of **tempered distributions**

$$
\pi_\beta(x) = \frac{p(x)L(x)^\beta}{Z_\beta},
\qquad 0 \leq \beta \leq 1.
$$

At $\beta=0$, the target is the prior. At $\beta=1$, the target is the posterior and $Z_1$ is the Bayesian evidence. At intermediate temperatures, the likelihood has less influence than it does in the posterior. This gives particles an opportunity to explore multiple regions before their relative posterior masses become decisive.

Each SMC stage has three operations.

1. **Reweighting.** Sampler evaluates how well the stored particles represent a candidate temperature. Persistent importance weights account for the mixture of previously sampled temperatures and their estimated normalizing constants. The sampler uses an effective sample size (ESS) or unique sample size (USS) criterion to choose the next temperature, using bisection when an intermediate step is needed.
2. **Resampling.** Multinomial or systematic resampling draws an active population from the weighted particles. Particles with larger weights are more likely to be selected, and a particle may be selected more than once.
3. **Mutation.** Markov chain Monte Carlo moves update the active particles at the new temperature. The mutation kernel determines how proposals are generated. A Metropolis–Hastings acceptance rule accounts for the tempered target, the proposal geometry, and any change of coordinates.





## Persistent and truncated persistent sampling

The **particle history** contains populations recorded at earlier stages. The **active population** consists of the particles moved by the mutation kernel at the current stage. The sampling mode determines which historical particles contribute to fitting the proposal geometry and resampling the next active population.

| Sampling mode | Use of particle history |
|---|---|
| `persistent` | reweights the full valid history at the new temperature. Particles from any recorded stage can contribute according to their current importance weights. |
| `truncated_persistent` | reweights the history, trims low-weight entries using an ESS-based criterion, and retains up to `keep_max` of the highest-weight entries. It renormalizes their weights before geometry fitting and resampling. |

Truncation bounds the number of particles used **after reweighting**. Selection depends on current importance weight, so a particle generated early in the run can remain influential at later temperatures.






## Mutation kernels

`jaxpsmc` provides three preconditioned Crank–Nicolson (pCN) mutation kernels. Their main difference is how they identify the directions and scales along which particles should move.

| Kernel | Proposal geometry |
|---|---|
| `pcn` | fits a multivariate Student-$t$ reference to the weighted particles in proposal coordinates. Center, covariance, and degrees of freedom define a heavy-tailed reference for correlated proposals. |
| `li_pcn` | Diagonalizes the weighted empirical covariance and selects the directions with the largest variances. The kernel can use different proposal scales in that subspace and its complement. It requires no likelihood derivatives. |
| `dili_pcn` | Constructs a likelihood-informed subspace from a weighted average of local likelihood-curvature matrices. It estimates particle variability within that subspace and applies a separate pCN move in the complement. |

The difference between `li_pcn` and `dili_pcn`: direction with large particle variance may be weakly constrained by the data, but direction with strong likelihood curvature may have small posterior variance. The empirical kernel identifies directions from **particle spread**, while the DILI kernel uses **likelihood curvature** to select its subspace.






### Resampling

`jaxpsmc` resamples weighted particles to select them for the next mutation stage. The three methods differ in how they draw next sample from the cumulative particle weights.

| Configuration | Ancestor selection |
|---|---|
| `--stratification off --resample mult` | Multinomial resampling draws each ancestor independently with probability equal to its normalized particle weight. |
| `--stratification off --resample syst` | Systematic resampling draws one random offset and uses it to place equally spaced points along the cumulative weight interval. |
| `--stratification on` | Likelihood-ordered stratified resampling sorts particles by cached log likelihood, divides the cumulative weight interval into equal-width strata, and draws one independent uniform point in each stratum. |
| `--stratification off --resample disc` | Low-discrepancy resampling sorts particles by cached log likelihood and uses one shared random offset for all ancestor positions. This balances every likelihood threshold simultaneously across the remaining temperature sequence. |

For any positive increment in inverse temperature, sorting particles by log likelihood also sorts their incremental likelihood factors because

$$
g_i = \exp\!\left(\Delta\beta\,\ell_i\right),
\qquad \Delta\beta > 0,
$$

where $\ell_i$ is the cached log likelihood of particle $i$.

For a fixed weighted particle set, ordering with stratified resampling minimizes the conditional variance of the resampled mean of these factors within the paper’s class of unbiased resampling schemes with independent ancestor draws. Systematic resampling uses a shared offset, so its relative performance and the effect on the final log-evidence estimate remain empirical questions.

The `disc` option turns the shared offset into a dependent randomized-rounding construction. Each output draw keeps the original categorical probability, while the cumulative resampled distribution stays within one count of the target cumulative distribution at every likelihood threshold. This temperature-uniform discrepancy bound is the resampling counterpart of the vector-balancing idea.

### Hardware-aware acceptance rounding

Delayed acceptance can use `dependent_acceptance_mask_jax` to round stage-one acceptance probabilities into a binary mask. One random offset couples the mask decisions, so every proposal keeps its individual acceptance probability while the accepted set stays balanced. Sorting by descending probability groups likely active particles, and a reported padded count gives the block-aligned number of full likelihood evaluations. The construction is JAX-jittable, gradient-free, and works on CPU and GPU.





## Delayed acceptance

Delayed acceptance uses a surrogate likelihood to construct a two-stage acceptance decision. The first stage tests a proposal using a surrogate log acceptance ratio. In the conservative implementation, this ratio is clipped to limit the influence of the surrogate. The second stage corrects for the difference between the full log acceptance ratio and the first-stage ratio. A proposal must pass both stages.

Difference is important when the likelihood is expensive. A two-stage decision can save full likelihood evaluations. 

## Normalizing-flow preconditioning

A normalizing flow is an invertible transformation that gives the mutation kernel a different coordinate system. The sampler maps particles into those coordinates, proposes a move, and maps the proposal back. The acceptance calculation includes the corresponding Jacobian correction.

The development implementation adds two learned preconditioners that can be refitted to weighted particles during annealing.

| Development example setting | Preconditioner |
|---|---|
| `--flow off` | **Sampler** coordinates unchanged. The chosen mutation kernel fits and uses its own proposal geometry. |
| `--flow nfm` | **Normalizing Flow Maps (NFM).** A time-conditioned autoregressive model learns a transformation toward a Gaussian reference. The sampler uses the fitted endpoint map and its inverse during mutation. |
| `--flow cdflow` | **CDFlow.** A structured invertible model combines circulant and diagonal transformations with nonlinear coupling layers. It is fitted to weighted particles using a Gaussian base density. |

For example, `pcn` with CDFlow first maps particles into learned coordinates and then fits a Student-$t$ reference in those coordinates. With `--flow off`, the same kernel fits its Student-$t$ reference directly in the sampler coordinates. In both cases, the inference target is the same tempered posterior.





## JAX implementation

The sampler uses JAX array operations, just-in-time compilation, and vectorization for particle computations on CPU and GPU. Automatic differentiation also supplies the optional curvature calculations for DILI-pCN. [JAX documentation](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html)

## Repositories

- **Core sampler** — SMC algorithms, particle history, mutation kernels, delayed acceptance. [jaxpsmc/jaxpsmc](https://github.com/jaxpsmc/jaxpsmc)
- **Sampling examples** — synthetic benchmarks, numerical experiments, and gravitational-wave inference examples. [jaxpsmc/jaxpsmc-sampling_examples](https://github.com/jaxpsmc/jaxpsmc-sampling_examples)





