# Autoresearch for jaxpsmc

Autoresearch searches for changes to Sequential Monte Carlo (SMC) that reduce sampling time while preserving the target distribution. **Posterior accuracy determines eligibility. The lower confidence bound on speedup determines which eligible candidate becomes the next parent.** A larger speedup cannot compensate for a failed accuracy criterion.

## Research harness

The harness is the Python controller around the agents, Git worktrees and evaluation workers. It evaluates the original sampler (the **baseline**) first. The baseline is the first **parent**, the revision from which a group of candidates branches.

1. **Plan.** Each planner receives the same parent revision and snapshot of prior results as its siblings. It proposes a methodological change, cites supporting literature, explains why the change preserves the target and states a falsifiable prediction.
2. **Implement and review.** The coder edits a separate Git worktree. The controller commits the change. The reviewer checks the cumulative diff, mathematical argument, JAX compatibility and method-family label. A repair requires another review. Only the exact approved revision proceeds to evaluation.
3. **Evaluate and select.** The controller evaluates siblings sequentially and selects a parent after the group finishes. Results from that group enter the next group’s planner context.

The controller limits each group to `children_per_parent`. Development failures and review rejections consume attempts from `max_candidates` but provide no sampling measurements.

## What the evaluator measures

Each worker runs one revision and seed in a separate process. It verifies the checkout, benchmark and execution environment. Timing includes sampler construction and synchronized JAX sampling. Warm timing excludes the preliminary call. Diagnostics and plotting run outside the timer.

For each comparison, the evaluator uses only seeds completed by both revisions. A run that reaches the stage cap before satisfying the SMC stopping rule is incomplete. Completion rates use **all scheduled seeds** as the denominator.

| Metric | Measurement across matched seeds | Qualification rule |
|---|---|---|
| `speedup` | Geometric mean of paired parent-to-candidate wall-time ratios | Lower bound exceeds `min_speedup` |
| `mean_error` | Standardized root mean squared error (RMSE) of each coordinate mean | Every coordinate’s upper bound falls below its tolerance |
| `second_moment_error` | Standardized RMSE of each raw second moment $E[X_j^2]$ | Every coordinate’s upper bound falls below its tolerance |
| `mode_mass_error` | Mean of the largest absolute mode-mass discrepancy per seed, in percentage points | Upper bound falls below its tolerance |
| `sliced_w2` | Mean sliced Wasserstein distance of order 2 across seeds, using reference-scaled coordinates | Upper bound falls below its tolerance |

The evaluator measures quality against a fixed reference sample. Each tolerance is the metric’s `absolute_limit`. Parent errors appear alongside candidate errors for context. The evaluator does not use `max_degradation`. A candidate can therefore qualify with larger errors than its parent if all bounds satisfy the absolute limits.

## Statistical decision

Let $n$ be the number of matched seeds. For each statistic $z_s$, the evaluator computes individual one-sided Student’s $t$ bounds at confidence level $1-\alpha$ using the sample standard deviation $s_z$.

$$
L_z = \bar z - t_{1-\alpha,n-1}\frac{s_z}{\sqrt n},
\qquad
U_z = \bar z + t_{1-\alpha,n-1}\frac{s_z}{\sqrt n}.
$$

- **Speed.** For seed $s$, use $z_s=\log(T_{P,s}/T_{C,s})$, where $P$ denotes the parent and $C$ the candidate. The reported speedup is $\exp(\bar z)$ and the ranking statistic is $\exp(L_z)$.
- **Moments.** For each coordinate and each $f(x)\in\{x,x^2\}$, use $z_s=[(\overline{f}_{C,s}-\overline{f}_{R})/\operatorname{sd}_{R}(f)]^2$, where $R$ denotes the reference sample. The evaluator compares $U_z$ with the squared tolerance and reports results on the RMSE scale.
- **Mode mass and sliced distance.** Use the per-seed discrepancy directly. Compare $U_z$ with the corresponding tolerance.

The one-sided p-values test whether speed exceeds its threshold or error falls below its limit. The bounds are exact under independent, normally distributed seed statistics. In particular, squared errors can be skewed. With few seeds, the approximation can be poor. Adaptive selection makes these comparisons exploratory.

## How the next parent is chosen

The controller stops if the baseline fails the minimum completion requirements. For each evaluated child, it applies the following rules in order.

| Condition | Verdict |
|---|---|
| Scheduled results are missing | Inconclusive |
| Candidate completion rate is below `min_completion_rate` | Rejected |
| Parent completion rate is below the minimum or fewer than `min_pairs` seeds match | Inconclusive |
| Speedup’s upper bound is below the minimum, or any error’s lower bound exceeds its limit | Rejected |
| A required bound is unavailable, including zero sample variance, or a threshold remains unresolved | Inconclusive |
| Every speed and quality requirement passes strictly | Qualified |

Among qualified siblings, the controller selects the largest speedup lower bound against the **current parent**. Exact ties favor the first evaluated sibling. If none qualifies, the parent stays in place. The report also compares descendants with the original baseline. Only the parent comparison determines promotion.

For example, suppose `min_speedup = 1.15` and both siblings meet all accuracy and completion requirements. A candidate with estimated speedup **1.30×** and lower bound **1.22×** wins over one with estimated speedup **1.40×** and lower bound **1.17×**. The first candidate has the stronger lower bound.

## Audit trail

`runner.py` coordinates the search. `search/` manages agent sessions, worktrees and lineage. `evaluation/` runs and scores revisions. `reporting/report.py` writes `mathematical_campaign_report.html`. The campaign retains its manifest, SQLite records and candidate source snapshots, including partial snapshots for development failures. Promotion chooses the next starting revision without merging it into the main branch.
