# Codebase ledger

The workspace contains the library `crates/regimesw-core` and command line package `crates/regimesw-cli`. Core paths below are relative to `crates/regimesw-core/src`. Input matrices are row-major and observations run oldest first.

## Upgrade audit

| Earlier constraint | Current implementation | Remaining boundary |
|---|---|---|
| Whitespace-only CLI with no missing-data policy | `input.rs` selects CSV headers and JSON fields in requested order and retains the original row interval | No calendar inference or imputation. Whitespace text has no column names. |
| Streaming QR rejected all aliases | `regression.rs` computes a thin SVD and exposes rank, coefficients, leverage, residuals, RSS, covariance, SEs and Durbin–Watson | The design must be tall. Zero rank, unidentified VAR or TVTP designs and rank loss within candidate segments are rejected. |
| No regression covariance options | SVD-based covariance in linear models and conditional TAR/STAR designs, plus likelihood OPG for switching models | No post-selection correction, nonlinear transition-parameter SEs or small-sample OPG adjustment. |
| Constant transition logs rebuilt at every date | `markov.rs` reuses one K × K log matrix for constant transitions. TVTP retains a block for each date. | Smoothing still needs the history array and pair outputs. Numerical gradients and dense inverse BFGS limit large systems. |
| No predictive distribution summary | `Fit::forecast` refilters history, shifts the state distribution once, then combines component means and covariances | One observation ahead. Excludes parameter uncertainty. |
| Repeated QR of fixed bootstrap designs | `threshold.rs` records forward and backward Givens rotations once. Each null draw takes O(Tp) work with worker-local buffers and a deterministic random stream offset. | Two rotation arrays require O(Tp) memory. Cached bootstrap caps the reduced design at 16 million entries. |
| Quadratic segment-cost storage | `breaks.rs` visits segment starts in order and updates all reachable break counts before discarding each cost. Centered online moments accelerate mean shifts. | Time remains quadratic for fixed positive maximum break count. DP tables are limited to 32 million entries each. |
| One short repeated GDP filter benchmark without R | `benchmarks/check.py` runs the complete daily book once per sample on two public library kernels, alongside native C, NumPy and R | Shared preparation and end-to-end fitting are outside timed sections. |

## Statistical conventions

### Regression

For X = U S V′, retain singular values above T ε s₁ and set B = V S⁻¹ on that subspace. Coefficients are B U′y. Regression covariances transform the score covariance by B and B′. Minimum-norm output gives one representative of an equivalence class when X is aliased. TAR, STAR and break searches use U and transform coefficients back to the supplied basis. Streaming QR excludes locally rank-deficient candidates at a diagonal tolerance of 1e−12 relative to the largest diagonal.

- Classical covariance uses RSS / (T − rank). HC0 uses raw squared residuals. HC1 multiplies by T / (T − rank). HC2 and HC3 divide by one minus leverage to powers one and two. Bartlett HAC uses weights 1 − lag / (bandwidth + 1) without a degrees-of-freedom multiplier.
- CRV1 multiplies cluster score outer products by G/(G−1) × (T−1)/(T−rank). CRV2 under an identity working covariance and CRV3 apply powers −½ and −1 of I − U_g′U_g to each cluster score. CRV3 also multiplies by (G−1)/G. The code rejects singular deletion matrices. Group IDs can be noncontiguous.
- Wild bootstrap uses independent Rademacher signs on fixed-design residuals and sample covariance across coefficient perturbations. Wild SEs differ from the Gaussian null draws for the sup-LM test. Durbin–Watson is a descriptive residual statistic, particularly with lagged responses.

### Switching models and GIRFs

- `Inference` contains T × K filtered and smoothed arrays and (T−1) × K × K pair probabilities ordered by time, origin and destination. T excludes conditioned lags. The log-space forward pass starts uniformly over states or complete histories. The backward pass reuses the history array for smoothed weights. Hamilton uses K^(p+1) histories with the current state in the least significant base-K digit.
- `Fit::transition_matrix` decodes constant logits against destination K−1 or evaluates one binary TVTP row. Logit or probit coefficients are grouped by origin and predict destination 1. Supply T−1 rows including any constant, starting at the second modeled observation. The CLI adds the TVTP intercept.
- VAR blocks are grouped by state. Each equation has an intercept and lag vectors in descending recency. The packed lower Cholesky triangle follows all equations in row order. Diagonal entries decode as sqrt(variance floor) + exp(raw). Conditional covariance is L L′.
- Hamilton parameters are K means, p common slopes and K log excess variances. GARCH stores a common mean and K triples decoded by `garch_coefficients`. Paths start at ω/(1−α−β), use the same squared innovation and satisfy α+β < 1.
- `Fit::opg_se` uses centered differences of each conditional log density including propagation of filtering uncertainty. The inverse score cross-product is obtained by SVD. Parameter order is emission block followed by transition block. Information criteria count both. Label switching, boundary probabilities and weak separation can invalidate regular inference.
- `girf.rs` pairs counterfactual and baseline draws. `ms_var` fixes the impact regime, rotates standard normals by a Householder reflection for a marginal reduced-form shock and uses a fixed future scenario. Reported uncertainty is Monte Carlo standard error.

### Thresholds and breaks

- TAR uses q ≤ c, excludes ties across the split, and computes T(1 − min RSS / null RSS). The bootstrap uses (1 + exceedances)/(1 + draws). For level α, the LR set retains all admissible c satisfying T(RSS(c)/min RSS − 1) ≤ −2 log(1−√α).
- Profiled STAR fits x′b + G x′d with logistic G or 1 − exp(−γ(q−c)²). Each side must have mass at least max(0.05 T, rank + 1). Standardized log slopes lie in [−4.6, 8]. The Teräsvirta auxiliary regression adds linear, quadratic and cubic interactions in order. Interpret the smallest quadratic-block p-value as favoring ESTAR only after rejecting linearity.
- The Bai–Perron DP returns a globally optimal partition for each count. Selected coefficients are refitted and reported RSS is accumulated with compensation. Prefix and suffix QR sweeps find the best extra split conditional on existing dates. The F statistic uses pooled residual degrees of freedom T−(L+2)rank. Break dates index the first row of a new segment.

## Reproduction and checks

Run `./scripts/verify.sh` from a checkout. The script rejects tracked runner files and hosted workflows, runs rustfmt, Clippy and release tests, compiles the native binaries, validates data hashes against [the manifest](../data/MANIFEST.md), reruns the comparisons and checks the README tables. The `--record` option refreshes [the archive](../benchmarks/results.json) and tables.

| Check | Independent evidence |
|---|---|
| `../tests/suite.rs` | Enumeration of 256 latent paths, filtering and smoothing identities, constant and time-varying transitions, three-state VAR, predictive mixtures, GARCH persistence, partial grid blocks, correlated GIRFs, both STAR forms, serial versus cached bootstrap, trimming, aliasing, covariance limits, missing rows and invalid inputs |
| `benchmarks/check.py` | SciPy conditional densities and backward smoothing at fitted MS-AR, Hamilton and GARCH parameters, exhaustive GDP split and two-break searches, F survival probabilities, order-two Hamilton predictive moments, prefix-moment funds-rate DP and direct residual reconstruction |
| Regression parity | statsmodels classical, HC0–HC3, HAC(4) and CRV1, plus direct observation-space CRV2/3 eigendecompositions on blocks of 12 GDP observations |
| Grid parity | Rust and C use separate coefficient, state and sum arrays. Base R and NumPy operate across the grid at each date. All 1,024 values per kernel are checked at absolute tolerance 1e−10. Hashes cover little-endian binary64 output in final-state then cumulative order. |

The filter grid crosses 32 evenly spaced p00 values from 0.85 to 0.999 with 16 p11 values from 0.5 to 0.99. The variance grid crosses 32 α values from 0.01 to 0.095 with 16 β values from 0.70 to 0.90. Its initial variance is the mean squared demeaned daily return and ω = (1−α−β) times that target. Rust processes four consecutive dates per variance block and handles any remainder separately. Each process warms twice then takes nine in-process samples. Kernel times include validation and array updates. R wall times use Sys.time converted to nanoseconds. Conversion does not imply nanosecond clock resolution.

Legacy fixtures `benchmarks/gdp.txt` and `consumption.txt` come from statsmodels macrodata real GDP and real consumption compiled by Skipper Seabold from FRED. They contain 100 times consecutive natural log differences for 1959Q1–2009Q3 at 15 significant digits. They support regression tests. The published empirical tables use the frozen CSV files.
