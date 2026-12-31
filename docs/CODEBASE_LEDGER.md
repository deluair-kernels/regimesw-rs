# Codebase ledger

All paths below are relative to `crates/regimesw-core/src` unless indicated. Input matrices are contiguous row-major slices. Series run from oldest to newest.

| Source | Responsibility | Test receipt |
|---|---|---|
| `lib.rs`, `math.rs` | Lag alignment, streaming weighted Givens QR, inverse BFGS with Armijo backtracking, seeded SplitMix64 and Box–Muller | Regression residual reconstruction and independent SciPy least squares |
| `markov.rs` | Log-space forward and scaled backward passes, sparse history updates, transition M-step, weighted VAR fits, generalized EM, parallel starts, grid filter | Enumeration of 256 paths, marginal and pair consistency, three-state VAR, binary TVTP reproducibility, GARCH persistence, tiled versus scalar posterior |
| `threshold.rs` | Two QR sweeps per sorted threshold scan, null simulation, LR inversion, profiled STAR, auxiliary polynomial regressions | Tied threshold rejection, seeded bootstrap, confidence set inclusion, both NLS prediction errors, SciPy F survival probability |
| `breaks.rs` | Triangular segment costs in a dense array, minimum-length dynamic programming, backtracking, sequential split | Trimming, first sequential F identity, exhaustive two-date SciPy search |
| `girf.rs` | Paired trajectories, online sample variance, conditional Gaussian MS-VAR shocks | Linear propagation and correlated reduced-form impact |
| `../../regimesw-cli/src` | Univariate CLI and in-process grid timer | Python exercises the CLI and checks every timed kernel output |

## Parameter and output conventions

- `Inference` contains T × K filtered and smoothed arrays and (T−1) × K × K consecutive-state probabilities in time, origin, destination order. T excludes conditioned lags. At the first modeled observation the prior is uniform over states or complete Hamilton histories.
- `Fit::transition_matrix` decodes the constant logits against destination K−1 or evaluates a TVTP row. TVTP coefficients are grouped by origin and predict destination 1. Include a constant in the design when needed.
- VAR blocks are grouped by state. Each equation has a constant and lag vectors in descending recency, followed after all equations by the packed lower Cholesky triangle in row order. Its diagonal is `sqrt(variance_floor) + exp(raw)`.
- Hamilton parameters are K means, p common slopes and K log excess variances. Add the floor after exponentiation. GARCH stores a common mean and K triples decoded by `garch_coefficients`.
- The filter reuses the forward array for smoothed history weights after the reverse sweep consumes each row. No allocation occurs per transition, threshold candidate, break candidate, or simulation step. Optimizer setup and model updates allocate workspace.

## Reproduction

Run `scripts/verify.sh` from a checkout. The release integration suite in `../tests/suite.rs` contains 12 tests. The script checks formatting, Clippy, hosted workflows and tracked runner files, builds the binaries, then runs `benchmarks/check.py`. SciPy rebuilds the conditional densities for MS-AR, Hamilton AR(1) and MS-GARCH from the CLI coefficients, filters in probability space and compares likelihoods and every smoothed marginal at absolute tolerance 1e−9. This checks evaluation at the fitted parameters, not global optimality. The benchmark requires identical float64 bit patterns for 8,192 outputs. Raw times and hashes are in [results.json](../benchmarks/results.json).

The two data files are public-domain statsmodels macrodata real GDP and real consumption, originally compiled by Skipper Seabold from FRED. Each contains 100 times consecutive natural log differences from 1959Q1–2009Q3, saved to 15 significant digits. Consumption is used only in multivariate tests.
