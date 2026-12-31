# regimesw-rs

Rust estimators for latent regimes, observable transitions and structural breaks. The core uses double precision, scoped worker threads and one direct dependency, `statrs`, for distribution functions. The command line accepts a single whitespace-separated series without a header.

## Quick start

```sh
cargo build --release --bin regimesw
target/release/regimesw hamilton benchmarks/gdp.txt 2
target/release/regimesw tar benchmarks/gdp.txt 2 1 30 999
target/release/regimesw breaks benchmarks/gdp.txt 1 1 30 3
```

The positional arguments after the file are AR order, threshold delay, minimum segment size and either bootstrap replications or maximum breaks. Break dates index the first row of each new segment, starting at zero **after** lag alignment. Other commands are `msar`, `garch`, `lstar`, `estar` and `test`. Multivariate models, exogenous thresholds, time-varying transitions and impulse responses use the library.

```toml
[dependencies]
regimesw-core = { git = "https://github.com/deluair/regimesw-rs" }
```

```rust
use regimesw_core::{markov::{fit, Model, Options}, threshold::setar, Result};

fn analyze(growth: &[f64]) -> Result<()> {
    let ms = fit(growth, Model::Hamilton { lags: 2 }, None, Options::default())?;
    let tar = setar(growth, 2, 1, 30, 999, 42)?;
    println!("Transition matrix {:?}", ms.transition_matrix(&[])?);
    println!("Threshold {} with 95% set {:?}", tar.cut, tar.confidence_set(0.95)?);
    Ok(())
}
```

## Methods

- **Latent states.** Hamilton AR centers each lag on its own regime mean. The filter retains all K^(p+1) histories. Krolzig-style MS-VAR fits state-specific intercepts, slopes and full covariances. A scalar VAR gives a switching regression AR. Filardo-style binary TVTP uses logit or probit on each origin's covariates. Kim smoothing recovers state and adjacent-state probabilities.
- **Volatility.** Haas–Mittnik–Paolella MS-GARCH updates every variance path as h[j,t] = ω[j] + α[j] ε[t−1]² + β[j] h[j,t−1]. A common mean defines innovations. Each path starts at its unconditional variance with α + β < 1.
- **Estimation.** Eight deterministic starts by default. Each runs EM with weighted QR or generalized EM with numerical conditional maximization, then joint BFGS polishing. The highest finite conditional log likelihood wins.
- **Thresholds.** Tong TAR or SETAR splits at q ≤ c. Hansen's homoskedastic sup-LM is T(1 − min RSS(c)/RSS₀). The fixed-design Gaussian bootstrap refits both models on every draw. LR inversion accepts grid points with T(RSS(c)/min RSS − 1) ≤ −2 log(1 − √level).
- **Smooth transitions.** Profiled nonlinear least squares fits x′b + G x′d with logistic G or G = 1 − exp(−γ(q−c)²). Teräsvirta's cubic auxiliary regression supplies a joint F test and sequential block tests. The smallest quadratic-block p-value favors ESTAR after linearity rejection.
- **Breaks.** Bai–Perron pure structural change minimizes segment RSS in O(T²) time for fixed regressor and break counts, with O(T²) storage. The sequential L+1 versus L F statistic searches one additional split holding earlier dates fixed.
- **Responses.** Koop–Pesaran–Potter GIRFs average paired shocked and baseline paths with shared future draws. `girf::ms_var` conditions on the impact regime and a reduced-form innovation. `girf::simulate` accepts custom nonlinear dynamics and initial histories.

## Local verification and performance

Run `scripts/verify.sh` with current stable Rust, rustfmt, Clippy, Clang, Python 3, NumPy and SciPy. All checks run locally. See the [ledger](docs/CODEBASE_LEDGER.md) for parameter layouts, data provenance and test coverage.

[Measured medians and raw samples](benchmarks/results.json) on Apple M4. Two warmups precede nine timed runs per implementation. Each run filters 202 quarterly U.S. GDP growth observations for 4,096 transition pairs, repeated 64 times. The timers exclude process startup, input parsing, shared SciPy emission construction and output. Clang uses `-O3 -ffp-contract=off`. All 4,096 final probabilities and 4,096 cumulative occupancies must agree bit for bit.

| Implementation | Median (ms) | Time / Rust time |
|---|---:|---:|
| Rust release | 27.248 | 1.000× |
| Clang -O3 | 26.599 | 0.976× |
| Python / NumPy | 215.254 | 7.900× |

This benchmark measures the two-state transition grid only. It does not estimate speedups for fitting, bootstrap tests or break detection.

## Statistical limits

Conditional Gaussian fits use uniform initial regime weights. State labels are arbitrary. Multi-start optimization cannot guarantee a global maximum or stationary AR dynamics. Hamilton history storage grows exponentially. TVTP requires two states and T−1 aligned design rows. STAR fitting requires at least 5% of total weight and at least one more observation than regressors in each component, with standardized log slope in [−4.6, 8]. Threshold inference assumes homoskedastic innovations. Sequential break statistics require break-test critical values, since the split date is selected by search. Handle missing values and scaling before fitting.

MIT licensed.
