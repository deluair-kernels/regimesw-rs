# regimesw-rs

Conditional Gaussian regime switching, threshold regression and multiple structural breaks in Rust. The library takes row-major arrays in time order. The CLI reads named fields from CSV or JSON and also accepts whitespace-separated series.

## Run the empirical examples

```sh
cargo build --release --locked --bin regimesw
bin=target/release/regimesw
"$bin" ar data/GDPC1.csv 2 --columns GDPC1 --growth --se hac:4
"$bin" tar data/GDPC1.csv 2 1 48 999 --columns GDPC1 --growth --se hc3
"$bin" hamilton data/GDPC1.csv 2 --columns GDPC1 --growth --se opg
"$bin" breaks data/FEDFUNDS.csv 0 1 120 3 --columns FEDFUNDS
"$bin" lstar benchmarks/gdp.txt 2 1
```

After the file, positions specify AR order, delay, minimum segment length and either bootstrap draws or maximum breaks. Defaults are 1, 1, 15% rounded up and 499 draws or 3 breaks. Breaks ignore delay and report the zero-based first row in the new segment after lag alignment. Use order 0 for changes in the mean.

- Select fields with `--columns y,x1,x2`. CSV needs a header. JSON accepts arrays of records or a numeric array without column names. The reader preserves file order. Check dates and frequency before estimation.
- Empty fields, JSON nulls, absent fields, NA, N/A, NaN and a single dot are missing. Default behavior is to stop. `--longest` chooses the earliest longest contiguous complete interval and prints its original half-open row range. `--growth` then applies 100 times the natural log ratio to every selected column.
- `ols` adds an intercept and uses the first column as the response. `ar` builds lags. Both accept `--se classical|hc0|hc1|hc2|hc3|hac:4|wild:999|crv1|crv2|crv3`. Replace 4 or 999 with the desired bandwidth or draw count. Cluster estimators consume the last column as a numeric group ID. Transform series before adding IDs. TAR and STAR report these SEs conditional on the selected transition.
- `msar`, `msvar`, `hamilton` and `garch` accept `--se opg` for raw model parameters. For example, `regimesw msvar macro.csv 2 --columns growth,inflation,spread --tvtp probit` fits two responses with an intercept and contemporaneous spread in each transition equation. Supply a predetermined predictor if forecasting. Constant-transition fits also print a one-step forecast. The TVTP library forecast takes a separate future scenario.

## Empirical results

The [data manifest](data/MANIFEST.md) identifies the frozen inputs. Quarterly US real GDP spans 1947Q1 through 2026Q3. Log differencing and two lags leave 316 observations. The threshold search requires at least 48 observations per side and uses 999 fixed-design Gaussian null draws with seed 42. A p-value of 0.001 is the smallest attainable with that draw count. The Hamilton forecast is conditional on this sample and fitted parameters.

Monthly federal funds rates span July 1954 through November 2026. The intercept-only search requires 120 months per segment. With two breaks, reoptimizing both dates moves the later split to September 1991. Adding a split while holding the one-break solution fixed retains July 2001. The sequential F column needs search-adjusted critical values.

<!-- results -->
| GDP growth model | Estimate | Diagnostic |
|---|---|---|
| AR(2) | Lag 1 slope 0.11790, HAC(4) SE 0.14772 | RSS 372.9592 |
| SETAR(2), delay 1 | Cut 0.06656%, RSS 326.3646 | Sup-LM 39.4786, bootstrap p = 0.001 |
| Hamilton AR(2) | Next-quarter mean 0.79527%, SD 0.75418 pp | Log likelihood -394.8343 |

| Rate breaks | Globally optimal first months | RSS | Additional month with old dates fixed | Sequential F |
|---:|---|---:|---|---:|
| 0 | None | 10766.4277 | 2001-07 | 426.3723 |
| 1 | 2001-07 | 7217.1737 | 1968-04 | 359.3202 |
| 2 | 1968-04, 1991-09 | 4891.0993 | 2001-09 | 166.9345 |
| 3 | 1973-02, 1991-01, 2001-09 | 4061.3249 | 2016-12 | 18.9367 |

### Same-host kernel timings

Apple M4, 10 cores, one thread per timed kernel. Each median uses nine runs after two warmups.

| Kernel | Engine | Median ms | Engine time / Rust time | Output sum | Max absolute error vs Rust |
|---|---|---:|---:|---:|---:|
| Filter | Rust | 5.368417 | 1.000× | 11442790.755335012 | 0 |
| Filter | Clang | 5.303000 | 0.988× | 11442790.755335012 | 0 |
| Filter | R | 68.957090 | 12.845× | 11442790.755335012 | 0 |
| Filter | Python / NumPy | 89.549375 | 16.681× | 11442790.755335012 | 0 |
| Variance | Rust | 2.122500 | 1.000× | 1564.905463380551 | 0 |
| Variance | Clang | 2.211000 | 1.042× | 1564.905463380551 | 0 |
| Variance | R | 33.513069 | 15.789× | 1564.905463380551 | 0 |
| Variance | Python / NumPy | 33.933750 | 15.988× | 1564.905463380551 | 0 |
<!-- end results -->

[Raw measurements](benchmarks/results.json) include input and output hashes, tool versions, samples in nanoseconds, and covariance checks. Each kernel processes all 26,360 daily market excess returns from July 1926 through October 2026 across 512 specifications, or 13,496,320 lane observations. Inputs are shared across engines. The filter uses Gaussian densities at the sample mean with daily scales 0.008 and 0.025 and returns final state-zero probability and cumulative occupancy. The variance grid updates targeted GARCH(1,1) paths on squared demeaned returns and returns next variance and cumulative in-sample variance. These are parameter sweeps. Estimation, parsing, emission construction and process startup are outside the timers.

Rust uses native CPU tuning and release optimization with fat LTO and one codegen unit. Clang uses `-O3 -mcpu=native -ffp-contract=off` on Apple Silicon to match Rust floating-point contraction. NumPy and base R vectorize over independent specifications. Each engine must agree with Rust to absolute error 1e−10 on every output. Speed ratios apply only to these kernels. No EViews or Stata timing is claimed.

## Library

```toml
[dependencies]
regimesw-core = { git = "https://github.com/deluair/regimesw-rs" }
```

```rust
use regimesw_core::{markov::{fit, Model, Options}, threshold::setar, Result};

fn analyze(growth: &[f64]) -> Result<()> {
    let ms = fit(growth, Model::Hamilton { lags: 2 }, None, Options::default())?;
    let forecast = ms.forecast(growth, &[], &[])?;
    let tar = setar(growth, 2, 1, 48, 999, 42)?;
    println!("Mean {:?}, threshold set {:?}", forecast.mean, tar.confidence_set(0.95)?);
    Ok(())
}
```

- Hamilton AR centers each lag on its own historical state. Krolzig-style MS-VAR switches intercepts, slopes and full covariances. Binary Filardo TVTP supports logit or probit. Kim smoothing returns marginals and adjacent-state probabilities. Haas–Mittnik–Paolella MS-GARCH updates all variance paths with common-mean innovations.
- Eight deterministic starts run in scoped threads by default. Each uses EM with weighted QR or numerical conditional maximization followed by joint BFGS. The highest finite conditional likelihood wins. Forecasts average over the predictive mixture including regime uncertainty.
- `threshold::tar` accepts an external threshold series. `setar` uses a delayed response. Hansen sup-LM inference uses a fixed design and LR inversion retains disconnected confidence sets. `test` runs Teräsvirta joint and block tests. `lstar` and `estar` profile linear coefficients during multistart NLS.
- `breaks::bai_perron` estimates pure structural change in all coefficients with O(T²) time for fixed break and regressor counts and O(T × (1 + maximum breaks)) DP storage.
- `girf::ms_var` estimates regime-conditioned Koop–Pesaran–Potter responses with correlated Gaussian shocks. `girf::simulate` supports custom dynamics and empirical histories. Paired paths share future innovations.

## Limits and verification

State labels are arbitrary. A uniform prior over initial states or histories conditions on observed lags. Hamilton storage grows exponentially. Multistart fitting guarantees neither a global optimum nor stationary AR slopes. OPG assumes regular identification. Singular scores are rejected. Linear SVD returns minimum-norm estimates for aliased columns. Individual aliased effects are unidentified. TAR inference assumes homoskedastic disturbances and STAR restricts slope and regime mass. Uncertainty in selected dates or transitions is excluded from conditional regression SEs. See the [ledger](docs/CODEBASE_LEDGER.md) for formulas, restrictions and independent checks.

Run `./scripts/verify.sh` locally with current stable Rust, rustfmt, Clippy, Clang and Python with NumPy, SciPy and statsmodels. It uses Rscript when available and chooses Python from `PYTHON`, the staged scientific venv, or PATH. A normal run writes fresh measurements to `target/results.json` and checks the published tables. Use `./scripts/verify.sh --record` to replace the archive and regenerate those tables. There are no hosted workflows.

MIT licensed.
