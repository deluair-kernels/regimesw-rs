# Frozen empirical inputs

Byte-for-byte copies from `/tmp/sota-data/` on the benchmark host. Vintage is the staged snapshot of 2026-12-25 (source file modification date). No ALFRED revision identifier or upstream download timestamps were supplied. The last observation is a coverage date. Counts exclude the header and include the date column.

| File | Source and units | First to last | Rows × columns | SHA-256 |
|---|---|---|---:|---|
| GDPC1.csv | [FRED GDPC1](https://fred.stlouisfed.org/series/GDPC1), BEA real GDP, quarterly, billions of chained 2017 dollars SAAR | 1947-01-01 to 2026-07-01 | 319 × 2 | f7b5194e63855ae6fa2b9aa7283ada764d3f1437884ab89dbafca4e13f1e0f79 |
| FEDFUNDS.csv | [FRED FEDFUNDS](https://fred.stlouisfed.org/series/FEDFUNDS), effective federal funds rate, monthly percent | 1954-07-01 to 2026-11-01 | 869 × 2 | 7e5e2231b51b81124cf04ec3b8bb9c0fa789fa61a18d0de72560683ab8c02849 |
| ff_mktrf_daily_1926_2026.csv | [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), Fama/French Research Data Factors (daily), Mkt-RF in decimal units, loss_dec = −mkt_rf_dec | 19260701 to 20261030 | 26360 × 3 | 396c5b0c1fd6076e013aa0bdca3808887ed212151e72829a29db9d58dbd8b402 |

The French file is the staged extract, already converted to decimals. No interpolation, resampling, concatenation or winsorization was applied here.
