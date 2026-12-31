//! Conditional Gaussian regime models. Matrices are row-major, times run oldest first.
pub mod breaks;
pub mod girf;
pub mod markov;
mod math;
pub mod threshold;
pub type Result<T> = std::result::Result<T, &'static str>;
pub(crate) fn valid(x: &[f64]) -> bool {
    !x.is_empty() && x.iter().all(|a| a.is_finite())
}
/// Construct aligned response, constant plus AR lags, and delayed transition variable.
pub fn lags(y: &[f64], p: usize, delay: usize) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let m = p.max(delay);
    if !valid(y) || delay == 0 || m >= y.len() {
        return Err("invalid lags or series");
    }
    let mut x = Vec::new();
    let mut q = Vec::new();
    for t in m..y.len() {
        x.push(1.);
        x.extend(y[t - p..t].iter().rev());
        q.push(y[t - delay]);
    }
    Ok((y[m..].to_vec(), x, q))
}
pub mod input;
pub mod regression;
