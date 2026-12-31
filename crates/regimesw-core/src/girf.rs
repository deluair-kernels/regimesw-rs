//! Koop–Pesaran–Potter conditional simulation with paired future innovations.
use crate::{math::Rng, valid, Result};
#[derive(Debug)]
pub struct Response {
    pub mean: Vec<f64>,
    pub standard_error: Vec<f64>,
}
/// Average over a supplied distribution of initial histories (select by regime).
/// State is arbitrary, e.g. lags, variances and regime. The callback mutates state
/// and writes all response coordinates. The uniform draw drives regime changes.
/// At impact, the specified innovation replaces one independent standard normal.
/// Subsequent responses use identical innovations in each pair.
pub fn simulate(
    histories: &[&[f64]],
    horizon: usize,
    draws: usize,
    dimension: usize,
    shock: (usize, f64),
    seed: u64,
    step: impl Fn(&mut [f64], &[f64], f64, &mut [f64]),
) -> Result<Response> {
    if histories.is_empty()
        || histories
            .iter()
            .any(|x| !valid(x) || x.len() != histories[0].len())
        || shock.0 >= dimension
        || !shock.1.is_finite()
        || draws < 2
        || horizon == 0
    {
        return Err("invalid simulation inputs");
    }
    let size = horizon
        .checked_mul(dimension)
        .ok_or("simulation too large")?;
    let mut mean = vec![0.; size];
    let mut m2 = mean.clone();
    let mut a = histories[0].to_vec();
    let mut b = a.clone();
    let mut eps = vec![0.; dimension];
    let mut y = eps.clone();
    let mut z = eps.clone();
    let mut rng = Rng(seed);
    for r in 1..=draws {
        let x = histories[(rng.uniform() * histories.len() as f64) as usize % histories.len()];
        a.copy_from_slice(x);
        b.copy_from_slice(x);
        for t in 0..horizon {
            for e in &mut eps {
                *e = rng.normal()
            }
            let u = rng.uniform();
            y.fill(f64::NAN);
            z.fill(f64::NAN);
            step(&mut a, &eps, u, &mut y);
            if t == 0 {
                eps[shock.0] = shock.1
            }
            step(&mut b, &eps, u, &mut z);
            for j in 0..dimension {
                let i = t * dimension + j;
                let diff = z[j] - y[j];
                if !diff.is_finite() {
                    return Err("nonfinite simulated response");
                }
                let delta = diff - mean[i];
                mean[i] += delta / r as f64;
                m2[i] += delta * (diff - mean[i])
            }
        }
    }
    for v in &mut m2 {
        *v = (*v / (draws as f64 * (draws - 1) as f64)).sqrt()
    }
    Ok(Response {
        mean,
        standard_error: m2,
    })
}

/// Regime-conditioned MS-VAR GIRF. History contains lag vectors, most recent first.
/// The regime is fixed at impact. The shock is in marginal standard deviations
/// of a reduced-form residual. Conditional Gaussian projection preserves correlation
/// without imposing a recursive identification order. TVTP models use a fixed
/// scenario row for every subsequent transition.
pub fn ms_var(
    fit: &crate::markov::Fit,
    history: &[f64],
    regime: usize,
    scenario: &[f64],
    shock: (usize, f64),
    simulation: Simulation,
) -> Result<Response> {
    use crate::math::dot;
    let crate::markov::Model::Var { dim: d, lags } = fit.model else {
        return Err("expected a switching VAR");
    };
    let tr = fit.transition_matrix(scenario)?;
    let k = fit.regimes;
    if d == 0
        || regime >= k
        || shock.0 >= d
        || d.checked_mul(lags) != Some(history.len())
        || history.iter().any(|v| !v.is_finite())
        || d > fit.parameters.len()
    {
        return Err("invalid VAR history or regime");
    }
    let p = history.len() + 1;
    let block = d * p + d * (d + 1) / 2;
    if fit.parameters.len() != block * k {
        return Err("invalid fitted parameters");
    }
    let mut parameters = fit.parameters.clone();
    for b in parameters.chunks_exact_mut(block) {
        for i in 0..d {
            let v = &mut b[d * p + i * (i + 3) / 2];
            *v = v.exp() + fit.variance_floor.sqrt()
        }
    }
    // Rotate the standard normal vector by a Householder reflection so the selected
    // reduced-form residual is precisely sigma_j times innovation j at impact.
    let j = shock.0;
    let start = regime * block + d * p + j * (j + 1) / 2;
    let mut v = parameters[start..][..j + 1].to_vec();
    let sigma = dot(&v, &v).sqrt();
    v[j] += sigma;
    let norm = dot(&v, &v).sqrt();
    for x in &mut v {
        *x /= norm
    }
    let mut state = history.to_vec();
    state.extend([regime as f64, 0.]);
    simulate(
        &[&state],
        simulation.horizon,
        simulation.draws,
        d,
        shock,
        simulation.seed,
        |state, e, u, out| {
            let m = history.len();
            let mut r = state[m] as usize;
            let first = state[m + 1] == 0.;
            if !first {
                let mut c = 0.;
                let row = &tr[r * k..][..k];
                r = row
                    .iter()
                    .position(|a| {
                        c += a;
                        c >= u
                    })
                    .unwrap_or(k - 1)
            }
            let b = &parameters[r * block..];
            let factor = if first { 2. * dot(&v, e) } else { 0. };
            for (i, y) in out.iter_mut().enumerate() {
                let l = &b[d * p + i * (i + 1) / 2..][..i + 1];
                let mut innovation = dot(l, e);
                if first {
                    innovation = factor * dot(l, &v) - innovation
                }
                *y = b[i * p] + dot(&b[i * p + 1..][..m], &state[..m]) + innovation
            }
            if lags > 0 {
                state.copy_within(..m - d, d);
                state[..d].copy_from_slice(out)
            }
            state[m] = r as f64;
            state[m + 1] = 1.;
        },
    )
}
#[derive(Clone, Copy, Debug)]
pub struct Simulation {
    pub horizon: usize,
    pub draws: usize,
    pub seed: u64,
}
