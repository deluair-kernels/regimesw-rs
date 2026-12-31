//! Two-regime least squares and smooth transitions.
use crate::{math::*, valid, Result};
use statrs::distribution::{ContinuousCDF, FisherSnedecor};
#[derive(Debug)]
pub struct Tar {
    pub cut: f64,
    pub low: Vec<f64>,
    pub high: Vec<f64>,
    pub rss: f64,
    pub sup_lm: f64,
    pub bootstrap_p: Option<f64>,
    pub lr: Vec<(f64, f64)>,
}
impl Tar {
    /// Accepted grid points, preserving disconnected confidence sets.
    pub fn confidence_set(&self, level: f64) -> Result<Vec<f64>> {
        if !(0. < level && level < 1.) {
            return Err("invalid confidence level");
        }
        let c = -2. * (-level.sqrt()).ln_1p();
        Ok(self.lr.iter().filter(|r| r.1 <= c).map(|r| r.0).collect())
    }
    pub fn predict(&self, x: &[f64], q: f64) -> Result<f64> {
        if x.len() != self.low.len() || !valid(x) || !q.is_finite() {
            return Err("invalid predictors");
        }
        Ok(dot(x, if q <= self.cut { &self.low } else { &self.high }))
    }
}
fn check(y: &[f64], x: &[f64], q: &[f64]) -> Result<usize> {
    if !valid(y) || !valid(x) || !valid(q) || q.len() != y.len() || !x.len().is_multiple_of(y.len())
    {
        return Err("invalid regression data");
    }
    Ok(x.len() / y.len())
}
/// Homoskedastic sup-LM with fixed-design Gaussian null bootstrap.
pub fn tar(y: &[f64], x: &[f64], q: &[f64], min: usize, reps: usize, seed: u64) -> Result<Tar> {
    check(y, x, q)?;
    let n = y.len();
    let basis = crate::regression::Basis::new(x, n)?;
    let design = basis.u.transpose();
    let x = design.as_slice();
    let p = basis.u.ncols();
    if min <= p || min > n / 2 {
        return Err("invalid trim");
    }
    let tolerance = dot(y, y) * (n as f64 * f64::EPSILON).powi(2);
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| q[i].total_cmp(&q[j]));
    let row = |i: usize| &x[i * p..][..p];
    let mut qr = Qr::new(p);
    let mut costs = vec![0.; n];
    let mut scan = |v: &[f64], costs: &mut [f64]| -> Result<(usize, f64)> {
        qr.reset();
        for (j, &i) in order.iter().enumerate() {
            costs[j] = qr.cost();
            qr.add(row(i), v[i], 1.)
        }
        let null = qr.cost();
        if !null.is_finite() || null <= 0. {
            return Err("degenerate null regression");
        }
        qr.reset();
        let mut best = 0;
        let mut rss = f64::INFINITY;
        for j in (min..n).rev() {
            let i = order[j];
            qr.add(row(i), v[i], 1.);
            costs[j] += qr.cost();
            if j <= n - min && q[order[j - 1]] < q[i] && costs[j] < rss {
                rss = costs[j];
                best = j
            }
        }
        if best == 0 {
            return Err("no admissible split");
        }
        Ok((best, n as f64 * (1. - rss / null).max(0.)))
    };
    let (j, sup_lm) = scan(y, &mut costs)?;
    let rss = costs[j];
    if rss <= tolerance {
        return Err("perfect threshold fit");
    }
    let lr = (min..=n - min)
        .filter(|&i| q[order[i - 1]] < q[order[i]] && costs[i].is_finite())
        .map(|i| (q[order[i - 1]], n as f64 * (costs[i] - rss) / rss))
        .collect();
    let bootstrap_p = if reps == 0 {
        None
    } else {
        // A split is admissible independently of the simulated response.
        let admissible: Vec<_> = (0..n)
            .map(|i| {
                i >= min && i <= n - min && q[order[i - 1]] < q[order[i]] && costs[i].is_finite()
            })
            .collect();
        let hits = bootstrap(x, &order, &admissible, reps, seed, sup_lm)?;
        Some((1. + hits as f64) / (1. + reps as f64))
    };
    let fit = |ids: &[usize]| {
        let mut qr = Qr::new(p);
        for &i in ids {
            qr.add(row(i), y[i], 1.)
        }
        qr.solve().map(|b| basis.expand(&b))
    };
    Ok(Tar {
        cut: q[order[j - 1]],
        low: fit(&order[..j])?,
        high: fit(&order[j..])?,
        rss,
        sup_lm,
        bootstrap_p,
        lr,
    })
}

fn replay(rotations: &[[f64; 2]], rhs: &mut [f64], mut value: f64) -> f64 {
    for (&[c, s], a) in rotations.iter().zip(rhs) {
        (*a, value) = (c * *a + s * value, c * value - s * *a)
    }
    value * value
}

/// The two triangular factors depend only on X and threshold ordering.
/// Cache rotations once, then each replicate takes O(Tp) work.
fn bootstrap(
    x: &[f64],
    order: &[usize],
    admissible: &[bool],
    reps: usize,
    seed: u64,
    observed: f64,
) -> Result<usize> {
    let n = order.len();
    let p = x.len() / n;
    if x.len() > 16_000_000 {
        return Err("bootstrap workspace too large");
    }
    let mut left = vec![[0.; 2]; x.len()];
    let mut right = left.clone();
    let mut qr = Qr::new(p);
    for (j, &i) in order.iter().enumerate() {
        qr.record(&x[i * p..][..p], &mut left[j * p..][..p])
    }
    qr.reset();
    for (j, &i) in order.iter().enumerate().rev() {
        qr.record(&x[i * p..][..p], &mut right[j * p..][..p])
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(reps.div_ceil(32));
    let block = reps.div_ceil(workers);
    let count = |start: usize| {
        let mut rng = Rng(seed);
        rng.skip_normals(start.wrapping_mul(n));
        let mut v = vec![0.; n];
        let mut costs = vec![0.; n];
        let mut rhs = vec![0.; p];
        let mut hits = 0;
        for _ in start..reps.min(start.saturating_add(block)) {
            for a in &mut v {
                *a = rng.normal()
            }
            rhs.fill(0.);
            let mut null = 0.;
            for (j, &i) in order.iter().enumerate() {
                costs[j] = null;
                null += replay(&left[j * p..][..p], &mut rhs, v[i]);
            }
            rhs.fill(0.);
            let mut suffix = 0.;
            let mut best = f64::INFINITY;
            for (j, &i) in order.iter().enumerate().rev() {
                suffix += replay(&right[j * p..][..p], &mut rhs, v[i]);
                if admissible[j] {
                    best = best.min(costs[j] + suffix)
                }
            }
            if n as f64 * (1. - best / null).max(0.) >= observed {
                hits += 1
            }
        }
        hits
    };
    if workers == 1 {
        return Ok(count(0));
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..reps)
            .step_by(block)
            .map(|start| scope.spawn(move || count(start)))
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().map_err(|_| "bootstrap worker failed"))
            .sum()
    })
}
pub fn setar(y: &[f64], p: usize, d: usize, min: usize, reps: usize, seed: u64) -> Result<Tar> {
    let (y, x, q) = crate::lags(y, p, d)?;
    tar(&y, &x, &q, min, reps, seed)
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Transition {
    Logistic,
    Exponential,
}
impl Transition {
    pub fn weight(self, q: f64, c: f64, gamma: f64) -> f64 {
        match self {
            Self::Logistic => sigmoid(gamma * (q - c)),
            Self::Exponential => -(-gamma * (q - c).powi(2)).exp_m1(),
        }
    }
}
#[derive(Debug)]
pub struct Star {
    pub kind: Transition,
    pub gamma: f64,
    pub center: f64,
    pub base: Vec<f64>,
    pub change: Vec<f64>,
    pub rss: f64,
}
impl Star {
    pub fn predict(&self, x: &[f64], q: f64) -> Result<f64> {
        if x.len() != self.base.len() || !valid(x) || !q.is_finite() {
            return Err("invalid predictors");
        }
        Ok(
            dot(x, &self.base)
                + self.kind.weight(q, self.center, self.gamma) * dot(x, &self.change),
        )
    }
}
fn normalize(q: &[f64]) -> Result<(f64, f64)> {
    let m = q.iter().sum::<f64>() / q.len() as f64;
    let s = (q.iter().map(|a| (a - m).powi(2)).sum::<f64>() / q.len() as f64).sqrt();
    if !(s > 0. && s.is_finite()) {
        return Err("constant or ill-scaled transition variable");
    }
    Ok((m, s))
}
/// Concentrated NLS with a grid of starting values and BFGS.
pub fn star(y: &[f64], x: &[f64], q: &[f64], kind: Transition) -> Result<Star> {
    check(y, x, q)?;
    let basis = crate::regression::Basis::new(x, y.len())?;
    let design = basis.u.transpose();
    let x = design.as_slice();
    let p = basis.u.ncols();
    if y.len() <= 2 * p + 2 {
        return Err("too few observations");
    }
    let (m, s) = normalize(q)?;
    let scale = if kind == Transition::Logistic {
        s
    } else {
        s * s
    };
    let mut r = vec![0.; 2 * p];
    let mut qr = Qr::new(2 * p);
    let mut loss = |z: &[f64]| {
        let g = z[0].exp() / scale;
        let c = m + s * z[1];
        if !(-4.6..=8.).contains(&z[0]) || !c.is_finite() {
            return f64::INFINITY;
        }
        qr.reset();
        let mut mass = 0.;
        for ((row, &a), &b) in x.chunks_exact(p).zip(q).zip(y) {
            let w = kind.weight(a, c, g);
            mass += w;
            r[..p].copy_from_slice(row);
            for j in 0..p {
                r[p + j] = row[j] * w
            }
            qr.add(&r, b, 1.)
        }
        let trim = (0.05 * y.len() as f64).max((p + 1) as f64);
        if mass.min(y.len() as f64 - mass) < trim {
            return f64::INFINITY;
        }
        qr.cost()
    };
    let mut best = (vec![], f64::INFINITY);
    for c in [-1., -0.5, 0., 0.5, 1.] {
        for g in [-1., 1., 3.] {
            let fit = bfgs(vec![g, c], 80, &mut loss);
            if fit.1 < best.1 {
                best = fit
            }
        }
    }
    if !best.1.is_finite() {
        return Err("unidentified STAR model");
    }
    loss(&best.0);
    let mut base = qr.solve()?;
    let change = base.split_off(p);
    Ok(Star {
        kind,
        gamma: best.0[0].exp() / scale,
        center: m + s * best.0[1],
        base: basis.expand(&base),
        change: basis.expand(&change),
        rss: best.1,
    })
}
#[derive(Debug)]
pub struct Linearity {
    pub f: f64,
    pub p_value: f64,
    pub linear_quadratic_cubic_p: [f64; 3],
    pub suggested: Transition,
}
/// Teräsvirta auxiliary regression. X starts with a constant, followed by AR lags.
pub fn terasvirta(y: &[f64], x: &[f64], q: &[f64]) -> Result<Linearity> {
    let p = check(y, x, q)?;
    let n = y.len();
    if p < 2 || n <= 4 * p - 3 || x.chunks_exact(p).any(|r| r[0] != 1.) {
        return Err("expected intercept and lags with residual degrees of freedom");
    }
    let (m, s) = normalize(q)?;
    let mut rss = [0.; 4];
    for (k, v) in rss.iter_mut().enumerate() {
        let mut a = Vec::with_capacity(n * (p + k * (p - 1)));
        for (row, &z) in x.chunks_exact(p).zip(q) {
            a.extend_from_slice(row);
            for j in 1..=k {
                a.extend(row[1..].iter().map(|b| b * ((z - m) / s).powi(j as i32)))
            }
        }
        *v = ols(&a, y)?.1;
        if *v <= 0. {
            return Err("zero residual variance");
        }
    }
    let test = |i: usize, j: usize| {
        let d = ((j - i) * (p - 1)) as f64;
        let e = (n - p - j * (p - 1)) as f64;
        let f = ((rss[i] - rss[j]) / rss[j]).max(0.) * e / d;
        (f, FisherSnedecor::new(d, e).unwrap().sf(f))
    };
    let (f, p_value) = test(0, 3);
    let a = [test(0, 1).1, test(1, 2).1, test(2, 3).1];
    Ok(Linearity {
        f,
        p_value,
        linear_quadratic_cubic_p: a,
        suggested: if a[1] < a[0].min(a[2]) {
            Transition::Exponential
        } else {
            Transition::Logistic
        },
    })
}

impl Tar {
    /// Regression covariance conditional on the selected split. The first
    /// block contains low coefficients, the second contains high coefficients.
    pub fn conditional_fit(
        &self,
        y: &[f64],
        x: &[f64],
        q: &[f64],
        cov: crate::regression::Covariance<'_>,
    ) -> Result<crate::regression::Regression> {
        let p = check(y, x, q)?;
        if p != self.low.len() {
            return Err("wrong number of predictors");
        }
        let mut design = vec![0.; 2 * x.len()];
        for ((dest, row), &a) in design.chunks_exact_mut(2 * p).zip(x.chunks_exact(p)).zip(q) {
            let start = if a <= self.cut { 0 } else { p };
            dest[start..start + p].copy_from_slice(row);
        }
        crate::regression::fit(y, &design, cov)
    }
}
impl Star {
    /// Covariance conditional on the center and slope, in base/change order.
    pub fn conditional_fit(
        &self,
        y: &[f64],
        x: &[f64],
        q: &[f64],
        cov: crate::regression::Covariance<'_>,
    ) -> Result<crate::regression::Regression> {
        let p = check(y, x, q)?;
        if p != self.base.len() {
            return Err("wrong number of predictors");
        }
        let mut design = Vec::with_capacity(2 * x.len());
        for (row, &a) in x.chunks_exact(p).zip(q) {
            let w = self.kind.weight(a, self.center, self.gamma);
            design.extend_from_slice(row);
            design.extend(row.iter().map(|v| v * w));
        }
        crate::regression::fit(y, &design, cov)
    }
}
