//! Conditional Gaussian switching models. The current state is the least significant
//! base-K digit in a Hamilton history.
use crate::{math::*, valid, Result};
use statrs::function::erf::erfc;
#[derive(Clone, Copy, Debug)]
pub enum Link {
    Logit,
    Probit,
}
#[derive(Clone, Copy, Debug)]
pub enum Model {
    /// VAR(p), including univariate switching intercept and slope AR.
    Var { dim: usize, lags: usize },
    /// Mean-adjusted Hamilton AR with common autoregressive coefficients.
    Hamilton { lags: usize },
    /// Parallel GARCH(1,1) recursions with a common mean.
    Garch,
}
#[derive(Clone, Copy)]
pub struct Tvtp<'a> {
    pub x: &'a [f64],
    pub link: Link,
}
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub regimes: usize,
    pub starts: usize,
    pub em: usize,
    pub polish: usize,
    pub seed: u64,
    pub variance_floor: f64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            regimes: 2,
            starts: 8,
            em: 60,
            polish: 25,
            seed: 42,
            variance_floor: 1e-7,
        }
    }
}
#[derive(Debug)]
pub struct Inference {
    pub log_likelihood: f64,
    pub filtered: Vec<f64>,
    pub smoothed: Vec<f64>,
    pub pairs: Vec<f64>,
}
#[derive(Debug)]
pub struct Fit {
    pub model: Model,
    pub regimes: usize,
    pub parameters: Vec<f64>,
    /// Transition logits (or binary TVTP coefficients), grouped by origin.
    pub transition: Vec<f64>,
    pub link: Option<Link>,
    pub variance_floor: f64,
    pub inference: Inference,
    pub em_steps: usize,
    pub start: usize,
}
fn add(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if m == f64::NEG_INFINITY {
        m
    } else {
        m + (-(a - b).abs()).exp().ln_1p()
    }
}
fn sum(x: &[f64]) -> f64 {
    x.iter().copied().fold(f64::NEG_INFINITY, add)
}
struct Filter {
    alpha: Vec<f64>,
    beta: Vec<f64>,
    scratch: Vec<f64>,
    scale: Vec<f64>,
    out: Inference,
}
impl Filter {
    fn new(n: usize, k: usize, h: usize) -> Self {
        Self {
            alpha: vec![0.; n * h],
            beta: vec![0.; h],
            scratch: vec![0.; h],
            scale: vec![0.; n],
            out: Inference {
                log_likelihood: 0.,
                filtered: vec![0.; n * k],
                smoothed: vec![0.; n * k],
                pairs: vec![0.; (n - 1) * k * k],
            },
        }
    }
    fn run(&mut self, k: usize, h: usize, e: &[f64], tr: &[f64], smooth: bool) -> f64 {
        let n = self.scale.len();
        let mut ll = 0.;
        for t in 0..n {
            let (a, b) = self.alpha.split_at_mut(t * h);
            let b = &mut b[..h];
            if t == 0 {
                b.fill(-(h as f64).ln())
            } else {
                b.fill(f64::NEG_INFINITY);
                let p = if tr.len() == k * k {
                    tr
                } else {
                    &tr[(t - 1) * k * k..]
                };
                for (i, &v) in a[a.len() - h..].iter().enumerate() {
                    let off = i * k % h;
                    for j in 0..k {
                        b[off + j] = add(b[off + j], v + p[i % k * k + j])
                    }
                }
            }
            for (u, &v) in b.iter_mut().zip(&e[t * h..]) {
                *u += v
            }
            let s = sum(b);
            if !s.is_finite() {
                return f64::NEG_INFINITY;
            }
            self.scale[t] = s;
            ll += s;
            for u in b {
                *u -= s
            }
        }
        if !smooth {
            return ll;
        }
        self.out.log_likelihood = ll;
        self.out.filtered.fill(0.);
        self.out.smoothed.fill(0.);
        self.out.pairs.fill(0.);
        self.beta.fill(0.);
        for t in (0..n).rev() {
            for i in 0..h {
                let a = self.alpha[t * h + i];
                self.out.filtered[t * k + i % k] += a.exp();
                self.alpha[t * h + i] = (a + self.beta[i]).exp();
                self.out.smoothed[t * k + i % k] += self.alpha[t * h + i]
            }
            if t == 0 {
                break;
            }
            for i in 0..h {
                let mut z = f64::NEG_INFINITY;
                for j in 0..k {
                    let next = i * k % h + j;
                    let index = (t - 1) * k * k + i % k * k + j;
                    let b = tr[if tr.len() == k * k {
                        index % (k * k)
                    } else {
                        index
                    }] + e[t * h + next]
                        + self.beta[next]
                        - self.scale[t];
                    z = add(z, b);
                    self.out.pairs[index] += (self.alpha[(t - 1) * h + i] + b).exp()
                }
                self.scratch[i] = z
            }
            std::mem::swap(&mut self.beta, &mut self.scratch);
        }
        ll
    }
}
/// Log emissions T by K, transition probabilities K by K (constant) or T-1 by K by K.
/// The initial distribution is uniform.
pub fn infer(k: usize, log_emissions: &[f64], transition: &[f64]) -> Result<Inference> {
    if k < 2
        || k > log_emissions.len()
        || !log_emissions.len().is_multiple_of(k)
        || log_emissions
            .iter()
            .any(|a| a.is_nan() || *a == f64::INFINITY)
    {
        return Err("invalid emissions");
    }
    let n = log_emissions.len() / k;
    let block = k.checked_mul(k).ok_or("too many regimes")?;
    if block > 20_000_000 / n {
        return Err("state workspace too large");
    }
    if !(transition.len() == block || transition.len() == (n - 1) * block)
        || transition.chunks_exact(k).any(|r| {
            r.iter().any(|a| !a.is_finite() || *a < 0.)
                || (r.iter().sum::<f64>() - 1.).abs() > 1e-10
        })
    {
        return Err("invalid transition matrix");
    }
    let tr: Vec<_> = transition.iter().map(|a| a.ln()).collect();
    let mut f = Filter::new(n, k, k);
    if !f.run(k, k, log_emissions, &tr, true).is_finite() {
        return Err("impossible observation");
    }
    Ok(f.out)
}
struct Data<'a> {
    y: &'a [f64],
    model: Model,
    tv: Option<Tvtp<'a>>,
    k: usize,
    h: usize,
    n: usize,
    d: usize,
    p: usize,
    r: usize,
    b: usize,
    floor: f64,
    x: Vec<f64>,
}
fn transition_logs(k: usize, r: usize, tv: Option<Tvtp<'_>>, z: &[f64], out: &mut [f64]) {
    for (t, block) in out.chunks_exact_mut(k * k).enumerate() {
        for (i, row) in block.chunks_exact_mut(k).enumerate() {
            if let Some(tv) = tv {
                let a = dot(&tv.x[t * r..][..r], &z[i * r..][..r]);
                match tv.link {
                    Link::Logit => {
                        row[0] = -softplus(a);
                        row[1] = -softplus(-a)
                    }
                    Link::Probit => {
                        for (j, v) in row.iter_mut().enumerate() {
                            *v = (0.5
                                * erfc(
                                    if j == 0 { a } else { -a } * std::f64::consts::FRAC_1_SQRT_2,
                                ))
                            .max(1e-300)
                            .ln()
                        }
                    }
                }
            } else {
                row[..k - 1].copy_from_slice(&z[i * (k - 1)..][..k - 1]);
                row[k - 1] = 0.;
                let s = sum(row);
                for a in row {
                    *a -= s
                }
            }
        }
    }
}

impl Fit {
    /// Transition probabilities in origin-major order. Supply one TVTP row,
    /// including any intercept, or an empty slice for constant probabilities.
    pub fn transition_matrix(&self, x: &[f64]) -> Result<Vec<f64>> {
        let k = self.regimes;
        if !(2..=64).contains(&k) || !self.transition.len().is_multiple_of(k) {
            return Err("invalid fitted dimensions");
        }
        let r = self.transition.len() / k;
        if self.link.is_some() {
            if k != 2 || x.len() != r || !valid(x) {
                return Err("expected one TVTP row");
            }
        } else if !x.is_empty() || r != k - 1 {
            return Err("invalid constant transition design");
        }
        let mut out = vec![0.; k * k];
        transition_logs(
            k,
            r,
            self.link.map(|link| Tvtp { x, link }),
            &self.transition,
            &mut out,
        );
        for v in &mut out {
            *v = v.exp()
        }
        if !valid(&out) {
            return Err("invalid transition probabilities");
        }
        Ok(out)
    }
}
impl Data<'_> {
    fn transitions(&self, z: &[f64], out: &mut [f64]) {
        let k = self.k;
        transition_logs(k, self.r, self.tv, z, out);
    }
    fn emissions(&self, z: &[f64], out: &mut [f64], work: &mut [f64]) {
        let (k, d, p) = (self.k, self.d, self.p);
        let c = std::f64::consts::TAU.ln();
        match self.model {
            Model::Hamilton { lags } => {
                for (t, row) in out.chunks_exact_mut(self.h).enumerate() {
                    for (i, v) in row.iter_mut().enumerate() {
                        let j = i % k;
                        let mut u = self.y[t + lags] - z[j];
                        let mut state = i;
                        for l in 0..lags {
                            state /= k;
                            u -= z[k + l] * (self.y[t + lags - l - 1] - z[state % k])
                        }
                        let var = self.floor + z[k + lags + j].exp();
                        *v = -0.5 * (c + var.ln() + u * u / var)
                    }
                }
            }
            Model::Garch => {
                for j in 0..k {
                    let (w, a, b) =
                        garch_coefficients(z[1 + j * 3..][..3].try_into().unwrap(), self.floor);
                    let mut var = w / (1. - a - b);
                    for (t, &y) in self.y.iter().enumerate() {
                        let u = y - z[0];
                        out[t * k + j] = -0.5 * (c + var.ln() + u * u / var);
                        var = w + a * u * u + b * var
                    }
                }
            }
            Model::Var { lags, .. } => {
                for j in 0..k {
                    let block = &z[j * self.b..];
                    let l = &block[p * d..];
                    let mut logdet = 0.;
                    for i in 0..d {
                        let s = self.floor.sqrt() + l[i * (i + 3) / 2].exp();
                        work[d + i] = s;
                        logdet += s.ln()
                    }
                    for (t, x) in self.x.chunks_exact(p).enumerate() {
                        let mut v = d as f64 * c + 2. * logdet;
                        for i in 0..d {
                            let u = self.y[(t + lags) * d + i] - dot(x, &block[i * p..][..p]);
                            let a = (u - dot(&work[..i], &l[i * (i + 1) / 2..][..i])) / work[d + i];
                            work[i] = a;
                            v += a * a
                        }
                        out[t * k + j] = -0.5 * v
                    }
                }
            }
        }
    }
    fn regress(&self, w: &[f64], z: &mut [f64]) -> Result<()> {
        let (p, d, k) = (self.p, self.d, self.k);
        let y = &self.y[p - 1..];
        let mut qr = Qr::new(p);
        let mut u = vec![0.; d];
        for j in 0..k {
            let block = &mut z[j * self.b..][..self.b];
            for i in 0..d {
                qr.reset();
                for (t, x) in self.x.chunks_exact(p).enumerate() {
                    qr.add(x, y[t * d + i], w[t * k + j])
                }
                block[i * p..][..p].copy_from_slice(&qr.solve()?)
            }
            let (coef, l) = block.split_at_mut(d * p);
            l.fill(0.);
            let mut mass = 0.;
            for (t, x) in self.x.chunks_exact(p).enumerate() {
                let a = w[t * k + j];
                mass += a;
                for i in 0..d {
                    u[i] = y[t * d + i] - dot(x, &coef[i * p..][..p]);
                    for m in 0..=i {
                        l[i * (i + 1) / 2 + m] += a * u[i] * u[m]
                    }
                }
            }
            for i in 0..d {
                let start = i * (i + 1) / 2;
                for m in 0..=i {
                    let other = m * (m + 1) / 2;
                    let v = l[start + m] / mass - dot(&l[start..start + m], &l[other..other + m]);
                    l[start + m] = if i == m {
                        (v.max(0.) + self.floor).sqrt()
                    } else {
                        v / l[other + m]
                    }
                }
            }
            for i in 0..d {
                let a = &mut l[i * (i + 3) / 2];
                *a = (*a - self.floor.sqrt()).max(1e-14).ln()
            }
        }
        Ok(())
    }
}
fn softplus(a: f64) -> f64 {
    a.max(0.) + (-a.abs()).exp().ln_1p()
}
/// Decode one GARCH block (log omega, alpha logit, beta logit).
pub fn garch_coefficients(z: [f64; 3], floor: f64) -> (f64, f64, f64) {
    let m = z[1].max(z[2]).max(0.);
    let a = (z[1] - m).exp();
    let b = (z[2] - m).exp();
    let s = 0.999999 / ((-m).exp() + a + b);
    (floor + z[0].exp(), s * a, s * b)
}
fn expected(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .filter(|(_, w)| **w > 0.)
        .map(|(v, w)| -v * w)
        .sum()
}
impl Data<'_> {
    fn start(&self, o: Options, id: usize) -> Result<Fit> {
        let mut rng = Rng(o.seed.wrapping_add((id as u64).wrapping_mul(7919)));
        let (k, h, n, d) = (self.k, self.h, self.n, self.d);
        let m = self.y.iter().step_by(d).sum::<f64>() / (self.y.len() / d) as f64;
        let s = (self
            .y
            .iter()
            .step_by(d)
            .map(|a| (a - m).powi(2))
            .sum::<f64>()
            / (self.y.len() / d) as f64)
            .sqrt()
            .max(self.floor.sqrt());
        let mut z = vec![
            0.;
            self.b * k
                + match self.model {
                    Model::Hamilton { lags } => lags,
                    Model::Garch => 1,
                    _ => 0,
                }
        ];
        let mut f = Filter::new(n, k, h);
        let mut e = vec![0.; n * h];
        let mut tr = vec![
            0.;
            if self.tv.is_some() {
                (n - 1) * k * k
            } else {
                k * k
            }
        ];
        let mut work = vec![0.; 2 * d];
        let mut u = vec![0.; k * self.r];
        let stay = if id == 0 {
            0.85
        } else {
            0.15 + 0.83 * rng.uniform()
        };
        for j in 0..k {
            let center = if id == 0 {
                2. * j as f64 / (k - 1) as f64 - 1.
            } else {
                rng.normal()
            };
            if self.tv.is_some() {
                u[j * self.r] = if j == 0 { -stay } else { stay }
            } else {
                for l in 0..k - 1 {
                    let a = (stay * (k - 1) as f64 / (1. - stay)).ln();
                    u[j * self.r + l] = if j == k - 1 {
                        -a
                    } else if j == l {
                        a
                    } else {
                        0.
                    }
                }
            }
            match self.model {
                Model::Hamilton { lags } => {
                    z[j] = m + s * center;
                    z[k + lags + j] = (s * s).ln()
                }
                Model::Garch => {
                    z[0] = m;
                    z[1 + j * 3] = (0.08 * s * s * center.exp()).ln();
                    z[2 + j * 3] = rng.uniform();
                    z[3 + j * 3] = 1. + 2. * rng.uniform()
                }
                Model::Var { .. } => {
                    for t in 0..n {
                        let v = (self.y[self.p - 1 + t * d] - m) / s;
                        f.out.smoothed[t * k + j] = 0.01
                            + (-(v - center).powi(2)).exp()
                                * (if id == 0 {
                                    1.
                                } else {
                                    0.1 + 2. * rng.uniform()
                                })
                    }
                }
            }
        }
        if matches!(self.model, Model::Var { .. }) {
            self.regress(&f.out.smoothed, &mut z)?
        }
        let mut steps = 0;
        self.transitions(&u, &mut tr);
        self.emissions(&z, &mut e, &mut work);
        let mut ll = f.run(k, h, &e, &tr, true);
        if !ll.is_finite() {
            return Err("invalid initial likelihood");
        }
        for _ in 0..o.em {
            let mut v = u.clone();
            if self.tv.is_some() {
                v = bfgs(v, 12, |a| {
                    self.transitions(a, &mut tr);
                    expected(&tr, &f.out.pairs)
                })
                .0
            } else {
                for i in 0..k {
                    let count = |j: usize| {
                        f.out.pairs[i * k + j..]
                            .iter()
                            .step_by(k * k)
                            .sum::<f64>()
                            .max(1e-12)
                    };
                    let base = count(k - 1);
                    for j in 0..k - 1 {
                        v[i * (k - 1) + j] = (count(j) / base).ln()
                    }
                }
            }
            let mut a = z.clone();
            if matches!(self.model, Model::Var { .. }) {
                if self.regress(&f.out.smoothed, &mut a).is_err() {
                    break;
                }
            } else {
                a = bfgs(a, 8, |b| {
                    self.emissions(b, &mut e, &mut work);
                    expected(&e, &f.alpha)
                })
                .0
            }
            self.transitions(&v, &mut tr);
            self.emissions(&a, &mut e, &mut work);
            let next = f.run(k, h, &e, &tr, true);
            if !next.is_finite() || next < ll {
                break;
            }
            z = a;
            u = v;
            steps += 1;
            let delta = next - ll;
            ll = next;
            if delta < 1e-8 * (1. + ll.abs()) {
                break;
            }
        }
        let cut = z.len();
        z.extend(u);
        let (mut parameters, _) = bfgs(z, o.polish, |a| {
            self.transitions(&a[cut..], &mut tr);
            self.emissions(&a[..cut], &mut e, &mut work);
            -f.run(k, h, &e, &tr, false)
        });
        let transition = parameters.split_off(cut);
        self.transitions(&transition, &mut tr);
        self.emissions(&parameters, &mut e, &mut work);
        if !f.run(k, h, &e, &tr, true).is_finite() {
            return Err("invalid fitted likelihood");
        }
        Ok(Fit {
            model: self.model,
            regimes: k,
            parameters,
            transition,
            link: self.tv.map(|v| v.link),
            variance_floor: self.floor,
            inference: f.out,
            em_steps: steps,
            start: id,
        })
    }
}
fn prepare<'a>(y: &'a [f64], model: Model, tv: Option<Tvtp<'a>>, o: Options) -> Result<Data<'a>> {
    let k = o.regimes;
    if !valid(y)
        || !(2..=64).contains(&k)
        || o.starts == 0
        || !o.variance_floor.is_finite()
        || o.variance_floor <= 0.
    {
        return Err("invalid data or fit options");
    }
    let (d, l) = match model {
        Model::Var { dim, lags } => (dim, lags),
        Model::Hamilton { lags } => (1, lags),
        Model::Garch => (1, 0),
    };
    if d == 0 || !y.len().is_multiple_of(d) || l >= y.len() / d {
        return Err("invalid dimensions");
    }
    let n = y.len() / d - l;
    let p = 1 + l * d;
    if n <= p || n < k {
        return Err("insufficient observations");
    }
    let h = if matches!(model, Model::Hamilton { .. }) {
        k.checked_pow(u32::try_from(l + 1).map_err(|_| "history overflow")?)
            .ok_or("history overflow")?
    } else {
        k
    };
    if h > 20_000_000 / n || k * k > 20_000_000 / n {
        return Err("state workspace too large");
    }
    let r = if let Some(t) = tv {
        if k != 2 || !valid(t.x) || t.x.len() % (n - 1) != 0 {
            return Err("TVTP needs two regimes and T-1 finite design rows");
        }
        let r = t.x.len() / (n - 1);
        if r >= n - 1 || r > 4096 || crate::regression::Basis::new(t.x, n - 1)?.u.ncols() != r {
            return Err("unidentified TVTP design");
        }
        r
    } else {
        k - 1
    };
    if d > 128 {
        return Err("too many VAR dimensions");
    }
    let b = match model {
        Model::Var { .. } => p * d + d * (d + 1) / 2,
        Model::Garch => 3,
        _ => 2,
    };
    if b * k + k * r > 8192 {
        return Err("too many BFGS parameters");
    }
    let mut x = Vec::new();
    if matches!(model, Model::Var { .. }) {
        for t in l..y.len() / d {
            x.push(1.);
            for j in 1..=l {
                x.extend_from_slice(&y[(t - j) * d..][..d])
            }
        }
    }
    if !x.is_empty() && crate::regression::Basis::new(&x, n)?.u.ncols() != p {
        return Err("unidentified VAR lags");
    }
    Ok(Data {
        y,
        model,
        tv,
        k,
        h,
        n,
        d,
        p,
        r,
        b,
        floor: o.variance_floor,
        x,
    })
}
/// Parallel deterministic starts with generalized EM and joint likelihood polishing.
/// TVTP rows correspond to transitions into the second and subsequent modeled observations.
pub fn fit(y: &[f64], model: Model, tv: Option<Tvtp<'_>>, o: Options) -> Result<Fit> {
    let data = &prepare(y, model, tv, o)?;
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(o.starts);
    let compare = |a: &Fit, b: &Fit| {
        a.inference
            .log_likelihood
            .total_cmp(&b.inference.log_likelihood)
            .then(b.start.cmp(&a.start))
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|i| {
                scope.spawn(move || {
                    (i..o.starts)
                        .step_by(workers)
                        .filter_map(|j| data.start(o, j).ok())
                        .max_by(compare)
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|h| h.join().expect("fit worker failed"))
            .max_by(compare)
            .ok_or("all starts failed")
    })
}
/// Filter many two-state transition specifications over shared emission likelihoods.
/// p00 and p11 are stay probabilities. Writes final state-zero posterior and
/// cumulative filtered state-zero probability. Uses a uniform initial prior.
pub fn filter_grid(
    emissions: &[[f64; 2]],
    p00: &[f64],
    p11: &[f64],
    posterior: &mut [f64],
    occupancy: &mut [f64],
) -> Result<()> {
    let n = p00.len();
    if n == 0
        || [p11.len(), posterior.len(), occupancy.len()]
            .iter()
            .any(|&m| m != n)
        || emissions.is_empty()
        || p00.iter().chain(p11).any(|v| !(0.0..=1.0).contains(v))
        || emissions
            .iter()
            .flatten()
            .any(|v| !v.is_normal() || *v <= 0. || *v > f64::MAX / 2.)
    {
        return Err("invalid grid or emission likelihoods");
    }
    let [l, r] = emissions[0];
    let p = l / (l + r);
    // Keep small fixed-width blocks live across observations. Independent lanes
    // hide the division latency without reassociating floating point operations.
    const LANES: usize = 256;
    for start in (0..n).step_by(LANES) {
        let end = (start + LANES).min(n);
        let width = end - start;
        let mut stay = [0.; LANES];
        let mut enter = [0.; LANES];
        stay[..width].copy_from_slice(&p00[start..end]);
        for (v, b) in enter.iter_mut().zip(&p11[start..end]) {
            *v = 1. - b
        }
        let mut post = [p; LANES];
        let mut mass = post;
        for &[a, b] in &emissions[1..] {
            for i in 0..LANES {
                let v = post[i];
                let q = v * stay[i] + (1. - v) * enter[i];
                let z = q * a;
                post[i] = z / (z + (1. - q) * b);
                mass[i] += post[i];
            }
        }
        posterior[start..end].copy_from_slice(&post[..width]);
        occupancy[start..end].copy_from_slice(&mass[..width]);
    }
    Ok(())
}

impl Fit {
    /// Conditional information criteria and expected state occupancies.
    pub fn diagnostics(&self) -> Diagnostics {
        let mut occupancy = vec![0.; self.regimes];
        for row in self.inference.smoothed.chunks_exact(self.regimes) {
            for (a, b) in occupancy.iter_mut().zip(row) {
                *a += b
            }
        }
        let n = self.inference.smoothed.len() / self.regimes;
        let parameters = self.parameters.len() + self.transition.len();
        let dev = -2. * self.inference.log_likelihood;
        Diagnostics {
            n,
            parameters,
            aic: dev + 2. * parameters as f64,
            bic: dev + (n as f64).ln() * parameters as f64,
            occupancy,
        }
    }
}
#[derive(Debug)]
pub struct Diagnostics {
    pub n: usize,
    pub parameters: usize,
    pub aic: f64,
    pub bic: f64,
    pub occupancy: Vec<f64>,
}

/// Evaluate parallel GARCH paths at a common long-run variance target.
/// Each lane returns the next variance and sum of in-sample variances.
/// Squared innovations are shared by all paths, as in the MS-GARCH E-step.
pub fn variance_grid(
    squares: &[f64],
    target: f64,
    alpha: &[f64],
    beta: &[f64],
    forecast: &mut [f64],
    cumulative: &mut [f64],
) -> Result<()> {
    let n = alpha.len();
    if n == 0
        || beta.len() != n
        || forecast.len() != n
        || cumulative.len() != n
        || !target.is_finite()
        || target <= 0.
        || !valid(squares)
        || squares.iter().any(|v| *v < 0.)
        || alpha
            .iter()
            .zip(beta)
            .any(|(&a, &b)| !(a >= 0. && b >= 0. && a + b < 1.))
    {
        return Err("invalid variance grid");
    }
    const LANES: usize = 32;
    for start in (0..n).step_by(LANES) {
        let end = (start + LANES).min(n);
        let width = end - start;
        let mut a = [0.; LANES];
        let mut b = [0.; LANES];
        a[..width].copy_from_slice(&alpha[start..end]);
        b[..width].copy_from_slice(&beta[start..end]);
        let mut omega = [0.; LANES];
        for i in 0..LANES {
            omega[i] = (1. - a[i] - b[i]) * target
        }
        let mut h = [target; LANES];
        let mut mass = [0.; LANES];
        // Amortize loads of coefficients and stores of path state over four dates.
        let (batches, tail) = squares.as_chunks::<4>();
        for batch in batches {
            for i in 0..LANES {
                for &square in batch {
                    mass[i] += h[i];
                    h[i] = omega[i] + a[i] * square + b[i] * h[i];
                }
            }
        }
        for &square in tail {
            for i in 0..LANES {
                mass[i] += h[i];
                h[i] = omega[i] + a[i] * square + b[i] * h[i];
            }
        }
        forecast[start..end].copy_from_slice(&h[..width]);
        cumulative[start..end].copy_from_slice(&mass[..width]);
    }
    if !valid(forecast) || !valid(cumulative) {
        return Err("variance overflow");
    }
    Ok(())
}

/// Predictive moments including both innovation and regime uncertainty.
#[derive(Debug)]
pub struct Forecast {
    pub probabilities: Vec<f64>,
    pub mean: Vec<f64>,
    pub covariance: Vec<f64>,
}

impl Fit {
    fn evaluation<'a>(&self, y: &'a [f64], design: &'a [f64]) -> Result<Data<'a>> {
        if self.link.is_none() && !design.is_empty() {
            return Err("unexpected transition covariates");
        }
        let tv = self.link.map(|link| Tvtp { x: design, link });
        let data = prepare(
            y,
            self.model,
            tv,
            Options {
                regimes: self.regimes,
                variance_floor: self.variance_floor,
                ..Options::default()
            },
        )?;
        let extra = match self.model {
            Model::Hamilton { lags } => lags,
            Model::Garch => 1,
            _ => 0,
        };
        if self.parameters.len() != data.b * data.k + extra
            || self.transition.len() != data.r * data.k
            || !valid(&self.parameters)
            || !valid(&self.transition)
        {
            return Err("invalid fitted parameters");
        }
        Ok(data)
    }
    /// Inverse outer product of conditional prediction scores. Supply the estimation
    /// sample and TVTP matrix. Order is raw emission parameters then transition logits.
    pub fn opg_se(&self, y: &[f64], design: &[f64]) -> Result<Vec<f64>> {
        let data = self.evaluation(y, design)?;
        let (k, h, n) = (data.k, data.h, data.n);
        let cut = self.parameters.len();
        let mut z = self.parameters.clone();
        z.extend_from_slice(&self.transition);
        let p = z.len();
        if p >= n || p > 20_000_000 / n {
            return Err("insufficient observations or score workspace too large");
        }
        let mut f = Filter::new(n, k, h);
        let mut e = vec![0.; n * h];
        let mut tr = vec![
            0.;
            if data.tv.is_some() {
                (n - 1) * k * k
            } else {
                k * k
            }
        ];
        let mut work = vec![0.; 2 * data.d];
        let mut scores = vec![0.; n * p];
        for j in 0..p {
            let base = z[j];
            let step = f64::EPSILON.cbrt() * (1. + base.abs());
            for sign in [1., -1.] {
                z[j] = base + sign * step;
                data.transitions(&z[cut..], &mut tr);
                data.emissions(&z[..cut], &mut e, &mut work);
                if !f.run(k, h, &e, &tr, false).is_finite() {
                    return Err("nonfinite likelihood perturbation");
                }
                for (row, &s) in scores.chunks_exact_mut(p).zip(&f.scale) {
                    row[j] += sign * s
                }
            }
            z[j] = base;
            for row in scores.chunks_exact_mut(p) {
                row[j] /= 2. * step
            }
        }
        let basis = crate::regression::Basis::new(&scores, n)?;
        if basis.u.ncols() != p {
            return Err("singular score information");
        }
        let se: Vec<_> = basis.map.row_iter().map(|r| r.norm()).collect();
        if !valid(&se) {
            return Err("nonfinite standard errors");
        }
        Ok(se)
    }

    /// Refilter the supplied history and integrate over all next states.
    /// TVTP takes the historical design and one future scenario row separately.
    pub fn forecast(&self, y: &[f64], design: &[f64], next: &[f64]) -> Result<Forecast> {
        let data = self.evaluation(y, design)?;
        let (k, h, n, d) = (data.k, data.h, data.n, data.d);
        let transition = self.transition_matrix(next)?;
        let z = &self.parameters;
        let mut f = Filter::new(n, k, h);
        let mut e = vec![0.; n * h];
        let mut tr = vec![
            0.;
            if data.tv.is_some() {
                (n - 1) * k * k
            } else {
                k * k
            }
        ];
        data.transitions(&self.transition, &mut tr);
        data.emissions(z, &mut e, &mut vec![0.; 2 * d]);
        if !f.run(k, h, &e, &tr, false).is_finite() {
            return Err("invalid history likelihood");
        }
        let mut weights = vec![0.; h];
        for (i, a) in f.alpha[(n - 1) * h..].iter().enumerate() {
            let mass = a.exp();
            for j in 0..k {
                weights[i * k % h + j] += mass * transition[i % k * k + j]
            }
        }
        let mut probabilities = vec![0.; k];
        let mut means = vec![0.; h * d];
        let mut covariance = vec![0.; d * d];
        for (i, &weight) in weights.iter().enumerate() {
            let j = i % k;
            probabilities[j] += weight;
            match self.model {
                Model::Hamilton { lags } => {
                    let mut state = i;
                    let mut mu = z[j];
                    for lag in 0..lags {
                        state /= k;
                        mu += z[k + lag] * (y[y.len() - 1 - lag] - z[state % k]);
                    }
                    means[i] = mu;
                    covariance[0] += weight * (self.variance_floor + z[k + lags + j].exp());
                }
                Model::Garch => {
                    let (w, a, b) = garch_coefficients(
                        z[1 + j * 3..][..3].try_into().unwrap(),
                        self.variance_floor,
                    );
                    let mut variance = w / (1. - a - b);
                    for v in y {
                        variance = w + a * (v - z[0]).powi(2) + b * variance
                    }
                    means[i] = z[0];
                    covariance[0] += weight * variance;
                }
                Model::Var { lags, .. } => {
                    let block = &z[j * data.b..];
                    let l = &block[d * data.p..];
                    let lower = |r: usize, c: usize| {
                        let a = l[r * (r + 1) / 2 + c];
                        if r == c {
                            self.variance_floor.sqrt() + a.exp()
                        } else {
                            a
                        }
                    };
                    for r in 0..d {
                        let coeff = &block[r * data.p..];
                        let mut mu = coeff[0];
                        for lag in 0..lags {
                            mu += dot(
                                &coeff[1 + lag * d..][..d],
                                &y[y.len() - (lag + 1) * d..][..d],
                            )
                        }
                        means[i * d + r] = mu;
                        for c in 0..d {
                            covariance[r * d + c] += weight
                                * (0..=r.min(c))
                                    .map(|a| lower(r, a) * lower(c, a))
                                    .sum::<f64>();
                        }
                    }
                }
            }
        }
        let mut mean = vec![0.; d];
        for (row, &w) in means.chunks_exact(d).zip(&weights) {
            for r in 0..d {
                mean[r] += w * row[r]
            }
        }
        for (row, &w) in means.chunks_exact(d).zip(&weights) {
            for r in 0..d {
                for c in 0..d {
                    covariance[r * d + c] += w * (row[r] - mean[r]) * (row[c] - mean[c])
                }
            }
        }
        if !valid(&mean) || !valid(&covariance) {
            return Err("nonfinite forecast");
        }
        Ok(Forecast {
            probabilities,
            mean,
            covariance,
        })
    }
}
