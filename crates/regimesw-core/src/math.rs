use crate::Result;
pub struct Rng(pub u64);
impl Rng {
    // Each Box-Muller draw consumes two successive SplitMix64 words.
    pub fn skip_normals(&mut self, n: usize) {
        self.0 = self
            .0
            .wrapping_add(0x9e3779b97f4a7c15u64.wrapping_mul(2).wrapping_mul(n as u64))
    }
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 11) as f64 + 0.5) / 9007199254740992.
    }
    pub fn normal(&mut self) -> f64 {
        (-2. * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
    }
}
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
pub fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
/// Streaming Givens rotations on [X | y].
pub struct Qr {
    r: Vec<f64>,
    row: Vec<f64>,
    rss: f64,
}
impl Qr {
    pub fn new(p: usize) -> Self {
        Self {
            r: vec![0.; p * (p + 1)],
            row: vec![0.; p + 1],
            rss: 0.,
        }
    }
    pub fn reset(&mut self) {
        self.r.fill(0.);
        self.rss = 0.
    }
    pub fn add(&mut self, x: &[f64], y: f64, w: f64) {
        self.rotate(x, y, w, |_, _, _| {})
    }
    /// Record the fixed-design rotations for replay on bootstrap responses.
    pub fn record(&mut self, x: &[f64], rotations: &mut [[f64; 2]]) {
        rotations.fill([1., 0.]);
        self.rotate(x, 0., 1., |i, c, s| rotations[i] = [c, s])
    }
    fn rotate(&mut self, x: &[f64], y: f64, w: f64, mut save: impl FnMut(usize, f64, f64)) {
        let p = x.len();
        let s = w.sqrt();
        for (v, u) in self.row.iter_mut().zip(x) {
            *v = u * s
        }
        self.row[p] = y * s;
        for (i, r) in self.r.chunks_exact_mut(p + 1).enumerate() {
            let b = self.row[i];
            if b == 0. {
                continue;
            }
            let a = r[i];
            let h = a.hypot(b);
            let (c, s) = (a / h, b / h);
            save(i, c, s);
            r[i] = h;
            for (u, v) in r[i + 1..].iter_mut().zip(&mut self.row[i + 1..]) {
                (*u, *v) = (c * *u + s * *v, c * *v - s * *u)
            }
        }
        self.rss += self.row[p] * self.row[p]
    }
    pub fn cost(&self) -> f64 {
        let m = self.row.len();
        let scale = self
            .r
            .chunks_exact(m)
            .enumerate()
            .map(|(i, r)| r[i])
            .fold(0., f64::max);
        if self
            .r
            .chunks_exact(m)
            .enumerate()
            .any(|(i, r)| r[i] <= scale * 1e-12)
        {
            f64::INFINITY
        } else {
            self.rss
        }
    }
    pub fn solve(&self) -> Result<Vec<f64>> {
        if !self.cost().is_finite() {
            return Err("rank deficient regression");
        }
        let p = self.row.len() - 1;
        let mut b = vec![0.; p];
        for i in (0..p).rev() {
            let r = &self.r[i * (p + 1)..];
            b[i] = (r[p] - dot(&r[i + 1..p], &b[i + 1..])) / r[i]
        }
        Ok(b)
    }
}
pub fn ols(x: &[f64], y: &[f64]) -> Result<(Vec<f64>, f64)> {
    let p = x.len() / y.len();
    let mut qr = Qr::new(p);
    for (r, &v) in x.chunks_exact(p).zip(y) {
        qr.add(r, v, 1.)
    }
    Ok((qr.solve()?, qr.cost()))
}
pub fn bfgs(mut x: Vec<f64>, iters: usize, mut f: impl FnMut(&[f64]) -> f64) -> (Vec<f64>, f64) {
    let n = x.len();
    let mut v = f(&x);
    if !v.is_finite() || iters == 0 {
        return (x, v);
    }
    let mut h = vec![0.; n * n];
    for i in 0..n {
        h[i * n + i] = 1.
    }
    let grad = |z: &mut [f64], f: &mut dyn FnMut(&[f64]) -> f64, result: &mut [f64]| {
        for i in 0..n {
            let a = z[i];
            let d = 1e-5 * (1. + a.abs());
            z[i] = a + d;
            let u = f(z);
            z[i] = a - d;
            let l = f(z);
            z[i] = a;
            result[i] = (u - l) / (2. * d);
        }
    };
    let mut g = vec![0.; n];
    let mut ng = g.clone();
    let mut d = g.clone();
    let mut z = g.clone();
    let mut y = g.clone();
    let mut hy = g.clone();
    grad(&mut x, &mut f, &mut g);
    for _ in 0..iters {
        for (v, r) in d.iter_mut().zip(h.chunks_exact(n)) {
            *v = -dot(r, &g)
        }
        let slope = dot(&g, &d);
        if !slope.is_finite() || slope >= -1e-14 {
            break;
        }
        let mut step = 1.;

        let nv = loop {
            for i in 0..n {
                z[i] = x[i] + step * d[i]
            }
            let a = f(&z);
            if a.is_finite() && a <= v + 1e-4 * step * slope {
                break a;
            }
            step *= 0.5;
            if step < 1e-12 {
                return (x, v);
            }
        };
        grad(&mut z, &mut f, &mut ng);
        for i in 0..n {
            y[i] = ng[i] - g[i]
        }
        for a in &mut d {
            *a *= step
        }
        let sy = dot(&d, &y);
        if sy > 1e-14 {
            for (v, r) in hy.iter_mut().zip(h.chunks_exact(n)) {
                *v = dot(r, &y)
            }
            let c = (sy + dot(&y, &hy)) / (sy * sy);
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] += c * d[i] * d[j] - (hy[i] * d[j] + d[i] * hy[j]) / sy
                }
            }
        }
        std::mem::swap(&mut x, &mut z);
        std::mem::swap(&mut g, &mut ng);
        let delta = v - nv;
        v = nv;
        if delta < 1e-11 * (1. + v.abs()) {
            break;
        }
    }
    (x, v)
}
