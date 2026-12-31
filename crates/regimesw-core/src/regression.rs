//! Thin SVD regression. Covariances describe the minimum-norm projection
//! when coefficients are aliased. All returned matrices are row major.
use crate::{math::Rng, valid, Result};
use nalgebra::{DMatrix as Matrix, DVector as Vector};
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub enum Covariance<'a> {
    Classical,
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    /// Bartlett kernel, no degrees-of-freedom multiplier.
    Hac(usize),
    Crv1(&'a [u64]),
    Crv2(&'a [u64]),
    Crv3(&'a [u64]),
    /// Fixed design Rademacher wild bootstrap.
    Wild {
        draws: usize,
        seed: u64,
    },
}
#[derive(Debug)]
pub struct Regression {
    pub rank: usize,
    pub coefficients: Vec<f64>,
    pub residuals: Vec<f64>,
    pub leverage: Vec<f64>,
    pub covariance: Vec<f64>,
    pub standard_errors: Vec<f64>,
    pub rss: f64,
    pub durbin_watson: Option<f64>,
}
pub(crate) struct Basis {
    pub u: Matrix<f64>,
    pub map: Matrix<f64>,
}
impl Basis {
    pub fn new(x: &[f64], n: usize) -> Result<Self> {
        if n == 0 || !valid(x) || !x.len().is_multiple_of(n) || x.len() / n >= n {
            return Err("expected finite tall design");
        }
        let p = x.len() / n;
        let svd = Matrix::from_row_slice(n, p, x)
            .try_svd(true, true, f64::EPSILON * 5., 1000)
            .ok_or("SVD did not converge")?;
        let s = svd.singular_values;
        let rank = s
            .iter()
            .take_while(|&&a| a > s[0] * n as f64 * f64::EPSILON)
            .count();
        if rank == 0 {
            return Err("zero rank regression");
        }
        let u = svd.u.unwrap().columns(0, rank).into_owned();
        let mut map = svd.v_t.unwrap().rows(0, rank).transpose();
        for j in 0..rank {
            map.column_mut(j).unscale_mut(s[j])
        }
        Ok(Self { u, map })
    }
    pub fn expand(&self, b: &[f64]) -> Vec<f64> {
        (&self.map * Vector::from_column_slice(b))
            .as_slice()
            .to_vec()
    }
}
/// Work in orthonormal coordinates, then transform covariance back by V S^-1.
pub fn fit(y: &[f64], x: &[f64], method: Covariance<'_>) -> Result<Regression> {
    use Covariance::*;
    if !valid(y) {
        return Err("invalid response");
    }
    let n = y.len();
    let Basis { u, map } = Basis::new(x, n)?;
    let rank = u.ncols();
    let y = Vector::from_column_slice(y);
    let theta = u.tr_mul(&y);
    let beta = &map * &theta;
    let residual = y - &u * theta;
    let rss = residual.norm_squared();
    let leverage: Vec<_> = u.row_iter().map(|r| r.norm_squared()).collect();
    let mut meat = Matrix::zeros(rank, rank);
    match method {
        Classical => meat.fill_diagonal(rss / (n - rank) as f64),
        Crv1(ids) | Crv2(ids) | Crv3(ids) => {
            if ids.len() != n {
                return Err("one cluster per observation required");
            }
            let mut groups = BTreeMap::new();
            for (i, &id) in ids.iter().enumerate() {
                groups.entry(id).or_insert_with(Vec::new).push(i)
            }
            let g = groups.len() as f64;
            if g < 2. {
                return Err("need multiple clusters");
            }
            let mut r = Vector::zeros(rank);
            for rows in groups.values() {
                let mut score = Vector::zeros(rank);
                let mut gram = Matrix::zeros(rank, rank);
                for &i in rows {
                    u.row(i).transpose_to(&mut r);
                    score.axpy(residual[i], &r, 1.);
                    if !matches!(method, Crv1(_)) {
                        gram.ger(1., &r, &r, 1.)
                    }
                }
                if !matches!(method, Crv1(_)) {
                    // U_g' f(I-U_g U_g') = f(I-U_g' U_g) U_g'.
                    let eig = gram.symmetric_eigen();
                    let mut z = eig.eigenvectors.tr_mul(&score);
                    for (a, &lambda) in z.iter_mut().zip(eig.eigenvalues.iter()) {
                        let h = 1. - lambda;
                        if h <= 1e-12 {
                            return Err("singular cluster deletion");
                        }
                        *a /= if matches!(method, Crv2(_)) {
                            h.sqrt()
                        } else {
                            h
                        }
                    }
                    score = eig.eigenvectors * z;
                }
                meat.ger(1., &score, &score, 1.);
            }
            meat *= match method {
                Crv1(_) => g / (g - 1.) * (n - 1) as f64 / (n - rank) as f64,
                Crv3(_) => (g - 1.) / g,
                _ => 1.,
            };
        }
        Wild { draws, seed } => {
            if draws < 2 {
                return Err("need multiple bootstrap draws");
            }
            let mut rng = Rng(seed);
            let mut mean = Vector::zeros(rank);
            let mut v = residual.clone();
            let mut delta = mean.clone();
            for b in 1..=draws {
                for (a, r) in v.iter_mut().zip(residual.iter()) {
                    *a = if rng.uniform() < 0.5 { *r } else { -r }
                }
                delta.gemv_tr(1., &u, &v, 0.);
                delta -= &mean;
                mean.axpy(1. / b as f64, &delta, 1.);
                meat.ger((b - 1) as f64 / b as f64, &delta, &delta, 1.);
            }
            meat /= (draws - 1) as f64;
        }
        _ => {
            let mut scores = u;
            for (i, mut row) in scores.row_iter_mut().enumerate() {
                let h = 1. - leverage[i];
                if matches!(method, Hc2 | Hc3) && h <= 1e-12 {
                    return Err("unit leverage");
                }
                row *= residual[i]
                    / match method {
                        Hc2 => h.sqrt(),
                        Hc3 => h,
                        _ => 1.,
                    };
            }
            meat = scores.tr_mul(&scores);
            if matches!(method, Hc1) {
                meat *= n as f64 / (n - rank) as f64
            }
            if let Hac(b) = method {
                if b >= n {
                    return Err("invalid HAC bandwidth");
                }
                for lag in 1..=b {
                    let c = scores.rows(lag, n - lag).tr_mul(&scores.rows(0, n - lag));
                    meat += (c.transpose() + c) * (1. - lag as f64 / (b + 1) as f64);
                }
            }
        }
    }
    let cov = &map * meat * map.transpose();
    if !valid(beta.as_slice()) || !valid(cov.as_slice()) || !rss.is_finite() {
        return Err("nonfinite regression");
    }
    let durbin_watson = (rss > 0.).then(|| {
        residual
            .as_slice()
            .windows(2)
            .map(|r| (r[1] - r[0]).powi(2))
            .sum::<f64>()
            / rss
    });
    Ok(Regression {
        rank,
        coefficients: beta.as_slice().to_vec(),
        residuals: residual.as_slice().to_vec(),
        leverage,
        covariance: cov.transpose().as_slice().to_vec(),
        standard_errors: cov.diagonal().iter().map(|a| a.max(0.).sqrt()).collect(),
        rss,
        durbin_watson,
    })
}
