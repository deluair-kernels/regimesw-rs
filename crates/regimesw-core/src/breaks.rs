//! Pure structural change in all regression coefficients.
use crate::{
    math::{ols, Qr},
    valid, Result,
};
#[derive(Debug)]
pub struct Partition {
    pub dates: Vec<usize>,
    pub rss: f64,
    pub coefficients: Vec<Vec<f64>>,
    pub additional: Option<Split>,
}
#[derive(Debug)]
pub struct Split {
    pub date: usize,
    pub f: f64,
}
/// Return optimal partitions for 0..=max breaks. Dates index the first row after the break.
/// Each sequential test holds the old dates fixed and pools residual variance.
pub fn bai_perron(y: &[f64], x: &[f64], min: usize, max: usize) -> Result<Vec<Partition>> {
    let n = y.len();
    if !valid(y) || !valid(x) || !x.len().is_multiple_of(n) || min <= x.len() / n || max >= n / min
    {
        return Err("invalid design or infeasible segment lengths");
    }
    let p = x.len() / n;
    let w = n + 1;
    let mut cost = vec![f64::INFINITY; w.checked_mul(w).ok_or("series too long")?];
    let mut qr = Qr::new(p);
    for i in 0..=n - min {
        qr.reset();
        for j in i..n {
            qr.add(&x[j * p..][..p], y[j], 1.);
            if j + 1 >= i + min {
                cost[i * w + j + 1] = qr.cost()
            }
        }
    }
    let mut prev = vec![f64::INFINITY; w];
    prev[0] = 0.;
    let mut back = vec![0; (max + 1) * w];
    let mut out = Vec::new();
    for l in 0..=max {
        let mut next = vec![f64::INFINITY; w];
        for i in l * min..=n - min {
            if prev[i].is_finite() {
                for j in i + min..=n {
                    let v = prev[i] + cost[i * w + j];
                    if v < next[j] {
                        next[j] = v;
                        back[l * w + j] = i
                    }
                }
            }
        }
        if !next[n].is_finite() {
            return Err("no full rank partition");
        }
        let mut dates = vec![];
        let mut end = n;
        for a in (1..=l).rev() {
            end = back[a * w + end];
            dates.push(end)
        }
        dates.reverse();
        let mut coefficients = vec![];
        let mut start = 0;
        let mut best = None;
        let mut gain = 0.;
        for end in dates.iter().copied().chain([n]) {
            coefficients.push(ols(&x[start * p..end * p], &y[start..end])?.0);
            for j in start + min..=end - min {
                let diff = cost[start * w + end] - cost[start * w + j] - cost[j * w + end];
                if diff.is_finite() && (best.is_none() || diff > gain) {
                    best = Some(j);
                    gain = diff.max(0.)
                }
            }
            start = end
        }
        let rss = next[n];
        let additional = best.map(|date| Split {
            date,
            f: if gain == 0. {
                0.
            } else {
                gain * (n - (l + 2) * p) as f64 / (p as f64 * (rss - gain).max(0.))
            },
        });
        out.push(Partition {
            dates,
            rss,
            coefficients,
            additional,
        });
        prev = next;
    }
    Ok(out)
}
