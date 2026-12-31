//! Pure structural change in all regression coefficients.
use crate::{
    math::{dot, ols, Qr},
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

    if !valid(y) || min == 0 || max >= n / min {
        return Err("invalid response or trim");
    }
    let basis = crate::regression::Basis::new(x, n)?;
    let p = basis.u.ncols();
    if min <= p {
        return Err("segment length must exceed design rank");
    }
    let original = x;
    let width = x.len() / n;
    let mean_only = width == 1 && x.iter().all(|v| *v == x[0]);
    let design = basis.u.transpose();
    let x = design.as_slice();
    // Topological order by segment start. At i all costs ending at i
    // are final, so we can discard each segment cost after all relaxations.
    let levels = max + 1;
    let size = (n + 1)
        .checked_mul(levels)
        .filter(|&v| v <= 32_000_000)
        .ok_or("partition workspace too large")?;
    let mut costs = vec![f64::INFINITY; size];
    let mut back = vec![0; size];
    let mut qr = Qr::new(p);
    for i in 0..=n - min {
        if i > 0 && (i < min || max == 0) {
            continue;
        }
        qr.reset();
        let mut mean = 0.;
        let mut m2 = 0.;
        for j in i..n {
            if mean_only {
                // Center first to retain small shifts at large levels.
                let v = y[j] - y[i];
                let delta = v - mean;
                mean += delta / (j + 1 - i) as f64;
                m2 += delta * (v - mean);
            } else {
                qr.add(&x[j * p..][..p], y[j], 1.);
            }
            if j + 1 < i + min {
                continue;
            }
            let rss = if mean_only { m2 } else { qr.cost() };
            let dest = (j + 1) * levels;
            if i == 0 {
                costs[dest] = rss;
                continue;
            }
            for l in 1..=max.min(i / min) {
                let value = costs[i * levels + l - 1] + rss;
                if value < costs[dest + l] {
                    costs[dest + l] = value;
                    back[dest + l] = i;
                }
            }
        }
    }
    let mut prefix = vec![0.; n + 1];
    let mut out = Vec::new();
    for l in 0..=max {
        if !costs[n * levels + l].is_finite() {
            return Err("no full rank partition");
        }
        let mut dates = Vec::new();
        let mut end = n;
        for a in (1..=l).rev() {
            end = back[end * levels + a];
            dates.push(end)
        }
        dates.reverse();
        let mut coefficients = vec![];
        let mut start = 0;
        let mut best = None;
        let mut gain = 0.;
        let mut rss = 0.;
        let mut correction = 0.;
        for end in dates.iter().copied().chain([n]) {
            let (b, unsplit) = ols(&x[start * p..end * p], &y[start..end])?;
            let expanded = basis.expand(&b);
            // Report compensated RSS reconstructed from returned coefficients.
            for (row, v) in original[start * width..end * width]
                .chunks_exact(width)
                .zip(&y[start..end])
            {
                let term = (v - dot(row, &expanded)).powi(2) - correction;
                let sum = rss + term;
                correction = (sum - rss) - term;
                rss = sum;
            }
            coefficients.push(expanded);
            // Rebuild only the prefixes and suffixes inside selected segments.
            qr.reset();
            for j in start..end - min {
                qr.add(&x[j * p..][..p], y[j], 1.);
                prefix[j + 1] = qr.cost();
            }
            qr.reset();
            for j in (start + min..end).rev() {
                qr.add(&x[j * p..][..p], y[j], 1.);
                if j > end - min {
                    continue;
                }
                let diff = unsplit - prefix[j] - qr.cost();
                if diff.is_finite() && (best.is_none() || diff > gain) {
                    best = Some(j);
                    gain = diff.max(0.);
                }
            }
            start = end;
        }
        if !rss.is_finite() {
            return Err("nonfinite segment residuals");
        }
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
    }
    Ok(out)
}
