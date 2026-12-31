use regimesw_core::{breaks::*, girf, lags, markov::*, threshold::*};
fn series(s: &str) -> Vec<f64> {
    s.split_whitespace().map(|a| a.parse().unwrap()).collect()
}
fn gdp() -> Vec<f64> {
    series(include_str!("../../../benchmarks/gdp.txt"))
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8 * (1. + b.abs()), "{a} != {b}")
}
fn check(f: &Inference, k: usize) {
    assert!(f.log_likelihood.is_finite());
    for v in [&f.filtered, &f.smoothed] {
        for row in v.chunks_exact(k) {
            close(row.iter().sum(), 1.);
            assert!(row.iter().all(|x| *x >= 0.))
        }
    }
    for (t, m) in f.pairs.chunks_exact(k * k).enumerate() {
        for i in 0..k {
            close(m[i * k..][..k].iter().sum(), f.smoothed[t * k + i]);
            close(m[i..].iter().step_by(k).sum(), f.smoothed[(t + 1) * k + i])
        }
    }
}
#[test]
fn exhaustive_paths() {
    let y = gdp();
    let n = 8;
    let e: Vec<_> = y[..n]
        .iter()
        .flat_map(|a| [-a * a, -(a - 1.).powi(2)])
        .collect();
    let tr: Vec<_> = y[..n - 1]
        .iter()
        .flat_map(|a| {
            let p = 1. / (1. + a.exp());
            [p, 1. - p, 0.3, 0.7]
        })
        .collect();
    let f = infer(2, &e, &tr).unwrap();
    check(&f, 2);
    let mut total = 0.;
    let mut sm = vec![0.; 2 * n];
    for path in 0..1usize << n {
        let state = |t: usize| (path >> t) & 1;
        let mut prob = 0.5;
        for t in 0..n {
            prob *= e[2 * t + state(t)].exp();
            if t > 0 {
                prob *= tr[(t - 1) * 4 + 2 * state(t - 1) + state(t)]
            }
        }
        total += prob;
        for t in 0..n {
            sm[t * 2 + state(t)] += prob
        }
    }
    close(total.ln(), f.log_likelihood);
    for (i, v) in sm.iter().enumerate() {
        close(*v / total, f.smoothed[i])
    }
}
#[test]
fn zero_and_tiny_probabilities() {
    let f = infer(2, &[-1001., -1002., -1003., -1000.], &[1., 0., 0., 1.]).unwrap();
    check(&f, 2);
    close(f.pairs[1], 0.);
    assert!(infer(2, &[f64::NEG_INFINITY; 2], &[]).is_err());
    assert!(infer(2, &[0.; 4], &[1.; 4]).is_err())
}
#[test]
fn grid_matches_log_filter() {
    let y = gdp();
    let e: Vec<_> = y
        .iter()
        .map(|a| [(-a * a).exp(), (-(a - 1.).powi(2)).exp()])
        .collect();
    let n = 1031;
    let mut post = vec![0.; n];
    let mut mass = post.clone();
    let a: Vec<_> = (0..n).map(|i| i as f64 / n as f64).collect();
    filter_grid(&e, &a, &vec![0.8; n], &mut post, &mut mass).unwrap();
    for i in [0, 513, 1024, 1030] {
        let f = infer(
            2,
            &e.iter().flatten().map(|a| a.ln()).collect::<Vec<_>>(),
            &[a[i], 1. - a[i], 0.2, 0.8],
        )
        .unwrap();
        close(post[i], f.filtered[2 * y.len() - 2]);
        close(mass[i], f.filtered.iter().step_by(2).sum())
    }
}
fn options() -> Options {
    Options {
        starts: 2,
        em: 4,
        polish: 3,
        ..Default::default()
    }
}
#[test]
fn multivariate_and_three_states() {
    let c = series(include_str!("../../../benchmarks/consumption.txt"));
    let y: Vec<_> = gdp().iter().zip(c).flat_map(|(&a, b)| [a, b]).collect();
    let m = Model::Var { dim: 2, lags: 2 };
    let o = Options {
        regimes: 3,
        ..options()
    };
    let f = fit(&y, m, None, o).unwrap();
    check(&f.inference, 3);
    assert_eq!(f.parameters.len(), 39);
    let init = fit(
        &y,
        m,
        None,
        Options {
            em: 0,
            polish: 0,
            ..o
        },
    )
    .unwrap();
    assert!(f.inference.log_likelihood > init.inference.log_likelihood);
}
#[test]
fn expanded_hamilton_and_garch() {
    let y = gdp();
    for model in [Model::Hamilton { lags: 2 }, Model::Garch] {
        let f = fit(&y[..70], model, None, options()).unwrap();
        check(&f.inference, 2);
        if matches!(model, Model::Garch) {
            for &a in f.parameters[1..].as_chunks::<3>().0 {
                let (w, alpha, beta) = garch_coefficients(a, f.variance_floor);
                assert!(w > 0. && alpha + beta < 1.)
            }
        }
    }
}
#[test]
fn binary_links_reproducible() {
    let y = gdp();
    let x: Vec<_> = y[1..79].iter().flat_map(|&a| [1., a]).collect();
    for link in [Link::Logit, Link::Probit] {
        let run = || {
            fit(
                &y[..80],
                Model::Var { dim: 1, lags: 1 },
                Some(Tvtp { x: &x, link }),
                options(),
            )
            .unwrap()
        };
        let a = run();
        for row in a.transition_matrix(&[1., 0.3]).unwrap().as_chunks::<2>().0 {
            close(row[0] + row[1], 1.);
        }
        check(&a.inference, 2);
        assert_eq!(a.parameters, run().parameters);
        assert_eq!(a.transition.len(), 4)
    }
}
#[test]
fn threshold_inversion_bootstrap_and_prediction() {
    let data = gdp();
    let (y, x, q) = lags(&data, 2, 1).unwrap();
    let a = setar(&data, 2, 1, 30, 49, 23).unwrap();
    let b = tar(&y, &x, &q, 30, 49, 23).unwrap();
    assert_eq!(a.bootstrap_p, b.bootstrap_p);
    assert!(a.bootstrap_p.unwrap() >= 0.02);
    assert!(a.confidence_set(0.95).unwrap().contains(&a.cut));
    assert!(a.confidence_set(1.).is_err());
    close(
        a.rss,
        y.iter()
            .enumerate()
            .map(|(i, v)| (v - a.predict(&x[i * 3..][..3], q[i]).unwrap()).powi(2))
            .sum(),
    );
    assert!(tar(&y, &x, &vec![2.; y.len()], 30, 0, 0).is_err())
}
#[test]
fn smooth_fits_and_auxiliary_test() {
    let (y, x, q) = lags(&gdp(), 1, 1).unwrap();
    let test = terasvirta(&y, &x, &q).unwrap();
    close(test.f, 0.8388175503094238);
    close(test.p_value, 0.47406459031553405);
    for kind in [Transition::Logistic, Transition::Exponential] {
        let a = star(&y, &x, &q, kind).unwrap();
        assert!(a.gamma > 0.);
        close(
            a.rss,
            y.iter()
                .enumerate()
                .map(|(i, v)| (v - a.predict(&x[i * 2..][..2], q[i]).unwrap()).powi(2))
                .sum(),
        )
    }
}
#[test]
fn pooled_sequential_and_trim() {
    let (y, x, _) = lags(&gdp(), 1, 1).unwrap();
    let a = bai_perron(&y, &x, 30, 4).unwrap();
    let s = a[0].additional.as_ref().unwrap();
    assert_eq!(s.date, a[1].dates[0]);
    close(
        s.f,
        (a[0].rss - a[1].rss) / 2. * (y.len() - 4) as f64 / a[1].rss,
    );
    for (i, m) in a.iter().enumerate() {
        assert_eq!(m.dates.len(), i);
        assert!(m.dates.windows(2).all(|w| w[1] - w[0] >= 30))
    }
    assert!(bai_perron(&y, &x, 80, 2).is_err());
}
#[test]
fn paired_girf_linear_limit() {
    let y = gdp();
    let f = girf::simulate(&[&y[..1]], 8, 12000, 1, (0, 1.), 45, |x, e, _, out| {
        x[0] = 0.7 * x[0] + e[0];
        out[0] = x[0]
    })
    .unwrap();
    assert!((f.mean[0] - 1.).abs() < 4. * f.standard_error[0]);
    for i in 1..8 {
        close(f.mean[i], 0.7 * f.mean[i - 1]);
        close(f.standard_error[i], 0.7 * f.standard_error[i - 1])
    }
}
#[test]
fn invalid_inputs() {
    assert!(fit(&gdp(), Model::Hamilton { lags: 80 }, None, options()).is_err());
    assert!(lags(&[f64::NAN], 1, 1).is_err());
    assert!(bai_perron(&[], &[], 0, 0).is_err());
    assert!(terasvirta(&[], &[], &[]).is_err());
    assert!(filter_grid(&[], &[], &[], &mut [], &mut []).is_err());
}
#[test]
fn reduced_form_girf_impact() {
    let c = series(include_str!("../../../benchmarks/consumption.txt"));
    let y: Vec<_> = gdp().iter().zip(c).flat_map(|(&a, b)| [a, b]).collect();
    let f = fit(&y, Model::Var { dim: 2, lags: 1 }, None, options()).unwrap();
    let response = |size| {
        girf::ms_var(
            &f,
            &y[..2],
            0,
            &[],
            (1, size),
            girf::Simulation {
                horizon: 6,
                draws: 2000,
                seed: 18,
            },
        )
        .unwrap()
    };
    let a = response(1.);
    let b = response(0.);
    let l = &f.parameters[6..];
    let sd = |x: f64| x.exp() + f.variance_floor.sqrt();
    let s = l[1].hypot(sd(l[2]));
    close(a.mean[1] - b.mean[1], s);
    close(a.mean[0] - b.mean[0], sd(l[0]) * l[1] / s);
}
