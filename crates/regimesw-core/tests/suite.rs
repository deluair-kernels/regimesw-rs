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

#[test]
fn rank_reduction_preserves_splits_and_predictions() {
    use regimesw_core::regression::{self, Covariance::*};
    let (y, x, q) = lags(&gdp(), 1, 1).unwrap();
    let alias: Vec<_> = q.iter().flat_map(|&v| [1., v, v]).collect();
    let a = regression::fit(&y, &alias, Hc3).unwrap();
    let b = regression::fit(&y, &x, Hc3).unwrap();
    assert_eq!(a.rank, 2);
    close(a.leverage.iter().sum(), 2.);
    close(a.rss, b.rss);
    close(a.coefficients[1] * 2., b.coefficients[1]);
    close(a.standard_errors[2] * 2., b.standard_errors[1]);
    let t = tar(&y, &alias, &q, 30, 0, 0).unwrap();
    let t0 = tar(&y, &x, &q, 30, 0, 0).unwrap();
    close(t.cut, t0.cut);
    close(t.low[2] * 2., t0.low[1]);
    let inference = t.conditional_fit(&y, &alias, &q, Hac(3)).unwrap();
    assert_eq!(inference.rank, 4);
    close(inference.rss, t.rss);
    let split = bai_perron(&y, &alias, 30, 2).unwrap();
    assert_eq!(split[2].dates, bai_perron(&y, &x, 30, 2).unwrap()[2].dates);
    assert!(regression::fit(&y, &x, Hac(y.len())).is_err());
}

#[test]
fn covariance_limits_and_guards() {
    use regimesw_core::regression::{fit, Covariance::*};
    let (y, x, _) = lags(&gdp(), 1, 1).unwrap();
    let ids: Vec<_> = (0..y.len() as u64).collect();
    for (a, b, scale) in [
        (Hc0, Hac(0), 1.),
        (Hc1, Crv1(&ids), 1.),
        (Hc2, Crv2(&ids), 1.),
        (Hc3, Crv3(&ids), 1. - 1. / y.len() as f64),
    ] {
        let lhs = fit(&y, &x, a).unwrap();
        let rhs = fit(&y, &x, b).unwrap();
        for (a, b) in lhs.covariance.iter().zip(rhs.covariance) {
            close(a * scale, b)
        }
    }
    let wild = || {
        fit(
            &y,
            &x,
            Wild {
                draws: 4000,
                seed: 42,
            },
        )
        .unwrap()
        .standard_errors
    };
    let a = wild();
    assert_eq!(a, wild());
    for (s, t) in a.iter().zip(fit(&y, &x, Hc0).unwrap().standard_errors) {
        assert!((s / t - 1.).abs() < 0.06)
    }
    assert!(fit(&y, &x, Crv1(&vec![1; y.len()])).is_err());
    let x = [1., 0., 1., 0., 1., 1., 1., 1.];
    assert!(fit(&y[..4], &x, Crv2(&[0, 0, 1, 1])).is_err());
    assert!(fit(&y[..3], &x[..6], Hc3).is_err());
}

#[test]
fn variance_grid_tail_and_persistence() {
    let y = gdp();
    let squares: Vec<_> = y.iter().map(|v| v * v).collect();
    let a: Vec<_> = (0..33).map(|v| v as f64 / 400.).collect();
    let mut h = [0.; 33];
    let mut w = h;
    variance_grid(&squares, 1., &a, &[0.9; 33], &mut h, &mut w).unwrap();
    for i in 0..33 {
        let (mut v, mut mass) = (1., 0.);
        for &s in &squares {
            mass += v;
            v = (1. - a[i] - 0.9) + a[i] * s + 0.9 * v
        }
        close(v, h[i]);
        close(mass, w[i])
    }
    assert!(variance_grid(&squares, 1., &[0.1], &[0.9], &mut h[..1], &mut w[..1]).is_err());
}

#[test]
fn predictive_mixture_and_scores() {
    let y = gdp();
    for model in [
        Model::Garch,
        Model::Hamilton { lags: 2 },
        Model::Var { dim: 1, lags: 1 },
    ] {
        let a = fit(&y, model, None, options()).unwrap();
        let fc = a.forecast(&y, &[], &[]).unwrap();
        let m = a.transition_matrix(&[]).unwrap();
        let last = a.inference.filtered.last().unwrap();
        close(fc.probabilities[1], (1. - last) * m[1] + last * m[3]);
        close(fc.probabilities.iter().sum(), 1.);
        assert!(fc.covariance[0] > 0.);
        let d = a.diagnostics();
        close(d.occupancy.iter().sum(), d.n as f64);
        let se = a.opg_se(&y, &[]).unwrap();
        assert_eq!(se.len(), d.parameters);
        assert!(se.iter().all(|s| *s > 0.));
    }
}

#[test]
fn input_missing_and_alignment() {
    use regimesw_core::input::{read, Missing::*};
    let base = std::env::temp_dir().join(format!("regimesw-test-{}", std::process::id()));
    for (ext, body) in [
        ("csv", "a,b\n0,1\nNaN,3\n2,4\n3,5\n4,\n"),
        (
            "json",
            r#"[{"a":0,"b":1},{"b":3},{"a":2,"b":"4"},{"a":3,"b":5},{"a":4,"b":null}]"#,
        ),
    ] {
        let path = base.with_extension(ext);
        std::fs::write(&path, body).unwrap();
        assert!(read(&path, &["a", "b"], Reject).is_err());
        let s = read(&path, &["b", "a"], Longest).unwrap();
        assert_eq!((s.records, s.start, s.columns), (5, 2, 2));
        assert_eq!(s.values, [4., 2., 5., 3.]);
        assert!(read(&path, &["unknown"], Longest).is_err());
        std::fs::remove_file(path).unwrap();
    }
    let market = read(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/ff_mktrf_daily_1926_2026.csv"
        ),
        &["mkt_rf_dec", "loss_dec"],
        Reject,
    )
    .unwrap();
    assert_eq!(market.records, 26360);
    assert!(market
        .values
        .as_chunks::<2>()
        .0
        .iter()
        .all(|r| r[0] == -r[1]));
}

#[test]
fn cached_bootstrap_matches_serial_refits() {
    // Serial two-pass QR, seed 42, has 457 exceedances on this fixture.
    let a = setar(&gdp(), 2, 1, 30, 499, 42).unwrap();
    assert_eq!(a.bootstrap_p, Some(458. / 500.));
    let (_, x, q) = lags(&gdp(), 1, 1).unwrap();
    assert!(tar(&vec![1.; q.len()], &x, &q, 30, 0, 0).is_err());
}

#[test]
fn tvtp_forecast_uses_future_scenario() {
    let c = series(include_str!("../../../benchmarks/consumption.txt"));
    let g = gdp();
    let design: Vec<_> = g[2..].iter().flat_map(|&v| [1., v]).collect();
    let y: Vec<_> = g.iter().zip(c).flat_map(|(&a, b)| [a, b]).collect();
    let fitted = fit(
        &y,
        Model::Var { dim: 2, lags: 1 },
        Some(Tvtp {
            x: &design,
            link: Link::Logit,
        }),
        options(),
    )
    .unwrap();
    assert!(fitted.forecast(&y, &design, &[]).is_err());
    let last = fitted.inference.filtered.last().unwrap();
    for next in [[1., -1.], [1., 1.]] {
        let fc = fitted.forecast(&y, &design, &next).unwrap();
        let tr = fitted.transition_matrix(&next).unwrap();
        close(fc.probabilities[1], (1. - last) * tr[1] + last * tr[3]);
        close(fc.covariance[1], fc.covariance[2]);
        assert!(fc.covariance[0] * fc.covariance[3] > fc.covariance[1].powi(2));
        for d in 0..2 {
            let mut expected = 0.;
            for j in 0..2 {
                let b = &fitted.parameters[j * 9 + d * 3..];
                expected +=
                    fc.probabilities[j] * (b[0] + b[1] * y[y.len() - 2] + b[2] * y[y.len() - 1]);
            }
            close(fc.mean[d], expected);
        }
    }
}
