use regimesw_core::{
    breaks::bai_perron,
    input::{read, Missing},
    lags,
    markov::{fit, Link, Model, Options, Tvtp},
    regression::{self, Covariance},
    threshold::*,
};
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2)
    }
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = Vec::new();
    let mut flags = std::env::args().skip(1);
    let mut columns = String::new();
    let mut missing = Missing::Reject;
    let mut growth = false;
    let mut link = None;
    let mut se = None;
    while let Some(a) = flags.next() {
        match a.as_str() {
            "--columns" => columns = flags.next().ok_or("expected column list")?,
            "--longest" => missing = Missing::Longest,
            "--growth" => growth = true,
            "--se" => se = Some(flags.next().ok_or("expected covariance type")?),
            "--tvtp" => {
                link = Some(match flags.next().as_deref() {
                    Some("logit") => Link::Logit,
                    Some("probit") => Link::Probit,
                    _ => return Err("expected logit or probit".into()),
                })
            }
            _ => args.push(a),
        }
    }
    let usage="usage: regimesw <ols|ar|tar|lstar|estar|test|breaks|msar|msvar|hamilton|garch> FILE [lags=1] [delay=1] [min=15%] [reps=499|max_breaks=3] [--columns NAME,...] [--growth] [--longest] [--tvtp logit|probit] [--se classical|hc0|hc1|hc2|hc3|crv1|crv2|crv3|hac:N|wild:N|opg]";
    if matches!(args.first().map(String::as_str), Some("-h" | "--help")) {
        println!("{usage}");
        return Ok(());
    }
    if args.len() < 2 || args.len() > 6 {
        return Err(usage.into());
    }
    let names: Vec<_> = columns.split_terminator(',').collect();
    let sample = read(&args[1], &names, missing)?;
    let mut dim = sample.columns;
    let mut data = sample.values;
    if matches!(missing, Missing::Longest) {
        eprintln!(
            "records {}..{} of {}",
            sample.start,
            sample.start + data.len() / dim,
            sample.records
        )
    }
    if growth {
        if data.len() <= dim || data.iter().any(|v| *v <= 0.) {
            return Err("growth needs positive observations".into());
        }
        for i in 0..data.len() - dim {
            data[i] = 100. * (data[i + dim] / data[i]).ln()
        }
        data.truncate(data.len() - dim);
    }
    let arg = |i: usize, def: usize| args.get(i).map_or(Ok(def), |a| a.parse::<usize>());
    let p = arg(2, 1)?;
    let d = arg(3, 1)?;
    let cmd = args[0].as_str();
    let mut groups = Vec::new();
    if se.as_deref().is_some_and(|v| v.starts_with("crv")) {
        if dim < 2 {
            return Err("last column must be a numeric cluster id".into());
        }
        groups = data
            .chunks_exact(dim)
            .map(|row| {
                let v = row[dim - 1];
                if v == 0. {
                    0
                } else {
                    v.to_bits()
                }
            })
            .collect();
        data = data
            .chunks_exact(dim)
            .flat_map(|row| row[..dim - 1].iter().copied())
            .collect();
        dim -= 1;
        if growth {
            return Err("transform series before supplying cluster ids".into());
        }
    }
    let switching = matches!(cmd, "msar" | "msvar" | "hamilton" | "garch");
    if se.is_some()
        && !(matches!(cmd, "ar" | "ols" | "tar" | "lstar" | "estar")
            || switching && se.as_deref() == Some("opg"))
    {
        return Err("unsupported covariance for this command".into());
    }
    let covariance = |n: usize| -> Result<_, Box<dyn std::error::Error>> {
        let ids = &groups[groups.len().saturating_sub(n)..];
        Ok(match se.as_deref().unwrap_or("classical") {
            "classical" => Covariance::Classical,
            "hc0" => Covariance::Hc0,
            "hc1" => Covariance::Hc1,
            "hc2" => Covariance::Hc2,
            "hc3" => Covariance::Hc3,
            "crv1" => Covariance::Crv1(ids),
            "crv2" => Covariance::Crv2(ids),
            "crv3" => Covariance::Crv3(ids),
            s if s.starts_with("hac:") => Covariance::Hac(s[4..].parse()?),
            s if s.starts_with("wild:") => Covariance::Wild {
                draws: s[5..].parse()?,
                seed: 42,
            },
            _ => return Err("unknown covariance".into()),
        })
    };
    if switching {
        let mut design = Vec::new();
        if link.is_some() {
            let skip = if cmd == "garch" {
                1
            } else {
                p.saturating_add(1)
            };
            if dim < 2 || skip >= data.len() / dim {
                return Err("last column must be a TVTP predictor with sufficient history".into());
            }
            for row in data.chunks_exact(dim).skip(skip) {
                design.extend([1., row[dim - 1]])
            }
            data = data
                .chunks_exact(dim)
                .flat_map(|row| row[..dim - 1].iter().copied())
                .collect();
            dim -= 1;
        }
        if cmd != "msvar" && dim != 1 {
            return Err("expected one response".into());
        }

        let model = match cmd {
            "msar" | "msvar" => Model::Var { dim, lags: p },
            "hamilton" => Model::Hamilton { lags: p },
            _ => Model::Garch,
        };
        let a = fit(
            &data,
            model,
            link.map(|link| Tvtp { x: &design, link }),
            Options::default(),
        )?;
        if se.is_some() {
            println!("opg_se {:?}", a.opg_se(&data, &design)?)
        }
        if link.is_none() {
            println!("forecast {:?}", a.forecast(&data, &[], &[])?)
        }
        println!("diagnostics {:?}", a.diagnostics());
        println!(
            "log_likelihood {}\nparameters {:?}\ntransition {:?}\nsmoothed {:?}",
            a.inference.log_likelihood, a.parameters, a.transition, a.inference.smoothed
        );
        return Ok(());
    }
    if link.is_some() {
        return Err("TVTP requires a switching model".into());
    }
    if cmd != "ols" && dim != 1 {
        return Err("expected one series".into());
    }
    let (y, x, q) = if cmd == "ols" {
        let mut x = Vec::with_capacity(data.len());
        let mut y = Vec::new();
        for row in data.chunks_exact(dim) {
            y.push(row[0]);
            x.push(1.);
            x.extend_from_slice(&row[1..])
        }
        (y, x, Vec::new())
    } else if matches!(cmd, "breaks" | "ar") && p == 0 {
        let x = vec![1.; data.len()];
        (data, x, Vec::new())
    } else {
        lags(&data, p, if matches!(cmd, "breaks" | "ar") { p } else { d })?
    };
    let min = arg(4, (y.len() * 15).div_ceil(100))?;
    match cmd {
        "ols" | "ar" => {
            let a = regression::fit(&y, &x, covariance(y.len())?)?;
            println!(
                "rank {}\nrss {}\ncoefficients {:?}\nse {:?}\ncovariance {:?}\ndw {:?}",
                a.rank, a.rss, a.coefficients, a.standard_errors, a.covariance, a.durbin_watson
            )
        }
        "tar" => {
            let a = tar(&y, &x, &q, min, arg(5, 499)?, 42)?;
            if se.is_some() {
                println!(
                    "conditional_se {:?}",
                    a.conditional_fit(&y, &x, &q, covariance(y.len())?)?
                        .standard_errors
                )
            }
            println!(
                "cut {}\nrss {}\nsup_lm {}\np {:?}\nlow {:?}\nhigh {:?}\nci95 {:?}",
                a.cut,
                a.rss,
                a.sup_lm,
                a.bootstrap_p,
                a.low,
                a.high,
                a.confidence_set(0.95)?
            )
        }
        "breaks" => {
            for a in bai_perron(&y, &x, min, arg(5, 3)?)? {
                println!("{} {:?} {:?}", a.rss, a.dates, a.additional)
            }
        }
        "test" => println!("{:?}", terasvirta(&y, &x, &q)?),
        "lstar" | "estar" => {
            let a = star(
                &y,
                &x,
                &q,
                if cmd == "lstar" {
                    Transition::Logistic
                } else {
                    Transition::Exponential
                },
            )?;
            println!("{a:?}");
            if se.is_some() {
                println!(
                    "conditional_se {:?}",
                    a.conditional_fit(&y, &x, &q, covariance(y.len())?)?
                        .standard_errors
                )
            }
        }
        _ => return Err(usage.into()),
    }
    Ok(())
}
