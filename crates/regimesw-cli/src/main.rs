use regimesw_core::{
    breaks::bai_perron,
    lags,
    markov::{fit, Model, Options},
    threshold::*,
};
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(2)
    }
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage="usage: regimesw <tar|lstar|estar|test|breaks|msar|hamilton|garch> FILE [lags=1] [delay=1] [min=15%] [reps=499|max_breaks=3]";
    if matches!(args.first().map(String::as_str), Some("-h" | "--help")) {
        println!("{usage}");
        return Ok(());
    }
    if args.len() < 2 || args.len() > 6 {
        return Err(usage.into());
    }
    let raw = std::fs::read_to_string(&args[1])?;
    let data = raw
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<f64>, _>>()?;
    let arg = |i: usize, def: usize| args.get(i).map_or(Ok(def), |a| a.parse::<usize>());
    let p = arg(2, 1)?;
    let d = arg(3, 1)?;
    let cmd = args[0].as_str();
    if matches!(cmd, "msar" | "hamilton" | "garch") {
        let model = match cmd {
            "msar" => Model::Var { dim: 1, lags: p },
            "hamilton" => Model::Hamilton { lags: p },
            _ => Model::Garch,
        };
        let a = fit(&data, model, None, Options::default())?;
        println!(
            "log_likelihood {}\nparameters {:?}\ntransition {:?}\nsmoothed {:?}",
            a.inference.log_likelihood, a.parameters, a.transition, a.inference.smoothed
        );
        return Ok(());
    }
    let (y, x, q) = if cmd == "breaks" && p == 0 {
        let x = vec![1.; data.len()];
        (data, x, Vec::new())
    } else {
        lags(&data, p, if cmd == "breaks" { p } else { d })?
    };
    let min = arg(4, (y.len() * 15).div_ceil(100))?;
    match cmd {
        "tar" => {
            let a = tar(&y, &x, &q, min, arg(5, 499)?, 42)?;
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
        "lstar" | "estar" => println!(
            "{:?}",
            star(
                &y,
                &x,
                &q,
                if cmd == "lstar" {
                    Transition::Logistic
                } else {
                    Transition::Exponential
                }
            )?
        ),
        _ => return Err(usage.into()),
    }
    Ok(())
}
