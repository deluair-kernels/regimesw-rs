//! In-process timers. Parsing, formatting and allocations are outside each sample.
use regimesw_core::markov::{filter_grid, variance_grid};
use std::{hint::black_box, io::Read, time::Instant};
fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let t: usize = it.next().unwrap().parse().unwrap();
    let target: f64 = it.next().unwrap().parse().unwrap();
    let mut vals = it.map(|a| a.parse::<f64>().unwrap());
    let a: Vec<_> = vals.by_ref().take(n).collect();
    let b: Vec<_> = vals.by_ref().take(n).collect();
    let mut p = vec![0.; n];
    let mut w = p.clone();
    let mut e = Vec::new();
    let mut squares = Vec::new();
    if target == 0. {
        e.extend((0..t).map(|_| [vals.next().unwrap(), vals.next().unwrap()]));
    } else {
        squares.extend(vals.take(t));
    }
    for i in 0..11 {
        let start = Instant::now();
        if target == 0. {
            filter_grid(black_box(&e), &a, &b, &mut p, &mut w).unwrap();
        } else {
            variance_grid(black_box(&squares), target, &a, &b, &mut p, &mut w).unwrap();
        }
        black_box((&p, &w));
        let ns = start.elapsed().as_nanos();
        if i >= 2 {
            println!("{ns}")
        }
    }
    for v in p.iter().chain(&w) {
        println!("{v}")
    }
}
