//! In-process timer for the shared two-state filtering workload.
use regimesw_core::markov::filter_grid;
use std::{hint::black_box, io::Read, time::Instant};
fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let n: usize = it.next().unwrap().parse().unwrap();
    let t: usize = it.next().unwrap().parse().unwrap();
    let mut vals = it.map(|a| a.parse::<f64>().unwrap());
    let a: Vec<_> = vals.by_ref().take(n).collect();
    let b: Vec<_> = vals.by_ref().take(n).collect();
    let e: Vec<_> = (0..t)
        .map(|_| [vals.next().unwrap(), vals.next().unwrap()])
        .collect();
    let mut p = vec![0.; n];
    let mut w = p.clone();
    for i in 0..11 {
        let start = Instant::now();
        for _ in 0..64 {
            filter_grid(black_box(&e), &a, &b, &mut p, &mut w).unwrap();
            black_box((&p, &w));
        }
        let ns = start.elapsed().as_nanos();
        if i >= 2 {
            println!("{ns}")
        }
    }
    for v in p.iter().chain(&w) {
        println!("{v}")
    }
}
