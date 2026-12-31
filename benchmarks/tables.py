"""Render README tables from the archived measurement, or check for drift."""
import json
from pathlib import Path
import sys


def render(report):
    emp = report["empirical"]
    g = emp["gdp"]
    rows = [
        "| GDP growth model | Estimate | Diagnostic |",
        "|---|---|---|",
        f'| AR(2) | Lag 1 slope {g["ar"][1]:.5f}, HAC(4) SE {g["ar_se"][1]:.5f} | RSS {g["ar_rss"]:.4f} |',
        f'| SETAR(2), delay 1 | Cut {g["tar_cut"]:.5f}%, RSS {g["tar_rss"]:.4f} | Sup-LM {g["sup_lm"]:.4f}, bootstrap p = {g["bootstrap_p"]:.3f} |',
        f'| Hamilton AR(2) | Next-quarter mean {g["forecast"][0]:.5f}%, SD {g["forecast"][1]**.5:.5f} pp | Log likelihood {g["ham_ll"]:.4f} |',
        "",
        "| Rate breaks | Globally optimal first months | RSS | Additional month with old dates fixed | Sequential F |",
        "|---:|---|---:|---|---:|",
    ]
    for i, row in enumerate(emp["fedfunds"]):
        months = ", ".join(v[:7] for v in row["dates"]) or "None"
        rows.append(f'| {i} | {months} | {row["rss"]:.4f} | {row["additional"][:7]} | {row["f"]:.4f} |')
    rows += [
        "",
        "### Same-host kernel timings",
        "",
        f'{report["cpu"]}, {report["cores"]} cores, one thread per timed kernel. Each median uses nine runs after two warmups.',
        "",
        "| Kernel | Engine | Median ms | Engine time / Rust time | Output sum | Max absolute error vs Rust |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, kernel in report["kernels"].items():
        for name, ms in kernel["median_ms"].items():
            label = {"rust": "Rust", "clang": "Clang", "numpy": "Python / NumPy", "R": "R"}[name]
            result = kernel["checksums"][name]
            speed = kernel["speedup_vs"].get(name, 1.)
            rows.append(f'| {key.capitalize()} | {label} | {ms:.6f} | {speed:.3f}× | {result["sum"]} | {result["max_abs_vs_rust"]:g} |')
    return "\n".join(rows)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    readme = here.parent/"README.md"
    block = render(json.loads((here/"results.json").read_text()))
    text = readme.read_text()
    before, after = text.split("<!-- results -->\n")
    _, tail = after.split("\n<!-- end results -->")
    updated = before+"<!-- results -->\n"+block+"\n<!-- end results -->"+tail
    if "--record" in sys.argv:
        readme.write_text(updated)
    elif text != updated:
        sys.exit("README tables differ from benchmarks/results.json")
