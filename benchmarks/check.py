"""Compare every grid result bit for bit, plus independent regression checks."""
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import linalg, stats

here = Path(__file__).resolve().parent
data = here / "gdp.txt"
growth = np.loadtxt(data)
binary = here.parent / "target" / "release"


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def rss(x, y):
    residual = y - x @ linalg.lstsq(x, y)[0]
    return residual @ residual


def regressions():
    y = growth[1:]
    x = np.column_stack([np.ones_like(y), growth[:-1]])
    out = command(binary / "regimesw", "tar", data, "1", "1", "30", "0")
    got = dict(line.split(" ", 1) for line in out.splitlines())
    aux = np.column_stack([x, *(x[:, 1]**i for i in [2, 3, 4])])
    full = rss(aux, y)
    f = (rss(x, y)-full)*(len(y)-5)/(3*full)
    test = command(binary / "regimesw", "test", data)
    got_p = float(test.split("p_value: ")[1].split(",")[0])
    np.testing.assert_allclose(got_p, stats.f.sf(f, 3, len(y)-5), atol=1e-10, rtol=0)
    grid = []
    for cut in np.unique(x[:, 1]):
        left = x[:, 1] <= cut
        if 30 <= left.sum() <= len(y)-30:
            grid.append((rss(x[left], y[left])+rss(x[~left], y[~left]), cut))
    value, cut = min(grid)
    assert cut == float(got["cut"])
    np.testing.assert_allclose([float(got["rss"]), float(got["sup_lm"])],
                               [value, len(y)*(1-value/rss(x, y))], rtol=1e-11)
    out = command(binary / "regimesw", "breaks", data, "1", "1", "30", "2")
    costs = {(i, j): rss(x[i:j], y[i:j]) for i in range(len(y)-29)
             for j in range(i+30, len(y)+1)}
    best = min((costs[0, i]+costs[i, j]+costs[j, len(y)], [i, j])
               for i in range(30, len(y)-59) for j in range(i+30, len(y)-29))
    result = out.splitlines()[2]
    assert str(best[1]) in result
    np.testing.assert_allclose(float(result.split()[0]), best[0], rtol=1e-12)


def numpy_filter():
    if not np.all((a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)):
        raise ValueError("invalid grid")
    if not np.all((e >= np.finfo(float).tiny) & (e <= np.finfo(float).max/2)):
        raise ValueError("invalid emissions")
    p = np.full_like(a, e[0, 0]/(e[0, 0]+e[0, 1]))
    w = p.copy()
    for l, r in e[1:]:
        q = p*a+(1-p)*(1-b)
        z = q*l
        p = z/(z+(1-q)*r)
        w += p
    return p, w


def likelihoods():
    """Rebuild conditional densities in SciPy and smooth in probability space."""
    for name in ["msar", "hamilton", "garch"]:
        lines = command(binary / "regimesw", name, data).splitlines()
        got = dict(line.split(" ", 1) for line in lines)
        z = np.array(json.loads(got["parameters"]))
        p = scipy.special.expit(json.loads(got["transition"]))
        trans = np.column_stack([p, 1-p])
        if name == "msar":
            c, phi, log_scale = z.reshape(2, 3).T
            density = stats.norm.pdf(growth[1:, None], c+growth[:-1, None]*phi,
                                     np.exp(log_scale)+np.sqrt(1e-7))
        elif name == "hamilton":
            prev, cur = np.repeat([0, 1], 2), np.tile([0, 1], 2)
            loc = z[cur]+z[2]*(growth[:-1, None]-z[prev])
            density = stats.norm.pdf(growth[1:, None], loc, np.sqrt(1e-7+np.exp(z[3+cur])))
            trans = (cur[:, None] == prev)*trans[cur[:, None], cur]
        else:
            omega, a, b = np.exp(z[1:].reshape(2, 3)).T
            omega += 1e-7
            a, b = .999999*a/(1+a+b), .999999*b/(1+a+b)
            h = omega/(1-a-b)
            path = []
            for residual in growth-z[0]:
                path.append(h)
                h = omega+a*residual**2+b*h
            density = stats.norm.pdf(growth[:, None], z[0], np.sqrt(path))
        prior = np.full(density.shape[1], 1/density.shape[1])
        ll, filtered = 0., []
        for row in density:
            joint = prior*row
            ll += np.log(joint.sum())
            filtered.append(joint/joint.sum())
            prior = filtered[-1] @ trans
        smoothed = np.array(filtered)
        for t in reversed(range(len(filtered)-1)):
            smoothed[t] *= trans @ (smoothed[t+1]/(filtered[t] @ trans))
        np.testing.assert_allclose(ll, float(got["log_likelihood"]), atol=1e-9, rtol=0)
        np.testing.assert_allclose(smoothed.reshape(len(filtered), -1, 2).sum(axis=1).ravel(),
                                   json.loads(got["smoothed"]), atol=1e-9, rtol=0)


likelihoods()
regressions()
a, b = [v.ravel() for v in np.meshgrid(*[np.linspace(.5, .995, 64)]*2)]
e = stats.norm.pdf(growth[:, None], [-.4, 1.1], [1.2, .7])
payload = f"{len(a)} {len(e)}\n" + " ".join(map(str, np.r_[a, b, e.ravel()].tolist()))
runs, output = {}, {}
for name, path in [("rust", binary / "kernel"), ("clang", binary / "reference")]:
    rows = subprocess.check_output([path], input=payload, text=True).splitlines()
    runs[name] = list(map(int, rows[:9]))
    output[name] = np.array(list(map(float, rows[9:])))
runs["numpy"] = []
for i in range(11):
    start = time.perf_counter_ns()
    for _ in range(64):
        p, w = numpy_filter()
    elapsed = time.perf_counter_ns()-start
    if i >= 2:
        runs["numpy"].append(elapsed)
output["numpy"] = np.r_[p, w]
checks = {}
for name, v in output.items():
    np.testing.assert_array_equal(v.view("u8"), output["numpy"].view("u8"))
    checks[name] = dict(sum=float(sum(v.tolist())),
                        sha256=hashlib.sha256(v.astype("<f8").tobytes()).hexdigest())
med = {k: statistics.median(v)/1e6 for k, v in runs.items()}
report = dict(host=platform.platform(), cpu=platform.processor(),
              rust=command("rustc", "-V"), clang=command("clang", "--version").splitlines()[0],
              python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
              workload="64 passes, 4096 transition pairs, 202 quarterly observations",
              warmups=2, runs_ns=runs, median_ms=med, checksums=checks,
              speedup_vs={k: v/med["rust"] for k, v in med.items() if k != "rust"})
if platform.system() == "Darwin":
    report["cpu"] = command("sysctl", "-n", "machdep.cpu.brand_string")
(here / "results.json").write_text(json.dumps(report, indent=2)+"\n")
print(med, report["speedup_vs"], checks["rust"])
