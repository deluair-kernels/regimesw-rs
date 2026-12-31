"""Time full-history kernels and check model output against independent estimators."""
import os
import shutil
import sys
import tempfile
import hashlib
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

import statsmodels.api as sm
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
        np.testing.assert_allclose(ll, float(got["log_likelihood"]), atol=1e-10, rtol=0)
        np.testing.assert_allclose(smoothed.reshape(len(filtered), -1, 2).sum(axis=1).ravel(),
                                   json.loads(got["smoothed"]), atol=1e-10, rtol=0)



root = here.parent
datasets = root / "data"
exe = binary / "regimesw"
market = datasets / "ff_mktrf_daily_1926_2026.csv"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numpy_kernel(a, b, e, target):
    if target == 0:
        if not np.all((a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)):
            raise ValueError("grid")
        if not np.all((e >= np.finfo(float).tiny) & (e <= np.finfo(float).max/2)):
            raise ValueError("emissions")
        enter = 1-b
        p = np.full_like(a, e[0, 0]/(e[0, 0]+e[0, 1]))
        w = p.copy()
        for l, r in e[1:]:
            q = p*a+(1-p)*enter
            z = q*l
            p = z/(z+(1-q)*r)
            w += p
    else:
        assert np.isfinite(target) and target > 0
        assert np.all((a >= 0) & (b >= 0) & (a+b < 1))
        assert np.all(np.isfinite(e) & (e >= 0))
        omega = (1-a-b)*target
        p = np.full_like(a, target)
        w = np.zeros_like(p)
        for v in e:
            w += p
            p = omega+a*v+b*p
        assert np.isfinite(p).all() and np.isfinite(w).all()
    return np.concatenate((p, w))


def measure(a, b, e, target):
    values = np.r_[a, b, e.ravel()]
    payload = f"{len(a)} {len(e)} {target}\n" + " ".join(map(str, values.tolist()))
    raw = np.r_[len(a), len(e), target, values].astype("<f8").tobytes()
    runs, output = {}, {}
    with tempfile.NamedTemporaryFile() as f:
        f.write(raw)
        f.flush()
        engines = {"rust": [binary/"kernel"], "clang": [binary/"reference"]}
        if shutil.which("Rscript"):
            engines["R"] = ["Rscript", "--vanilla", here/"reference.R", f.name]
        for name, cmd in engines.items():
            rows = subprocess.check_output(cmd, input=payload if name != "R" else "",
                                           text=True).splitlines()
            runs[name] = list(map(int, rows[:9]))
            output[name] = np.array(list(map(float, rows[9:])))
    runs["numpy"] = []
    for i in range(11):
        start = time.perf_counter_ns()
        answer = numpy_kernel(a, b, e, target)
        elapsed = time.perf_counter_ns()-start
        if i >= 2:
            runs["numpy"].append(elapsed)
    output["numpy"] = answer
    checks = {}
    for name, v in output.items():
        assert len(v) == len(a)*2 and np.isfinite(v).all()
        err = float(np.max(np.abs(v-output["rust"])))
        assert err <= 1e-10, (name, err)
        checks[name] = dict(sum=float(sum(v.tolist())), max_abs_vs_rust=err,
                            sha256=hashlib.sha256(v.astype("<f8").tobytes()).hexdigest())
    med = {k: statistics.median(v)/1e6 for k, v in runs.items()}
    print(med, checks, flush=True)
    return dict(input_sha256=hashlib.sha256(raw).hexdigest(), observations=len(e),
                lanes=len(a), runs_ns=runs, median_ms=med, checksums=checks,
                speedup_vs={k: v/med["rust"] for k, v in med.items() if k != "rust"})


def benchmark():
    y = np.loadtxt(market, delimiter=",", skiprows=1, usecols=1)
    assert y.shape == (26360,)
    squares = (y-y.mean())**2
    # Two fixed daily risk scales in decimal units. Both densities stay normal.
    e = stats.norm.pdf(y[:, None], y.mean(), [.008, .025])
    def grid(a, b):
        return [v.ravel() for v in np.meshgrid(np.linspace(*a, 32), np.linspace(*b, 16))]
    return {
        "filter": measure(*grid((.85, .999), (.5, .99)), e, 0.),
        "variance": measure(*grid((.01, .095), (.7, .90)), squares, squares.mean())
    }


def fields(*args):
    return dict(row.split(" ", 1) for row in command(exe, *args).splitlines())


def covariances(y, x):
    ids = np.arange(len(y)) // 12
    model = sm.OLS(y, x).fit()
    refs = {"classical": model.cov_params(),
            "hac:4": sm.stats.sandwich_covariance.cov_hac(model, nlags=4, use_correction=False),
            "crv1": sm.stats.sandwich_covariance.cov_cluster(model, ids)}
    for j in range(4):
        refs[f"hc{j}"] = getattr(model, f"cov_HC{j}")
    # Check cluster corrections independently in observation space.
    pinv = np.linalg.pinv(x)
    groups = np.unique(ids)
    for name, exponent in [("crv2", -.5), ("crv3", -1.)]:
        meat = np.zeros((x.shape[1], x.shape[1]))
        for group in groups:
            r = ids == group
            w, v = np.linalg.eigh(np.eye(r.sum()) - x[r] @ pinv[:, r])
            z = pinv[:, r] @ ((v*w**exponent) @ (v.T @ model.resid[r]))
            meat += np.outer(z, z)
        refs[name] = meat if name == "crv2" else meat*(len(groups)-1)/len(groups)
    errors = {}
    with tempfile.TemporaryDirectory() as d:
        file = Path(d)/"quarterly.json"
        file.write_text(json.dumps([dict(y=v, a=a, b=b, g=int(g))
                                    for v, (_, a, b), g in zip(y, x, ids)]))
        for name, ref in refs.items():
            cols = "y,a,b,g" if name.startswith("crv") else "y,a,b"
            out = fields("ols", file, "--columns", cols, "--se", name)
            err = float(np.max(np.abs(json.loads(out["covariance"])-ref.ravel())))
            assert err <= 1e-10, (name, err)
            errors[name] = err
    return errors


def empirical():
    gdp = datasets/"GDPC1.csv"
    args = [gdp, "2", "1", "48", "--columns", "GDPC1", "--growth"]
    rate = datasets/"FEDFUNDS.csv"
    levels = np.loadtxt(gdp, delimiter=",", skiprows=1, usecols=1)
    z = 100*np.log(levels[1:]/levels[:-1])
    y = z[2:]
    x = np.column_stack([np.ones_like(y), z[1:-1], z[:-2]])
    errors = covariances(y, x)
    ar = fields("ar", *args, "--se", "hac:4")
    tar = fields("tar", *args, "999")
    base = rss(x, y)
    grid = []
    for c in np.unique(x[:, 1]):
        left = x[:, 1] <= c
        if 48 <= left.sum() <= len(y)-48:
            grid.append((rss(x[left], y[left])+rss(x[~left], y[~left]), c))
    best, cut = min(grid)
    np.testing.assert_allclose([float(ar["rss"]), float(tar["rss"]), float(tar["cut"]), float(tar["sup_lm"])],
                               [base, best, cut, len(y)*(1-best/base)], atol=1e-10, rtol=0)
    ham = fields("hamilton", gdp, "2", "--columns", "GDPC1", "--growth", "--se", "opg")
    # Independent order-two Hamilton forward recursion in probability space.
    params = np.array(json.loads(ham["parameters"]))
    stay0 = scipy.special.expit(json.loads(ham["transition"]))
    cur = np.arange(8) % 2
    last = np.arange(8)//2 % 2
    prev = np.arange(8)//4
    tr = np.column_stack([stay0, 1-stay0])
    matrix = (np.arange(8)[:, None] % 4 == np.arange(8)//2)*tr[cur[:, None], cur]
    prob = np.full(8, 1/8)
    var = 1e-7+np.exp(params[4+cur])
    ll = 0.
    for t in range(2, len(z)+1):
        mu = params[cur]+params[2]*(z[t-1]-params[last])+params[3]*(z[t-2]-params[prev])
        if t < len(z):
            prob *= stats.norm.pdf(z[t], mu, np.sqrt(var))
            ll += np.log(prob.sum())
            prob = (prob/prob.sum()) @ matrix
    mean = prob @ mu
    variance = prob @ (var+(mu-mean)**2)
    predicted = [float(ham["forecast"].split(key+": [")[1].split("]")[0])
                 for key in ["mean", "covariance"]]
    np.testing.assert_allclose([float(ham["log_likelihood"]), *predicted], [ll, mean, variance],
                               atol=1e-10, rtol=0)
    dates, rates = np.loadtxt(rate, delimiter=",", dtype=str, skiprows=1).T
    rates = rates.astype(float)
    # Independent mean-shift DP with prefix moments.
    n = len(rates)
    sums = np.r_[0., rates.cumsum()]
    ss = np.r_[0., (rates**2).cumsum()]
    dp = np.full(n+1, np.inf)
    dp[0] = 0.
    partitions = []
    lines = command(exe, "breaks", rate, "0", "1", "120", "3", "--columns", "FEDFUNDS")
    for i, line in enumerate(lines.splitlines()):
        value, rest = line.split(" ", 1)
        ix = json.loads(rest.split("]")[0]+"]")
        nxt = np.full_like(dp, np.inf)
        for j in range((i+1)*120, n+1):
            starts = np.arange(i*120, j-119)
            costs = ss[j]-ss[starts]-(sums[j]-sums[starts])**2/(j-starts)
            nxt[j] = np.min(dp[starts]+costs)
        dp = nxt
        np.testing.assert_allclose(float(value)/n, dp[n]/n, atol=1e-10, rtol=0)
        np.testing.assert_allclose(float(value), sum(((r-r.mean())**2).sum()
                                                   for r in np.split(rates, ix)), atol=1e-10, rtol=0)
        partitions.append(dict(rss=float(value), dates=dates[ix].tolist(),
                               additional=dates[int(rest.split("date: ")[1].split(",")[0])],
                               f=float(rest.split("f: ")[1].split()[0])))
    assert len(partitions) == 4
    return dict(covariance_max_abs=errors, fedfunds=partitions,
                gdp=dict(n=len(y), ar_rss=float(ar["rss"]), ar_se=json.loads(ar["se"]),
                         ar=json.loads(ar["coefficients"]), tar_cut=float(tar["cut"]),
                         tar_rss=float(tar["rss"]), sup_lm=float(tar["sup_lm"]),
                         bootstrap_p=float(tar["p"][5:-1]), ham_ll=float(ham["log_likelihood"]),
                         ham_se=json.loads(ham["opg_se"]), forecast=predicted))


def main():
    hashes = {p.name: digest(p) for p in sorted(datasets.glob("*.csv"))}
    manifest = (datasets/"MANIFEST.md").read_text()
    assert len(hashes) == 3 and all(v in manifest for v in hashes.values())
    likelihoods()
    regressions()
    report = dict(host=platform.platform(), cpu=platform.processor(), cores=os.cpu_count(),
                  rust=command("rustc", "-V"), clang=command("clang", "--version").splitlines()[0],
                  rustflags=os.environ.get("RUSTFLAGS", ""), clangflags=os.environ.get("BENCH_CFLAGS", ""),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  statsmodels=sm.__version__, R=command("Rscript", "--version") if shutil.which("Rscript") else None,
                  data_sha256=hashes, warmups=2, threads=1, dataset=market.name, empirical=empirical(), kernels=benchmark())
    if platform.system() == "Darwin":
        report["cpu"] = command("sysctl", "-n", "machdep.cpu.brand_string")
        report["memory_bytes"] = int(command("sysctl", "-n", "hw.memsize"))
    path = here/"results.json" if "--record" in sys.argv else root/"target"/"results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
