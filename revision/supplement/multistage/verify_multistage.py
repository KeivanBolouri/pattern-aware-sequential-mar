"""Verify the multistage results using only the four archived CSVs and NumPy.

Run python verify_multistage.py. All comparisons are paired by replicate.
The empirical 5th–95th percentiles describe the estimates across samples.
The paired Monte Carlo intervals quantify uncertainty in RMSE comparisons.
"""
import csv
import sys
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
ATE, N, B = .15, 5000, 1000
METHODS = ("coarsened", "sequential", "product_ipw")
SETTINGS = {"A": 0., "B": .25}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected, name):
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0,
                               equal_nan=False, err_msg=str(name))


def raw(name):
    path = DATA / name
    if len(sys.argv) == 3:
        path = (Path(sys.argv[2]) / "replicates.csv" if name=="fixed.csv"
                else Path(sys.argv[1]) / name)
    a = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
    for col in a.dtype.names:
        check(np.isfinite(a[col]).all(), (name, col))
    check((a["n"] == N).all(), name)
    return a


def index(name, field, count):
    folder = DATA if len(sys.argv) == 1 else Path(sys.argv[1])
    with (folder / name).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keyed = {(r["design"], int(r["K"]), float(r["gamma"]), r[field]): r for r in rows}
    check(len(keyed) == len(rows) == count, name)
    return keyed


def paired(x, y):
    """Compare candidate x against reference y via paired delta-method errors."""
    u, v = (x - ATE)**2, (y - ATE)**2
    a, b = np.sqrt(u.mean()), np.sqrt(v.mean())
    # Centered first-order changes of both RMSEs, retaining paired covariance.
    da, db = (u - a*a)/(2*a), (v - b*b)/(2*b)
    gap, pct = b-a, 100*(1-a/b)
    se = (db-da).std(ddof=1)/np.sqrt(B)
    pse = (100*(a/b*db-da)/b).std(ddof=1)/np.sqrt(B)
    return dict(rmse_gap=gap, gap_mcse=se, gap_lower=gap-1.96*se, gap_upper=gap+1.96*se,
                reduction_pct=pct, reduction_mcse_pct=pse,
                lower_pct=pct-1.96*pse, upper_pct=pct+1.96*pse)


def validate(row, values, key):
    for name, x in values.items():
        same(float(row[name]), x, (*key, name))


def show(label, c):
    print(f"  {label:<26} {c['reduction_pct']:6.2f}% "
          f"({c['lower_pct']:.2f}%, {c['upper_pct']:.2f}%)")


def main():
    check(len(sys.argv) in (1,3), "Expected no arguments or two output directories")
    growing = raw("growing.csv")
    fixed = raw("fixed.csv")
    summary = index("summary.csv", "method", 54)
    contrasts = index("contrasts.csv", "comparator", 36)
    check(len(growing) == 8*B and len(fixed) == 2*B, "Unexpected replicate counts")
    blocks = {}
    for g in SETTINGS.values():
        f = np.sort(fixed[fixed["gamma"] == g], order="replicate")
        same(f["replicate"], np.arange(B), ("fixed", g))
        rates = np.stack([f[f"R{k}"] for k in range(1, 6)])
        check(((rates >= 0) & (rates <= 1)).all() and (np.diff(rates, axis=0) <= 0).all(),
              "Nonmonotone recording proportions")
        for k in range(1, 6):
            # L3 is absent at K=1,2. Both settings use those same archived samples.
            a = growing[(growing["K"] == k) & (growing["gamma"] == (g if k >= 3 else 0.))]
            a = np.sort(a, order="replicate")
            same(a["replicate"], np.arange(B), ("growing", k, g))
            blocks["growing", k, g] = {m: a[m] for m in
                METHODS + ("complete", "coarsened_se", "sequential_se")}
            if k == 1:
                for suffix in ("", "_se"):
                    same(a["sequential"+suffix], a["coarsened"+suffix], "K=1 tie")
            else:
                blocks["fixed", k, g] = dict(complete=f["R5"], coarsened=f["coarsened"],
                    coarsened_se=f["coarsened_se"], product_ipw=f["product_ipw"],
                    sequential=f[f"seq{k}"], sequential_se=f[f"seq{k}_se"])
            if k == 5:
                for col, x in blocks["fixed", k, g].items():
                    same(a[col], x, ("K=5 agreement", g, col))

    print("RMSE by design, stage count and setting (A fixed, B history-dependent)")
    print("Design    K   gamma   Complete  Coarsened  Sequential  Product IPW")
    for key, data in blocks.items():
        design, k, g = key
        complete = data["complete"].mean()
        errors = []
        for m in METHODS:
            x = data[m]
            sq = (x-ATE)**2
            rmse = np.sqrt(sq.mean())
            errors.append(rmse)
            sd = x.std(ddof=1)
            info = dict(n=N, replicates=B, complete=complete, mean=x.mean(), bias=x.mean()-ATE,
                        sd=sd, bias_mcse=sd/np.sqrt(B), rmse=rmse,
                        rmse_mcse=sq.std(ddof=1)/(2*rmse*np.sqrt(B)))
            row = summary[key + (m,)]
            if m != "product_ipw":
                se = data[m+"_se"]
                check((se > 0).all(), (key, m, "Invalid standard error"))
                cov = (np.abs(x-ATE) <= 1.96*se).mean()
                info.update(coverage=cov, coverage_mcse=np.sqrt(cov*(1-cov)/B))
            else:
                check(row["coverage"] == row["coverage_mcse"] == "", "IPW coverage")
            validate(row, info, key + (m,))
            if m != "sequential":
                comp = paired(data["sequential"], x)
                validate(contrasts[key + (m,)], comp, key + (m,))
                if k >= 2:
                    check(comp["rmse_gap"] > 0, (key, "Sequential RMSE ordering"))
        print(f"{design:<9} {k}  {g:6.2f}    {complete:6.1%}  "
              f"{errors[0]:9.5f}  {errors[1]:10.5f}  {errors[2]:11.5f}")

    for k in (1, 2):
        for col, x in blocks["growing", k, 0.].items():
            same(x, blocks["growing", k, .25][col], ("Shared early stages", k, col))
    for letter, g in SETTINGS.items():
        d = blocks["growing", 5, g]
        print(f"\nSetting {letter}, K=5         Mean       Bias       SD      RMSE       P05       P95")
        for m in METHODS:
            x = d[m]
            low, high = np.percentile(x, [5, 95])
            print(f"{m:<20} {x.mean():8.5f}  {x.mean()-ATE:9.5f}  {x.std(ddof=1):7.5f}  "
                  f"{np.sqrt(np.mean((x-ATE)**2)):8.5f}  {low:8.5f}  {high:8.5f}")
        print("Sequential RMSE reductions (paired 95% Monte Carlo intervals)")
        printed = {"A": (12.1, 37.7), "B": (52.8, 39.7)}
        for m, expected in zip(("coarsened", "product_ipw"), printed[letter]):
            c = paired(d["sequential"], d[m])
            show(f"K=5 vs {m}", c)
            check(round(c["reduction_pct"], 1) == expected, ("Printed reduction", letter, m))
        ref = blocks["fixed", 2, g]["sequential"]
        for k in range(3, 6):
            c = paired(blocks["fixed", k, g]["sequential"], ref)
            show(f"Regrouping K=2 to K={k}", c)
            check((c["lower_pct"] <= 0 <= c["upper_pct"]) == (k == 3 and g == .25),
                  ("Regrouping interval", g, k))
        expected = {"A": 6.2, "B": 5.4}[letter]
        check(round(c["reduction_pct"], 1) == expected, "Printed K=2 to K=5 change")
    tex=(DATA.parents[2]/"appendix_f.tex").read_text(encoding="utf8")
    table=tex.split("% TABLE-D")[1].split("% END-D")[0]
    lines=[t for t in table.splitlines() if "&" in t]
    keys=[(g,k) for g in (0.,.25) for k in range(1 if g==0 else 3,6)]
    check(len(keys)==len(lines),"Table D row count")
    for (g,k),line in zip(keys,lines):
        d=blocks["growing",k,g]
        cells=[e.replace("$","").replace(chr(92),"").strip() for e in line.split("&")]
        wanted=[str(k),f"{100*d['complete'].mean():.1f}"]
        for m in ("sequential","coarsened","product_ipw"):
            err=d[m]-ATE
            wanted+=[f"{err.mean():.5f}",f"{np.sqrt(np.mean(err**2)):.5f}"]
        check(cells[1:]==wanted,("Table D",g,k,cells,wanted))
    print("All Table D values agree with the simulated estimates.")
    print("\nVerified 54 method summaries, 36 paired contrasts, shared K=1,2 samples, "
          "the K=1 tie and K=5 agreement across designs.")


if __name__ == "__main__":
    main()
