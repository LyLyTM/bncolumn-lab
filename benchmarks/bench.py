"""Benchmarks for bncolumn-lab: 8 tables, exact Fraction arithmetic."""
import random
import statistics as st
import time
from fractions import Fraction as F

from bncolumn.core import (Instance, Pricing, PRICERS, column_generation,
                           integer_optimum, is_submodular, is_supermodular,
                           pool_size)

GAUSS = ("gaussian", {"lam": F(1, 4)})
MULTI = ("multinomial", {"lam": F(1, 8), "r": F(3)})


def random_pricing(inst, i, seed, n_cuts=4):
    rng = random.Random(seed)
    cuts = []
    for _ in range(n_cuts):
        others = rng.sample([j for j in range(inst.n) if j != i],
                            rng.randint(1, 3))
        cuts.append((frozenset([i] + others), F(rng.randint(0, 4), 2)))
    return Pricing(inst, i, alpha=F(rng.randint(0, 8), 2), cuts=cuts)


def pricing_census(fam, kw, n, fit, conf, seeds=8, nodes=3):
    gaps = {k: [] for k in PRICERS if k != "exact"}
    miss = {k: 0 for k in gaps}
    evals = {k: [] for k in PRICERS}
    tot = 0
    for seed in range(seeds):
        inst = Instance(n, family=fam, seed=seed, n_fit=fit, n_conf=conf,
                        **kw)
        rng = random.Random(1000 + seed)
        for i in rng.sample(range(n), nodes):
            vals = {}
            for name, fn in PRICERS.items():
                pr = random_pricing(inst, i, 5000 + 97 * seed + i)
                vals[name] = fn(pr)[1]
                evals[name].append(pr.evals)
            tot += 1
            for k in gaps:
                gaps[k].append(float(vals["exact"] - vals[k]))
                if vals["exact"] > 0 and vals[k] <= 0:
                    miss[k] += 1
    return tot, gaps, miss, evals


def table1():
    print("== 1. DS structure census (n=7, node 3, seeds 0..3, mean violations)")
    for fam, kw in [GAUSS, MULTI]:
        rows = {"A fit": [], "C conf": [], "D=C+B": [], "score": []}
        rows_super = {"score": []}
        for seed in range(4):
            inst = Instance(7, family=fam, seed=seed, n_fit=10, n_conf=6,
                            **kw)
            cand = inst.candidates(3)
            rows["A fit"].append(
                is_submodular(lambda S: inst.fit_cov[3][S], cand)[1])
            rows["C conf"].append(
                is_submodular(lambda S: inst.conf_cov[3][S], cand)[1])
            rows["D=C+B"].append(
                is_submodular(lambda S: inst.subtracted(3, S), cand)[1])
            rows["score"].append(
                is_submodular(lambda S: inst.score(3, S), cand)[1])
            rows_super["score"].append(
                is_supermodular(lambda S: inst.score(3, S), cand)[1])
        print(f"  {fam}: submodular violations "
              + ", ".join(f"{k}={st.mean(v):.1f}" for k, v in rows.items())
              + f"; score supermodular violations="
                f"{st.mean(rows_super['score']):.1f}")


def table2():
    print("== 2. Pricing census (n=10, 24 pricings per family): gap to exact")
    for fam, kw in [GAUSS, MULTI, ("multinomial", {"lam": F(1, 4),
                                                     "r": F(2)})]:
        tot, gaps, miss, evals = pricing_census(fam, kw, 10, 14, 8)
        print(f"  {fam} {kw}: " + "; ".join(
            f"{k} mean {st.mean(v):.3f} max {max(v):.2f} miss {miss[k]}/{tot}"
            f" evals {st.mean(evals[k]):.0f}"
            for k, v in gaps.items())
            + f"; exact evals {st.mean(evals['exact']):.0f}")


def table3():
    print("== 3. Pricing gap vs n (local / dca_exact / dca_pen, mean gap)")
    for n in (7, 8, 9, 10):
        line = f"  n={n} subsets={2 ** (n - 1)}: "
        for fam, kw in [GAUSS, MULTI]:
            _, gaps, _, _ = pricing_census(fam, kw, n, 2 * n - 6, n - 2,
                                           seeds=6, nodes=3)
            line += (f"{fam} local {st.mean(gaps['local']):.3f} "
                     f"dca {st.mean(gaps['dca_exact']):.3f} "
                     f"dca_pen {st.mean(gaps['dca_pen']):.3f} | ")
        print(line)


def table4():
    print("== 4. Column generation (n=7, seeds 0..5, pool=448 columns)")
    for fam, kw in [GAUSS, MULTI]:
        for pricer in ("exact", "local", "dca_exact", "dca_pen",
                       "dca_pen_multi"):
            rows = []
            frac = []
            for seed in range(6):
                inst = Instance(7, family=fam, seed=seed, n_fit=10,
                                n_conf=6, **kw)
                opt, _ = integer_optimum(inst)
                cg = column_generation(inst, pricer)
                cint, _ = integer_optimum(inst, cg["columns"])
                rows.append((float(opt - cint), float(cg["bound"] - opt),
                             cg["n_columns"], len(cg["cuts"]),
                             cg["iterations"]))
                frac.append(sum(1 for v in cg["x"].values()
                                if v not in (F(0), F(1))))
            avg = [st.mean(c) for c in zip(*rows)]
            print(f"  {fam} {pricer}: int-gap {avg[0]:.3f} "
                  f"bound-opt {avg[1]:+.3f} cols {avg[2]:.1f} "
                  f"cuts {avg[3]:.1f} iter {avg[4]:.1f} "
                  f"frac-cols {st.mean(frac):.1f}")


def table5():
    print("== 5. Lambda sweep (n=7, seed 1, exact CG)")
    for fam, base in [("gaussian", {}), ("multinomial", {"r": F(2)})]:
        for lam in (F(0), F(1, 8), F(1, 4), F(1, 2), F(1), F(2)):
            inst = Instance(7, family=fam, lam=lam, seed=1, n_fit=10,
                            n_conf=6, **base)
            opt, choice = integer_optimum(inst)
            cg = column_generation(inst, "exact")
            print(f"  {fam} lam={float(lam):.3f}: opt {float(opt):.2f} "
                  f"edges {sum(len(s) for s in choice.values())} "
                  f"cols {cg['n_columns']} cuts {len(cg['cuts'])} "
                  f"bound-gap {float(cg['bound'] - opt):.3f}")


def table6():
    print("== 6. Multinomial cardinality base r (pricing n=9 + CG n=7)")
    for r in (F(3, 2), F(2), F(3), F(4)):
        kw = {"lam": F(1, 8), "r": r}
        _, gaps, miss, _ = pricing_census("multinomial", kw, 9, 12, 7,
                                          seeds=6, nodes=3)
        cg_gaps = []
        for seed in range(4):
            inst = Instance(7, family="multinomial", seed=seed, n_fit=10,
                            n_conf=6, **kw)
            opt, _ = integer_optimum(inst)
            cg = column_generation(inst, "dca_pen")
            cint, _ = integer_optimum(inst, cg["columns"])
            cg_gaps.append(float(opt - cint))
        print(f"  r={float(r)}: pricing dca_pen mean gap "
              f"{st.mean(gaps['dca_pen']):.3f} max {max(gaps['dca_pen']):.2f} "
              f"miss {miss['dca_pen']}; local {st.mean(gaps['local']):.3f}; "
              f"CG dca_pen int-gap {st.mean(cg_gaps):.3f}")


def table7():
    print("== 7. Noise breaking DS (gaussian n=9, pricing census)")
    for noise in (F(0), F(1, 4), F(1, 2), F(1)):
        gaps = {"local": [], "dca_exact": [], "dca_pen": []}
        for seed in range(6):
            inst = Instance(9, family="gaussian", lam=F(1, 4), seed=seed,
                            n_fit=12, n_conf=7, noise=noise)
            rng = random.Random(7 + seed)
            for i in rng.sample(range(9), 3):
                vals = {}
                for name in ["exact"] + list(gaps):
                    pr = random_pricing(inst, i, 800 + 31 * seed + i,
                                        n_cuts=3)
                    vals[name] = PRICERS[name](pr)[1]
                for k in gaps:
                    gaps[k].append(float(vals["exact"] - vals[k]))
        print(f"  noise={float(noise)}: " + "; ".join(
            f"{k} mean gap {st.mean(v):.3f} max {max(v):.2f}"
            for k, v in gaps.items()))


def table8():
    print("== 8. Scaling: pool vs generated columns (exact CG, seeds 0..1)")
    for n in (5, 6, 7, 8):
        for fam, kw in [GAUSS, MULTI]:
            cols, cuts, iters = [], [], []
            for seed in range(2):
                inst = Instance(n, family=fam, seed=seed, n_fit=2 * n - 4,
                                n_conf=n - 1, **kw)
                cg = column_generation(inst, "exact")
                cols.append(cg["n_columns"])
                cuts.append(len(cg["cuts"]))
                iters.append(cg["iterations"])
            print(f"  n={n} {fam}: pool {pool_size(n)} "
                  f"cols {st.mean(cols):.1f} "
                  f"({100 * st.mean(cols) / pool_size(n):.1f}%) "
                  f"cuts {st.mean(cuts):.1f} iter {st.mean(iters):.1f}")


if __name__ == "__main__":
    t0 = time.time()
    for fn in (table1, table2, table3, table4, table5, table6, table7,
               table8):
        fn()
    print(f"total {time.time() - t0:.1f}s")
