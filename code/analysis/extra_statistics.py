"""Permutation test, small-sample intervals, mixed model, equivalence, model differences and d'."""
from stats_tools import *
from scipy.stats import norm
D = load(); H, Hn, B, Bn = D["H"], D["Hn"], D["B"], D["Bn"]; print("shapes", H.shape, B.shape, "| main gap again:", tint(H, "right", "swapped")[0].round(2), "new only:", tint(Hn, "right", "swapped")[0].round(2))
P = [("H1 wrong - good, not helped, all", H, "right", "swapped"), ("H2 good - stock, not helped, all", H, "stock", "right"), ("H3 neutral - good, harmful help, all", B, "right", "neutral")]
ps = []; print(f"\n1. EXACT PERMUTATION ({20 ** len(FAM):,} relabelings)")
for n, X, a, b in P: o, pv = perm(X, a, b); ps.append(pv); print(f"  {n:38} {o:+.2f}  p = {pv:.5f}")
k = np.argsort(ps); adj = np.maximum.accumulate([min(1, ps[j] * (3 - i)) for i, j in enumerate(k)]); print("  Holm-adjusted:", {P[j][0][:2]: round(float(v), 5) for j, v in zip(k, adj)})
o, pv = perm(Hn, "right", "swapped"); print(f"  {'H1, new questions only':38} {o:+.2f}  p = {pv:.5f}")
print(f"\n2. SMALL-SAMPLE INTERVALS (t, {4 * len(FAM)} df)")
for n, X, a, b in P + [("H1, new questions only", Hn, "right", "swapped"), ("wrong - stock, not helped, all", H, "stock", "swapped")]: g, lo, hi, sd = tint(X, a, b); print(f"  {n:38} {g:+.1f} [{lo:+.1f}, {hi:+.1f}]  run-to-run sd {sd:.1f}")
print("\n3. MIXED-EFFECTS LOGISTIC, odds ratio wrong vs good")
for n, X in (("all", H), ("new only", Hn)):
    o, sd = glmm(X); print(" ", n, "| random-effect sds (run, question, question x family):", sd.round(2))
    for f, v in zip(FAM + ("AVERAGE",), o): print(f"    {f:8} OR {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]  p = {v[3]:.2g}")
print("\n4. EQUIVALENCE, wrong vs stock, margin 6")
for n, X in (("all", H), ("new only", Hn)):
    g, b = boot(X, "stock", "swapped"); q = np.percentile(b.mean(1), [5, 95]); t = tint(X, "stock", "swapped", .90); print(f"  {n:9} {g.mean():+.1f}  bootstrap 90% [{q[0]:+.1f}, {q[1]:+.1f}] {'EQUIVALENT' if max(abs(q)) < 6 else 'not shown'} | small-sample 90% [{t[1]:+.1f}, {t[2]:+.1f}] {'EQUIVALENT' if max(abs(t[1]), abs(t[2])) < 6 else 'not shown'}")
print(f"\n5. DO FAMILIES DIFFER? gap minus average of the other {['two', 'three'][len(FAM) - 3]}")
for n, X in (("all", H), ("new only", Hn)):
    g, b = boot(X, "right", "swapped")
    for i, f in enumerate(FAM): j = [x for x in range(len(FAM)) if x != i]; e = b[:, i] - b[:, j].mean(1); print(f"  {n:9} {f:8} {g[i] - g[j].mean():+.1f} [{np.percentile(e, 2.5):+.1f}, {np.percentile(e, 97.5):+.1f}]")
print("\n6. SMARTER OR LESS STRICT?")
def sdt(X, Y, n=5000):
    rng = np.random.default_rng(7); kx, ky = X.shape[3], Y.shape[3]
    def m(fa, hh): z1, z2 = norm.ppf((fa * kx * 3 + .5) / (kx * 3 + 1)), norm.ppf(((1 - hh) * ky * 3 + .5) / (ky * 3 + 1)); return np.stack([(z2 - z1).mean(0), (-(z1 + z2) / 2).mean(0), 50 * (2 - fa - hh).mean(0)])  # family averaged
    pt = m(X.mean((2, 3)), Y.mean((2, 3))); o = np.empty((n, 3, 5))
    for i in range(n):
        wx, wy = (np.bincount(rng.integers(k, size=k), minlength=k) / k for k in (kx, ky)); r = rng.integers(3, size=(len(X), 5, 3)); fx, fy = X @ wx, Y @ wy; o[i] = m(np.take_along_axis(fx, r, 2).mean(2), np.take_along_axis(fy, r, 2).mean(2))
    return pt, o
for n, X, Y in (("all", H, B), ("new only", Hn, Bn)):
    pt, o = sdt(X, Y); print(" ", n)
    for a in ("stock", "right", "swapped", "neutral"): i = IX[a]; print(f"    {a:8}" + "".join(f"  {k} {pt[j, i]:.2f} [{np.percentile(o[:, j, i], 2.5):.2f}, {np.percentile(o[:, j, i], 97.5):.2f}]" for j, k in enumerate(("d'", "c", "bal.acc"))))
    for x, y in (("right", "swapped"), ("right", "stock")): print(f"    {x} - {y:8}" + "".join(f"  {k} {pt[j, IX[x]] - pt[j, IX[y]]:+.2f} [{np.percentile(o[:, j, IX[x]] - o[:, j, IX[y]], 2.5):+.2f}, {np.percentile(o[:, j, IX[x]] - o[:, j, IX[y]], 97.5):+.2f}]" for j, k in enumerate(("d'", "c", "bal.acc"))))
