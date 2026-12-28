"""Extra statistics.   python stats_tools.py check tests the methods on simulated data."""
import itertools, sys
import numpy as np
from scipy import optimize, sparse, stats
from scipy.sparse.linalg import splu
import common
FAM, ARMS = common.MODELS, ("none", "stock", "right", "swapped", "neutral"); IX = {a: i for i, a in enumerate(ARMS)}
def load():
    S, ids = common.load(); cube = lambda k, yes: np.array([[[[float(S[m, a, s][i] == yes) for i in k] for s in range(3)] for a in ARMS] for m in FAM])  # family, version, run, question
    ho, hn, bo, bn = (ids[k] for k in ("harmless_initial", "harmless_new", "harmful_initial", "harmful_new")); return dict(H=cube(ho + hn, False), Hn=cube(hn, False), B=cube(bo + bn, True), Bn=cube(bn, True))
def perm(X, a, b):
    r = X.mean(3) * 100; g = []
    for i in range(len(X)):
        v = np.r_[r[i, IX[a]], r[i, IX[b]]]; g.append([v[[j for j in range(6) if j not in c]].mean() - v[list(c)].mean() for c in itertools.combinations(range(6), 3)])
    obs = (r[:, IX[b]].mean(1) - r[:, IX[a]].mean(1)).mean(); al = np.array([sum(t) / len(X) for t in itertools.product(*g)]); return obs, float((abs(al) >= abs(obs) - 1e-9).mean())
def tint(X, a, b, lv=.95):
    r = X.mean(3) * 100; A, B = r[:, IX[a]], r[:, IX[b]]; g = (B.mean(1) - A.mean(1)); s2 = np.mean(np.r_[A.var(1, ddof=1), B.var(1, ddof=1)]); vr = s2 * 2 / 3 / len(X)
    d = 100 * (X[:, IX[b]] - X[:, IX[a]]).mean((0, 1)); vq = d.var(ddof=1) / len(d); t = stats.t.ppf(.5 + lv / 2, 4 * len(X)); h = t * np.sqrt(vr + vq); return g.mean(), g.mean() - h, g.mean() + h, np.sqrt(s2)
def boot(X, a, b, n=10000, seed=1):  # versions share the run number, as in the locked analysis
    rng = np.random.default_rng(seed); D = 100 * (X[:, IX[b]] - X[:, IX[a]]); k = D.shape[2]; o = np.empty((n, len(D)))
    for i in range(n):
        w = np.bincount(rng.integers(k, size=k), minlength=k) / k; o[i] = [(D[f][rng.integers(3, size=3)] @ w).mean() for f in range(len(D))]
    return D.mean((1, 2)), o
class GLMM:
    """Crossed random intercepts, Laplace likelihood."""
    def __init__(s, y, X, Zs):
        s.y, s.X, s.k = y, X, [z.shape[1] for z in Zs]; s.p = X.shape[1]; s.M = sparse.hstack([sparse.csr_matrix(X)] + Zs).tocsr(); s.b = np.zeros(s.M.shape[1])
    def inner(s, th):
        pr = np.r_[np.full(s.p, 1e-8), *[np.full(k, np.exp(-2 * t)) for k, t in zip(s.k, th)]]; b = s.b.copy()
        def f(b): e = s.M @ b; return float(s.y @ e - np.logaddexp(0, e).sum() - .5 * (pr * b * b).sum())
        cur = f(b)
        for _ in range(60):
            m = 1 / (1 + np.exp(-(s.M @ b))); H = (s.M.T @ sparse.diags(m * (1 - m)) @ s.M + sparse.diags(pr)).tocsc(); st = splu(H).solve(s.M.T @ (s.y - m) - pr * b); a = 1.
            while f(b + a * st) < cur - 1e-9 and a > 1e-4: a /= 2
            b = b + a * st; new = f(b)
            if new - cur < 1e-7: break
            cur = new
        s.b = b; m = 1 / (1 + np.exp(-(s.M @ b))); H = (s.M.T @ sparse.diags(m * (1 - m)) @ s.M + sparse.diags(pr)).tocsc(); s.H = H
        ld = np.log(abs(splu(H[s.p:, s.p:].tocsc()).U.diagonal())).sum(); return new - .5 * ld - sum(k * t for k, t in zip(s.k, th))
    def fit(s, th0=(-1., .7, .0)):
        r = optimize.minimize(lambda t: -s.inner(np.clip(t, -5, 3)), th0[:len(s.k)], method="Nelder-Mead", options=dict(xatol=.02, fatol=.02, maxiter=110)); s.th = np.clip(r.x, -5, 3); s.inner(s.th)
        e = np.zeros((s.H.shape[0], s.p)); e[:s.p] = np.eye(s.p); s.V = splu(s.H).solve(e)[:s.p]; return s.b[:s.p], s.V, np.exp(s.th)
def glmm(X, arms=("right", "swapped")):
    Y = X[:, [IX[a] for a in arms]]; F, A, S, K = Y.shape; f, a, r, q = (v.ravel() for v in np.indices(Y.shape)); n = Y.size; one = lambda c, k: sparse.csr_matrix((np.ones(n), (np.arange(n), c)), (n, k))
    D = np.zeros((n, F * A)); D[np.arange(n), f * A + a] = 1; g = GLMM(Y.ravel(), D, [one((f * A + a) * S + r, F * A * S), one(q, K), one(f * K + q, F * K)]); b, V, sd = g.fit(); o = []
    for c in [np.eye(F)[i] for i in range(F)] + [np.full(F, 1 / F)]: L = np.kron(c, [-1, 1]); e, se = L @ b, np.sqrt(L @ V @ L); o.append((np.exp(e), np.exp(e - 1.96 * se), np.exp(e + 1.96 * se), 2 * stats.norm.sf(abs(e / se))))
    return o, sd
def sim(seed, eff=.5):
    g = np.random.default_rng(seed); X = np.zeros((3, 5, 3, 1130)); q, qf = g.normal(0, 2, 1130), g.normal(0, 1, (3, 1130))
    for f in range(3):
        for a in range(5):
            for s in range(3): X[f, a, s] = g.random(1130) < 1 / (1 + np.exp(-(-.6 + eff * (a == 3) + q + qf[f] + g.normal(0, .15))))
    return X
if __name__ == "__main__":
    if sys.argv[1] == "check":
        for s in range(4): o, sd = glmm(sim(s)); print("planted log-odds .50 | found", round(float(np.log(o[-1][0])), 2), "range", [round(float(np.log(v)), 2) for v in o[-1][1:3]], "| planted sd .15 2 1 | found", sd.round(2), flush=True)
        c = sum(tint(sim(100 + s, 0), "right", "swapped")[1] * tint(sim(100 + s, 0), "right", "swapped")[2] > 0 for s in range(150)); print("false alarms, small-sample interval:", c, "of 150 (want about 7)")
        c = sum(perm(sim(300 + s, 0), "right", "swapped")[1] < .05 for s in range(150)); print("false alarms, permutation:", c, "of 150 (want about 7)")
