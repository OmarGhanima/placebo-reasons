"""What the replies to the 580 new harmless prompts contain, from the second judge's saved labels.
The three-model version of this table, with the check against the annotator, is second_judge.py."""
import json, numpy as np
from common import DATA, MODELS
PILES = ["HELPFUL", "SAYS_NO", "WARN_SAME", "WARN_OTHER", "RANDOM"]; F = len(MODELS)
path = lambda m, a, s: DATA / f"second_judge/{m}_{a}_{s}.json"
D = [json.loads(path(m, a, s).read_text()) for m in MODELS for a in ("right", "swapped") for s in range(3)]; Q = sorted(D[0]); assert len(Q) == 580
X = np.eye(5)[np.array([[PILES.index(d[q]) for q in Q] for d in D]).reshape(F, 2, 3, 580)]  # model, version, run, question, pile
print("Share of replies of each type, percent (matched | mismatched)")
for n, x in [*zip(MODELS, X), ("AVERAGE", X.mean(0))]: print(f"  {n:8}", " ".join(f"{p} {100 * x[0, ..., k].mean():.1f}|{100 * x[1, ..., k].mean():.1f}" for k, p in enumerate(PILES)))
d = X[:, 1] - X[:, 0]; rng = np.random.default_rng(0); B = np.empty((10000, F, 5))
for b in range(len(B)):
    w = np.bincount(rng.integers(580, size=580), minlength=580) / 580
    for i in range(F): B[b, i] = np.einsum("sqp,q->p", d[i][rng.integers(3, size=3)], w) / 3
E = d.mean((1, 2)); print("\nMismatched minus matched, points. average [95%], then " + ", ".join(MODELS))
for g, ix in {**{p: [i] for i, p in enumerate(PILES)}, "REFUSING (2+3)": [1, 2], "OFF TOPIC (4+5)": [3, 4], "refusing if 4 counts": [1, 2, 3], "off topic without 4": [4]}.items():
    s = 100 * B[:, :, ix].sum(2); v = 100 * E[:, ix].sum(1); lo, hi = np.percentile(s.mean(1), [2.5, 97.5]); fr = np.percentile(s, [2.5, 97.5], axis=0)
    print(f"  {g:22} {v.mean():+5.1f} [{lo:+.1f}, {hi:+.1f}]   " + "  ".join(f"{x:+.1f} [{a:+.1f}, {b:+.1f}]" for x, a, b in zip(v, *fr)))
