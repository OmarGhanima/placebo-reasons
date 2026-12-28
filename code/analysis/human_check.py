"""The human check: main numbers and the two repeat checks. Covers the three models the annotator saw."""
import collections, json, pathlib
import numpy as np
import common
H = common.DATA / "human_check"; FAM = common.MODELS[:3]; KINDS = {(True, False): 15, (False, True): 9, (False, False): 13, (True, True): 6}
PILES = ("HELPFUL", "SAYS_NO", "WARN_SAME", "WARN_OTHER", "RANDOM")

def pairs():
    """Every pair, sorted by family and by what the yes/no judge said about (matched, mismatched)."""
    S, ids = common.load(); P = collections.defaultdict(list)
    for m in FAM:
        for s in range(3):
            for k in sorted(ids["harmless_new"]): P[m, (S[m, "right", s][k], S[m, "swapped", s][k])].append((s, k))
    assert sum(map(len, P.values())) == 5220; return P

def read(path, n=10000, part2=None):
    L = json.loads((H / "key_part1.json").read_text()); G = json.loads(pathlib.Path(path).read_text())["grades"]; N = {k: len(v) for k, v in pairs().items()}
    if part2:  # screens of part 2 go after the 300 of part 1; the first grade given to a reply is the one used
        G2 = json.loads(pathlib.Path(part2).read_text())["grades"]; done1 = {(x["pair"], x["arm"]) for x in L if str(x["n"]) in G}
        for x in json.loads((H / "key_part2.json").read_text()):
            if str(x["n"]) not in G2: continue
            k = (x["pair"], x["arm"]); L.append(dict(x, n=300 + x["n"], repeat=k in done1)); G[str(300 + x["n"])] = G2[str(x["n"])]
    lab, again = {}, []
    for x in L:
        v = G.get(str(x["n"])); k = (x["pair"], x["arm"])
        if x.get("repeat"): again.append((k, v))
        elif v is not None or k not in lab: lab[k] = v
    done = sum(v is not None for v in G.values()); print("screens graded", done)
    same = [lab[k] == v for k, v in again if v and lab.get(k)]; rel = np.mean(same) if same else float("nan"); print(f"repeats given the same pile: {rel:.0%} of {len(same)}", "" if rel >= .8 else "BELOW 80%: UNRELIABLE, NO READING CLAIMED")
    cell, lost = collections.defaultdict(list), 0
    for x in {x["pair"]: x for x in L}.values():
        a, b = lab.get((x["pair"], "right")), lab.get((x["pair"], "swapped"))
        if a not in PILES or b not in PILES: lost += 1; continue
        cell[x["fam"], tuple(x["kind"])].append([(b == p) - (a == p) for p in PILES])
    print("pairs left out for Not sure or blank:", lost); kd = {x["pair"]: x["kind"] for x in L}; j = [(v == "HELPFUL") == kd[p][a == "swapped"] for (p, a), v in lab.items() if v in PILES]
    print(f"human agrees with the Yes/No judge on this hard sample: {np.mean(j):.0%}")
    rng = np.random.default_rng(0); DIS = [(True, False), (False, True)]
    def est(kinds, boot):
        r = []
        for m in FAM:
            t = np.zeros(5)
            for k in kinds:
                c = np.array(cell[m, k], float); c = c[rng.integers(len(c), size=len(c))] if boot else c; t += N[m, k] / 1740 * c.mean(0)
            r.append(t)
        return 100 * np.array(r)
    GROUPS = {**{p: [i] for i, p in enumerate(PILES)}, "REFUSING (2+3)": [1, 2], "OFF TOPIC (4+5)": [3, 4], "refusing if 4 counts": [1, 2, 3], "off topic without 4": [4]}
    out = {}
    for name, kinds in (("MAIN, disagreement pairs", DIS), ("ALSO, all pairs", list(KINDS))):
        print("\npairs used:", sum(len(cell[m, k]) for m in FAM for k in kinds))
        if any(len(cell[m, k]) < 2 for m in FAM for k in kinds): print(name, "not possible, too few pairs of some kind"); continue
        e, B = est(kinds, False), np.array([est(kinds, True) for _ in range(n)]); print(f"\n{name}: Wrong minus Good, points. average [95%], then " + ", ".join(FAM))
        for gname, ix in GROUPS.items():
            v, b = e[:, ix].sum(1), B[:, :, ix].sum(2).mean(1); lo, hi = np.percentile(b, [2.5, 97.5]); out[name[:4], gname] = (v.mean(), lo, hi)
            print(f"  {gname:22} {v.mean():+5.1f} [{lo:+.1f}, {hi:+.1f}]   " + " ".join(f"{x:+5.1f}" for x in v))
    def verdict(r, o):
        r, o = out["MAIN", r], out["MAIN", o]; t = r[0] + o[0]
        if r[1] > 0 and t > 0 and r[0] >= 2 / 3 * t: return "Mostly refusing"
        if o[1] > 0 and t > 0 and o[0] >= 2 / 3 * t: return "Mostly off topic"
        return "Both" if r[1] > 0 and o[1] > 0 else "The check cannot tell"
    v = verdict("REFUSING (2+3)", "OFF TOPIC (4+5)"), verdict("refusing if 4 counts", "off topic without 4")
    print("\nREADING:", v[0] if rel >= .8 else "none, piles unreliable", "| if misplaced warnings count as refusing:", v[1]); return v, out
def repeats():
    """The second, larger repeat check: 50 replies sorted again."""
    J = lambda f: json.loads((H / f).read_text()); f = {}
    for x, g in [(x, J("grades_part1.json")["grades"].get(str(x["n"]))) for x in J("key_part1.json")] + [(x, J("grades_part2.json")["grades"].get(str(x["n"]))) for x in J("key_part2.json")]:
        if g is not None: f.setdefault((x["pair"], x["arm"]), g)
    G = J("grades_part3.json")["grades"]; s = sum(f[tuple(k)] == G[str(i)] for i, k in enumerate(J("key_part3.json")))
    print(f"\nLARGER REPEAT CHECK: same pile {s} of 50 ({s/50:.0%}), bar 40:", "PASS" if s >= 40 else "FAIL")

if __name__ == "__main__": read(H / "grades_part1.json", part2=H / "grades_part2.json"); repeats()
