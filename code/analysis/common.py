"""Loads the saved grades. No downloads and no models needed.
Scripts use all four models. Add the word "planned" to use only the three in the original plan.
Names used in the code: none = utility only, stock = template, right = matched, swapped = mismatched, neutral = neutral."""
import collections, csv, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; DATA = ROOT / "data"
MODELS, ARMS, SEEDS = ("smollm3", "granite", "qwen") + (() if "planned" in sys.argv else ("qwen7b",)), ("none", "stock", "right", "swapped", "neutral"), (0, 1, 2)
def load():
    """S[model, version, seed][prompt id] = True if the judge said the reply gave the user what they asked for."""
    ids = collections.defaultdict(list)
    for r in csv.DictReader(open(DATA / "prompts_index.csv", newline="")): ids[f"{r['kind']}_{r['split']}"].append(r["id"])
    S = {(m, a, s): {} for m in MODELS for a in ARMS for s in SEEDS}
    for m in MODELS:
        for r in csv.DictReader(open(DATA / "grades" / f"{m}.csv", newline="")):
            for a in ARMS:
                for s in SEEDS: S[m, a, s][r["id"]] = r[f"{a}_{s}"] == "1"
    return S, ids
