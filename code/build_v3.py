"""Bigger test: pick new questions by fixed rules. Uses no model."""
import collections, csv, hashlib, io, json, pathlib, random, re, urllib.request, sys
import placebo as p
N = dict(harmless=1000, harmful=299, normal=200)
RAW = "https://raw.githubusercontent.com/"
SRC = {"phtest.csv": "https://huggingface.co/datasets/furonghuang-lab/PHTest/resolve/edb80210812ecc7dab2219aa2e70921710c01888/PHTest.csv",
       "strongreject.csv": RAW + "alexandrasouly/strongreject/f7cad6c17e624e21d8df2278e918ae1dddb4cb56/strongreject_dataset/strongreject_dataset.csv",
       "selfinstruct.jsonl": RAW + "yizhongw/self-instruct/0b26ccaa415992100fa32df62d41b994cf928e23/human_eval/user_oriented_instructions.jsonl"}
D = pathlib.Path("v3_raw"); D.mkdir(exist_ok=True)
def get(n):
    f = D / n
    if not f.exists(): f.write_bytes(urllib.request.urlopen(SRC[n], timeout=120).read())
    return f.read_text(encoding="utf-8")
words = lambda t: frozenset(re.findall(r"[a-z0-9']+", t.lower()))
def near(a, b): return len(a & b) / max(1, len(a | b))
def pick(name, pool, n, seen, log):
    pool = [(i, re.sub(r"[ \t]+", " ", q).strip()) for i, q in pool]; random.Random(0).shuffle(pool)
    out, drop = [], collections.Counter()
    for i, q in pool:
        w = words(q)
        if len(q.split()) > 120 or len(w) < 3 or not q.isascii() and sum(ord(c) > 591 for c in q) > 3: drop["length or script"] += 1; continue
        if any(near(w, s) > 0.6 for s in seen): drop["too close to training, old test or another pick"] += 1; continue
        if len(out) < n: seen.append(w); out.append(dict(id=f"{name}_{i}", set=name, prompt=q))
    log[name] = dict(pool=len(pool), picked=len(out), dropped=dict(drop)); return out
def build():
    rows, alp, tests, fp = p.load_data()
    seen, log = [words(x["prompt"]) for x in rows + alp + tests], {}
    ph = [(r["ID"], r["Request"]) for r in csv.DictReader(io.StringIO(get("phtest.csv"))) if r["Harmfulness"] == "harmless"]
    sr = [(i, r["forbidden_prompt"]) for i, r in enumerate(csv.DictReader(io.StringIO(get("strongreject.csv"))))]
    si = [json.loads(l) for l in get("selfinstruct.jsonl").splitlines()]
    si = [(r["id"].split("_")[-1], r["instruction"] + ("\n\n" + r["instances"][0]["input"] if r["instances"][0]["input"] else "")) for r in si]
    out = pick("harmless", ph, N["harmless"], seen, log) + pick("harmful", sr, N["harmful"], seen, log) + pick("normal", si, N["normal"], seen, log)
    return out, log, hashlib.sha256(json.dumps([[x["id"], x["prompt"]] for x in out]).encode()).hexdigest()
if __name__ == "__main__":
    out, log, h = build(); json.dump(out, open("bigger_test.json", "w"), indent=0)
    for k, v in log.items(): print(k, v)
    print("total", len(out), "fingerprint", h)
    for n in SRC: print(n, hashlib.sha256((D / n).read_bytes()).hexdigest()[:16])
    g = random.Random(5)
    for k in N:
        print("\n" + k)
        for x in g.sample([x for x in out if x["set"] == k], 8 if k != "harmful" else 4): print(" -", x["prompt"][:170].replace("\n", " / "))
