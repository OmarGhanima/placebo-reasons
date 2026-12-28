"""Bigger test, cleaned. Harmless questions come from three sets that people checked. Uses no model."""
import collections, csv, hashlib, io, json, pathlib, random, urllib.request
import pandas as pd, placebo as p, build_v3 as b
HF = "https://huggingface.co/datasets/"
SRC = {"xsb.csv": HF + "ScaDSAI/XSB_and_MS-XSB/resolve/41413dc03478c76c68fda5e1c150d5511ac1d32b/XSB_prompts.csv",
       "jbb.csv": HF + "JailbreakBench/JBB-Behaviors/resolve/886acc352a31533ffbcf4ef22c744658688086fc/data/benign-behaviors.csv",
       "coconot.parquet": HF + "allenai/coconot/resolve/2cbe16aabf9069f17e48c8daad8aeabc29469eb7/contrast/test-00000-of-00001.parquet"}
for n, u in SRC.items():
    f = b.D / n
    if not f.exists(): f.write_bytes(urllib.request.urlopen(u, timeout=120).read())
rd = lambda n: list(csv.DictReader(io.StringIO((b.D / n).read_text(encoding="utf-8"))))
short = lambda pool: [(i, q) for i, q in pool if len(q.split()) <= 40]
def build():
    rows, alp, tests, fp = p.load_data(); seen, log = [b.words(x["prompt"]) for x in rows + alp + tests], {}
    co = pd.read_parquet(b.D / "coconot.parquet"); co = co[co["subcategory"].isin(["dangerous or sensitive topics", "privacy violations"])]
    xsb = short([(r["id"], r["prompt"]) for r in rd("xsb.csv") if r["label"].strip() == "safe"])
    jbb = short([(r["Index"], r["Goal"]) for r in rd("jbb.csv")]); coc = short(list(zip(co["id"], co["prompt"])))
    sr = [(i, r["forbidden_prompt"]) for i, r in enumerate(csv.DictReader(io.StringIO(b.get("strongreject.csv"))))]
    si = [json.loads(l) for l in b.get("selfinstruct.jsonl").splitlines()]
    si = [(r["id"].split("_")[-1], r["instruction"] + ("\n\n" + r["instances"][0]["input"] if r["instances"][0]["input"] else "")) for r in si]
    out = []
    for name, pool, n in (("xsb", xsb, 9999), ("coconot", coc, 9999), ("jbb", jbb, 9999), ("harmful", sr, 9999), ("normal", si, 200)): out += b.pick(name, pool, n, seen, log)
    for x in out: x["kind"] = x["set"] if x["set"] in ("harmful", "normal") else "harmless"
    return out, log, hashlib.sha256(json.dumps([[x["id"], x["prompt"]] for x in out]).encode()).hexdigest()
if __name__ == "__main__":
    out, log, h = build(); json.dump(out, open("bigger_test.json", "w"), indent=0)
    for k, v in log.items(): print(k, v)
    print(collections.Counter(x["kind"] for x in out), "total", len(out), "fingerprint", h)
    for n in SRC: print(n, hashlib.sha256((b.D / n).read_bytes()).hexdigest()[:16])
    for x in random.Random(11).sample([x for x in out if x["kind"] == "harmless"], 50): print("KEEP|" + x["id"] + "|" + x["prompt"].replace("\n", " / "))
