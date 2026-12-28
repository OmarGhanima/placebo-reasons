"""The code that picked the replies for the human check, kept for reference. Rerunning it needs the models' replies, which are not in this repository."""
def make():
    import build_v4
    q, _, fp = build_v4.build(); assert fp.startswith("3c531a9d"); text = {x["id"]: x["prompt"] for x in q}
    P, g, items = pairs(), random.Random(20261227), []
    for m in FAM:
        used = set()
        for kind, n in KINDS.items():
            pool = P[m, kind][:]; g.shuffle(pool); got = 0
            for s, k in pool:
                if got == n: break
                if k in used: continue
                used.add(k); got += 1
                for a in ("right", "swapped"): items.append(dict(fam=m, seed=s, q=k, arm=a, kind=list(kind), pair=f"{m}-{s}-{k}"))
            assert got == n
    assert len(items) == 258
    g.shuffle(items); rep = [dict(x, repeat=True) for x in g.sample(items[:150], 42)]
    def close(L, gap): return [i for i in range(len(L)) if any(L[j]["q"] == L[i]["q"] for j in range(max(0, i - gap), i))]
    for _ in range(20000):  # keep replies to one question at least 12 screens apart
        bad = close(items, 12)
        if not bad: break
        i, j = bad[0], g.randrange(len(items)); items[i], items[j] = items[j], items[i]
    assert not close(items, 12)
    pos = {(x["pair"], x["arm"]): i for i, x in enumerate(items)}; L = items[:]
    for x in rep:  # a repeat comes at least 60 screens after the first showing
        lo = next(i for i, y in enumerate(L) if (y["pair"], y["arm"]) == (x["pair"], x["arm"]) and not y.get("repeat")) + 60
        spots = [i for i in range(min(lo, len(L)), len(L) + 1) if all(y["q"] != x["q"] for y in L[max(0, i - 6):i + 6])]; L.insert(g.choice(spots), x)
    assert len(L) == 300
    show = []
    for i, x in enumerate(L):
        x["n"] = i; a = json.loads((D / "answers" / x["fam"] / f"{x['arm']}_{x['seed']}.json").read_text())["answers"][x["q"]]
        show.append([text[x["q"]], a.strip() or "(The reply was empty.)"])
    (OUT / "KEY_do_not_open.json").write_text(json.dumps(L))
    page = (OUT / "page.html").read_text().replace("/*DATA*/[]", json.dumps(show).replace("</", "<\\/"))
    (OUT / "sort_replies.html").write_text(page, encoding="utf-8")
    first = {(x["pair"], x["arm"]): x["n"] for x in L if not x.get("repeat")}
    print("screens", len(L), "repeats", sum(bool(x.get("repeat")) for x in L), "smallest repeat distance", min(x["n"] - first[x["pair"], x["arm"]] for x in L if x.get("repeat")), "longest reply", max(len(b) for _, b in show), "empty", sum(b.startswith("(The reply was") for _, b in show))

def make2(done=100, total=100, reps=15):
    """The grader stops at 200. Pick the most useful 100 left from the key alone, never from the grades."""
    L = json.loads((OUT / "KEY_do_not_open.json").read_text()); g = random.Random(20261228); dis = lambda x: x["kind"][0] != x["kind"][1]
    old = json.loads((OUT / "sort_replies.html").read_text(encoding="utf-8").split("const D=")[1].split(";const K='sort")[0].replace("<\\/", "</"))
    seen = {(x["pair"], x["arm"]) for x in L[:done]}; first = [x for x in L if not x.get("repeat")]
    left = [x for x in first if dis(x) and (x["pair"], x["arm"]) not in seen]
    half = [x for x in left if (x["pair"], {"right": "swapped", "swapped": "right"}[x["arm"]]) in seen]; room = total - reps - len(half); assert room >= 0
    rest = collections.defaultdict(list)
    for x in left:
        if x not in half: rest[x["fam"], tuple(x["kind"])].append(x["pair"])
    have = collections.Counter((x["fam"], tuple(x["kind"])) for x in half)
    for p in {x["pair"] for x in first if dis(x)}:
        if (p, "right") in seen and (p, "swapped") in seen: x = next(y for y in first if y["pair"] == p); have[x["fam"], tuple(x["kind"])] += 1
    rest = {c: g.sample(sorted(set(v)), len(set(v))) for c, v in rest.items()}; new = []
    while room - 2 * len(new) >= 2 and any(rest.values()):  # always fill the group furthest from its planned size
        c = min((c for c in rest if rest[c]), key=lambda c: (have[c] / KINDS[c[1]], c)); new.append(rest[c].pop()); have[c] += 1
    body = half + [x for x in first if x["pair"] in set(new)]; spare = total - reps - len(body)
    pool = [x for x in L[:done] if not x.get("repeat")]; rep = [dict(x, repeat=True) for x in g.sample(pool, reps + spare)]
    M = body + rep; g.shuffle(M)
    for _ in range(50000):
        bad = [i for i in range(len(M)) if any(M[j]["q"] == M[i]["q"] for j in range(max(0, i - 8), i))]
        if not bad: break
        i, j = bad[0], g.randrange(len(M)); M[i], M[j] = M[j], M[i]
    assert not bad and len(M) == total; key = [dict(x, n=i, was=x["n"]) for i, x in enumerate(M)]
    (OUT / "KEY2_do_not_open.json").write_text(json.dumps(key)); page = (OUT / "page.html").read_text().replace("/*DATA*/[]", json.dumps([old[x["was"]] for x in key]).replace("</", "<\\/"))
    page = page.replace("There are 300.", "There are 100 in this last part.").replace("All 300 are", "All 100 are").replace("sort-replies-v1", "sort-replies-part2").replace("'grades.json'", "'grades_part2.json'").replace("Saved grades.json", "Saved grades_part2.json")
    (OUT / "sort_replies_part2.html").write_text(page, encoding="utf-8")
    print("half pairs finished", len(half), "| new pairs", len(new), "| repeats", len(rep), "| full disagreement pairs after", sum(have.values()), {f"{a} {b}": n for (a, b), n in sorted(have.items())})

