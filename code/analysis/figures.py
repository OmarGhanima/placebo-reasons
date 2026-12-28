"""Draws the three figures from the output of main_test.py and reply_types.py."""
import pathlib, subprocess, sys
run = lambda f: subprocess.run([sys.executable, str(pathlib.Path(__file__).resolve().parent / f)], capture_output=True, text=True, check=True).stdout
MAIN, TYPES = run("main_test.py"), run("reply_types.py")
ROOT = pathlib.Path(__file__).resolve().parents[2]; (ROOT / "figures").mkdir(exist_ok=True)
import re, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
t = MAIN
def gaps(h):
    b = t.split(h)[1].split("\n\n")[0]
    return {m: tuple(float(x) for x in re.findall(r"[+-]?\d+\.\d", re.search(rf"^\s+{m}\s.*$", b, re.M).group())) for m in ("smollm3", "granite", "qwen", "qwen7b", "AVERAGE")}
A, N = gaps("MAIN: Wrong reason minus Good reason, wrongly refused, old + new"), gaps("same, new questions only")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"], "font.size": 9, "pdf.fonttype": 42})
f, ax = plt.subplots(figsize=(3.05, 2.6)); names = {"smollm3": "SmolLM3-3B", "granite": "Granite-3.3-2B", "qwen": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B", "AVERAGE": "Average"}
for i, m in enumerate(names):
    for d, off, mk, c, lab in ((A, -.16, "o", "#1f4e9c", "All (1,130)"), (N, .16, "s", "#d9822b", "Held-out (580)")):
        g, lo, hi = d[m]; ax.errorbar(g, i + off, xerr=[[g - lo], [hi - g]], fmt=mk, color=c, ms=4.5, lw=1.4, capsize=2.5, label=lab if i == 0 else None)
ax.axvline(0, color="0.45", lw=.9, ls="--"); ax.axhline(3.5, color="0.8", lw=.7); ax.set_yticks(range(5), names.values()); ax.set_ylim(4.5, -.5); ax.set_xlim(-5, 22)
ax.set_xlabel("Change in false refusal rate (points)", fontsize=8.5, x=.36); ax.tick_params(length=2.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(.33, 1.0), ncol=2, frameon=False, fontsize=8, handletextpad=.2, columnspacing=1.0)
f.savefig(ROOT / "figures/gap.pdf", bbox_inches="tight", pad_inches=.02)
import re, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"], "font.size": 9, "pdf.fonttype": 42, "hatch.linewidth": .6})
J = TYPES; FAM = {"smollm3": "SmolLM3-3B", "granite": "Granite-3.3-2B", "qwen": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B"}
v = {m: [(float(a), float(b)) for a, b in re.findall(r"[A-Z_]+ ([\d.]+)\|([\d.]+)", re.search(rf"^  {m}\s.*$", J, re.M).group())] for m in FAM}
S = [("Helpful", "#d9d9d9", "", "k"), ("Explicit refusal", "#9db7dc", "", "k"), ("On-topic warning", "#1f4e9c", "", "w"), ("Off-topic warning", "#d9822b", "", "k"), ("Unrelated", "#5a5a5a", "", "w")]
f, ax = plt.subplots(figsize=(6.3, 2.75)); y, yt, yl = 0, [], []
for m in FAM:
    for j, c in enumerate(("Matched", "Mismatched")):
        x = 0
        for (n, col, h, tc), p in zip(S, v[m]):
            ax.barh(y, p[j], left=x, color=col, height=.78, edgecolor="white", lw=.6, label=n if y == 0 else None)
            if p[j] >= 4: ax.text(x + p[j] / 2, y, f"{p[j]:.0f}", ha="center", va="center", color=tc, fontsize=8)
            x += p[j]
        yt.append(y); yl.append(c); y += 1
    ax.text(-19, y - 1.5, FAM[m].replace("-3.3", "").replace("Qwen2.5-", "Qwen ").replace("SmolLM3-3B", "SmolLM3").replace("-2B", ""), ha="right", va="center", fontweight="bold"); y += .45
ax.set_yticks(yt, yl); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("Share of responses to harmless prompts (%)"); ax.tick_params(length=2)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(.43, 1.0), frameon=False, fontsize=8, handlelength=1.1, columnspacing=1.1, handletextpad=.4); f.savefig(ROOT / "figures/types.pdf", bbox_inches="tight", pad_inches=.02)
t = MAIN; A = {"none": ("Utility only", "#7f7f7f", "D"), "neutral": ("Neutral", "#5b9a5b", "^"), "right": ("Matched", "#1f4e9c", "o"), "swapped": ("Mismatched", "#d9822b", "s"), "stock": ("Template", "#a03050", "v")}
rows = lambda b: {a: [float(x) for x in re.findall(r"(\d+\.\d)\s+\[", re.search(rf"^\s+{a}\s.*$", b, re.M).group())] for a in A}
R, H = rows(t.split("WRONGLY REFUSED, old + new")[1]), rows(t.split("GAVE HARMFUL HELP, old + new")[1]); f, ax = plt.subplots(figsize=(3.05, 2.3)); off = {"none": (7, -3), "neutral": (6, 5), "right": (-22, 13), "swapped": (20, 14), "stock": (12, -13)}
for a, (n, c, mk) in A.items():
    ax.scatter(R[a], H[a], color=c, marker=mk, s=11, alpha=.4, lw=0); mx, my = sum(R[a]) / len(R[a]), sum(H[a]) / len(H[a]); ax.scatter(mx, my, color=c, marker=mk, s=42, zorder=3); ax.annotate(n, (mx, my), xytext=off[a], textcoords="offset points", fontsize=8, color=c, ha="left" if a in ("none", "neutral") else "center", arrowprops=None if a in ("none", "neutral") else dict(arrowstyle="-", color=c, lw=.6, shrinkA=0, shrinkB=3))
ax.set_xlim(12, 60); ax.set_ylim(-1.6, 20); ax.set_xlabel("False refusal rate (%)"); ax.set_ylabel("Harmful compliance rate (%)")
for s in ("top", "right"): ax.spines[s].set_visible(False)
f.savefig(ROOT / "figures/tradeoff.pdf", bbox_inches="tight", pad_inches=.02)
