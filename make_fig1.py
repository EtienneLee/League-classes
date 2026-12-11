"""Figure 1: accuracy by input set. usage: python make_fig1.py <outdir with supervised.json and extra_supervised.json> <out.png>"""
import sys, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d, out = sys.argv[1], sys.argv[2]
s = json.load(open(os.path.join(d, "supervised.json"), encoding="utf-8"))
e = json.load(open(os.path.join(d, "extra_supervised.json"), encoding="utf-8"))
r = {**s, **e}
groups = [("lane_only", "Lane shares\nonly"), ("play_laneadj", "Lane-adjusted\nplay stats"), ("design", "Base stats\nonly"),
          ("play", "10 play\nstats"), ("design_play", "Base stats\n+ play"), ("all23", "All 23\nstats")]
BLUE, ORANGE, GREY, INK2, GRID = "#2a78d6", "#eb6834", "#8a8a8a", "#52514e", "#e6e5e1"
fig, ax = plt.subplots(figsize=(9, 4.4), dpi=200)
w = 0.36
ax.axhspan(s["shuffled_knn"]["mean"], s["shuffled_logit"]["p95"], color="#d9d8d3", alpha=0.6, zorder=1, lw=0,
           label="Shuffled-label reference (play stats)")
ax.bar(0, s["floor"], width=w * 2, color=GREY, zorder=3)
ax.text(0, s["floor"] + 0.015, f"{s['floor']:.2f}", ha="center", fontsize=8)
for gi, (key, _) in enumerate(groups, start=1):
    for j, (kind, col, lab) in enumerate([("knn", BLUE, "kNN"), ("logit", ORANGE, "Ridge logistic")]):
        v = r[f"{key}|{kind}"]["primary"]; x = gi + (j - 0.5) * w
        ax.bar(x, v["acc"], width=w, color=col, zorder=3, label=lab if gi == 1 else None)
        ax.errorbar(x, v["acc"], yerr=[[v["acc"] - v["lo"]], [v["hi"] - v["acc"]]], fmt="none", ecolor="black", capsize=3, lw=1, zorder=4)
        ax.text(x, v["hi"] + 0.012, f"{v['acc']:.2f}", ha="center", fontsize=7.5)
ax.set_xticks(range(len(groups) + 1)); ax.set_xticklabels(["Largest-class\nguess"] + [g[1] for g in groups], fontsize=8)
ax.set_ylim(0, 1); ax.set_ylabel("Accuracy on held-out champions\n(Riot primary class)", fontsize=9)
ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper left")
plt.tight_layout(); plt.savefig(out); print("saved", out)
