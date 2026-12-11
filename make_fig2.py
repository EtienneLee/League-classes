import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = sys.argv[1]
s = json.load(open(out+"/supervised.json", encoding="utf-8"))["confusion_logit_play"]
cls = s["classes"]; cm = np.array(s["matrix"]); rows = cm.sum(1, keepdims=True); pct = cm/rows
T = np.load(out+"/pca2.npy"); d = pd.read_csv(out+"/clusters_play.csv", encoding="utf-8")
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
im = ax[0].imshow(pct, cmap="Blues", vmin=0, vmax=1)
ax[0].set_xticks(range(6)); ax[0].set_xticklabels(cls, rotation=40, ha="right"); ax[0].set_yticks(range(6))
ax[0].set_yticklabels([f"{c} (n={int(round(r))})" for c, r in zip(cls, rows[:,0])], fontsize=8)
for i in range(6):
    for j in range(6): ax[0].text(j, i, f"{pct[i,j]:.2f}", ha="center", va="center", fontsize=8, color="white" if pct[i,j] > .5 else "black")
ax[0].set_xlabel("Predicted class"); ax[0].set_ylabel("Riot primary class"); ax[0].set_title("Ridge logistic, play stats\n(row-normalized, mean of 10 seeds)", fontsize=10)
cols = dict(zip(cls, ["#d62728", "#2a78d6", "#2ca02c", "#9467bd", "#eb6834", "#7f7f7f"]))
for c in cls:
    m = d["class"].values == c; ax[1].scatter(T[m,0], T[m,1], s=14, c=cols[c], label=c)
ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2"); ax[1].legend(fontsize=7, ncol=2); ax[1].set_title("Champions on first two PCs (play stats),\ncolored by Riot class", fontsize=10)
plt.tight_layout(); dest = sys.argv[2] if len(sys.argv) > 2 else "fig2.png"
plt.savefig(dest, dpi=200); print("saved", dest)
