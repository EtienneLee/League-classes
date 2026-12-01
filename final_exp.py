"""Final experiments. usage: python3 -I final_exp.py <match_csv> <champion_json> <outdir>"""
import sys, json, os, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
warnings.filterwarnings("ignore")
csv_path, json_path, outdir = sys.argv[1:4]
os.makedirs(outdir, exist_ok=True)
N_SEEDS, N_SHUF, N_BOOT, N_PERM = 10, 100, 5000, 1000
df = pd.read_csv(csv_path)
champs = json.load(open(json_path, encoding="utf-8"))["data"]
key2 = {int(v["key"]): v for v in champs.values()}
mins = df.duration / 60.0
f = pd.DataFrame({"champion_id": df.champion_id, "pos": df.position})
for c in ["kills","deaths","assists","damage_taken","vision_score"]: f[c+"_pm"] = df[c]/mins
for c in ["kda_ratio","kill_participation","gold_per_min","damage_per_min","damage_champ_per_min"]: f[c] = df[c]
play = [c for c in f.columns if c not in ("champion_id","pos")]
fin = [c for c in df.columns if c.startswith("final_")]
for c in fin: f[c] = df[c]
print("positions:", f.pos.value_counts().to_dict())
# lane-adjusted play stats: divide each game's stat by the mean of that stat in the same lane (all games)
adj = f[["champion_id"]].copy()
lane_mean = f.groupby("pos")[play].transform("mean")
for c in play: adj[c] = f[c] / lane_mean[c]
n_games = f.groupby("champion_id").size()
keep = n_games[n_games >= 100].index
def avg(frame, cols): return frame.groupby("champion_id")[cols].mean().loc[keep].to_numpy(float)
lane_share = pd.crosstab(f.champion_id, f.pos, normalize="index").loc[keep]
X = {"play": avg(f, play), "play_laneadj": avg(adj, play), "lane_only": lane_share.to_numpy(float),
     "all23": avg(f, play + fin)}
tags = [key2[i]["tags"] for i in keep]; y = np.array([t[0] for t in tags]); names = [key2[i]["name"] for i in keep]
classes = sorted(set(y)); N = len(y)
print("N", N, {c: int((y==c).sum()) for c in classes})

def make(kind, seed):
    inner = StratifiedKFold(5, shuffle=True, random_state=seed + 1000)
    if kind == "knn":
        p = Pipeline([("s", StandardScaler()), ("m", KNeighborsClassifier())])
        return GridSearchCV(p, {"m__n_neighbors": [1,3,5,7,9,11,15,21]}, cv=inner)
    p = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(penalty="l2", max_iter=5000))])
    return GridSearchCV(p, {"m__C": list(np.logspace(-3, 2, 11))}, cv=inner)
def cv_pred(Xm, ym, seed, kind):
    pred = np.empty(len(ym), dtype=object)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xm, ym):
        pred[te] = make(kind, seed).fit(Xm[tr], ym[tr]).predict(Xm[te])
    return pred
def boot_ci(per_champ, rng):
    b = np.array([per_champ[rng.integers(0, N, N)].mean() for _ in range(N_BOOT)])
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
res, preds = {}, {}
rng = np.random.default_rng(12345)
for xs in ["play", "play_laneadj", "lane_only", "all23"]:
    for kind in ["knn", "logit"]:
        P = Parallel(n_jobs=-1)(delayed(cv_pred)(X[xs], y, s, kind) for s in range(N_SEEDS))
        P = np.array(P, dtype=object); preds[(xs, kind)] = P
        ok1 = (P == y[None, :]).astype(float)
        ok2 = np.array([[P[s, i] in tags[i] for i in range(N)] for s in range(N_SEEDS)], float)
        r = {}
        for nm, ok in [("primary", ok1), ("either", ok2)]:
            pc = ok.mean(0); lo, hi = boot_ci(pc, rng)
            r[nm] = dict(acc=float(ok.mean(1).mean()), lo=lo, hi=hi, seed_sd=float(ok.mean(1).std(ddof=1)))
        res[f"{xs}|{kind}"] = r
        print(xs, kind, {k: round(v["acc"], 3) for k, v in r.items()}, flush=True)
# paired differences (primary): logit play vs logit lane_only, logit play_laneadj vs logit play
def pcorrect(xs, kind): return (preds[(xs, kind)] == y[None, :]).astype(float).mean(0)
for a, b in [(("play","logit"),("lane_only","logit")), (("play_laneadj","logit"),("play","logit")), (("play","knn"),("lane_only","knn"))]:
    d = pcorrect(*a) - pcorrect(*b); bb = np.array([d[rng.integers(0,N,N)].mean() for _ in range(N_BOOT)])
    res[f"diff|{a[0]}-{b[0]}|{a[1]}"] = dict(d=float(d.mean()), lo=float(np.percentile(bb,2.5)), hi=float(np.percentile(bb,97.5)))
    print("diff", a, "-", b, res[f"diff|{a[0]}-{b[0]}|{a[1]}"], flush=True)
# floor
cnt = pd.Series(y).value_counts(); res["floor"] = float(cnt.max()/N)
# confusion matrix (logit, play), counts averaged over seeds
P = preds[("play","logit")]
cm = np.zeros((len(classes), len(classes)))
for s in range(N_SEEDS):
    for t, p in zip(y, P[s]): cm[classes.index(t), classes.index(p)] += 1
cm /= N_SEEDS; res["confusion_logit_play"] = {"classes": classes, "matrix": cm.tolist()}
# shuffled-label reference, 100 shuffles, play stats (headline), mean acc
def shuf(i, kind):
    ys = np.random.default_rng(777+i).permutation(y)
    return float((cv_pred(X["play"], ys, 500+i, kind) == ys).mean())
for kind in ["knn", "logit"]:
    a = np.array(Parallel(n_jobs=-1)(delayed(shuf)(i, kind) for i in range(N_SHUF)))
    res[f"shuffled_{kind}"] = dict(mean=float(a.mean()), p95=float(np.percentile(a,95)), max=float(a.max()), n=N_SHUF,
                                   p_ge_real=float(((a >= res[f"play|{kind}"]["primary"]["acc"]).sum()+1)/(N_SHUF+1)))
    print("shuffled", kind, res[f"shuffled_{kind}"], flush=True)
json.dump(res, open(os.path.join(outdir, "supervised.json"), "w"), indent=2)

# ---------- clustering ----------
def maj_map(lab, yy):
    m = {c: pd.Series(yy[lab == c]).value_counts().idxmax() for c in np.unique(lab)}
    return np.array([m[c] for c in lab])
cl = {}
for xs in ["play", "play_laneadj", "all23"]:
    Z = StandardScaler().fit_transform(X[xs]); pca = PCA(n_components=0.9, svd_solver="full").fit(Z); T = pca.transform(Z)
    sil = {k: silhouette_score(T, KMeans(k, n_init=20, random_state=0).fit_predict(T)) for k in range(2, 11)}
    kbest = max(sil, key=sil.get)
    cfg = {f"kmeans_k{kbest}(silhouette)": KMeans(kbest, n_init=20, random_state=0).fit_predict(T),
           "kmeans_k6": KMeans(6, n_init=20, random_state=0).fit_predict(T),
           "ward_k6": AgglomerativeClustering(6, linkage="ward").fit_predict(T)}
    for nm, lab in cfg.items():
        ari = adjusted_rand_score(y, lab); acc = float((maj_map(lab, y) == y).mean())
        accE = float(np.mean([maj_map(lab, y)[i] in tags[i] for i in range(N)]))
        bs = [adjusted_rand_score(y[ix], lab[ix]) for ix in (rng.integers(0, N, N) for _ in range(2000))]
        perm = [adjusted_rand_score(rng.permutation(y), lab) for _ in range(N_PERM)]
        pacc = [float((maj_map(lab, yp) == yp).mean()) for yp in (rng.permutation(y) for _ in range(N_PERM))]
        cl[f"{xs}|{nm}"] = dict(n_clusters=int(len(np.unique(lab))), ari=ari, ari_lo=float(np.percentile(bs,2.5)), ari_hi=float(np.percentile(bs,97.5)),
            shuf_ari_mean=float(np.mean(perm)), shuf_ari_p95=float(np.percentile(perm,95)),
            maj_acc=acc, maj_acc_either=accE, shuf_acc_mean=float(np.mean(pacc)), shuf_acc_p95=float(np.percentile(pacc,95)))
        print(xs, nm, {k: (round(v,3) if isinstance(v,float) else v) for k,v in cl[f"{xs}|{nm}"].items()}, flush=True)
    cl[f"{xs}|silhouette"] = {str(k): float(v) for k, v in sil.items()}; cl[f"{xs}|pca_components"] = int(pca.n_components_)
    if xs == "play": np.save(os.path.join(outdir, "pca2.npy"), T[:, :2]); pd.DataFrame({"champion":names,"class":y,"kmeans6":cfg["kmeans_k6"]}).to_csv(os.path.join(outdir,"clusters_play.csv"),index=False)
json.dump(cl, open(os.path.join(outdir, "clustering.json"), "w"), indent=2)
print("done")
