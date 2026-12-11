"""Extra experiments added after the draft (same data, models and seeds as final_exp.py).
usage: python extra_exp.py <match_csv> <champion_json> <outdir> [clusteronly|misfits]

(a) shuffled-label reference on the lane-adjusted play stats
(b) design-only inputs (champion.json base stats), and design + play
(c) agreement of the clusters with each champion's main lane, next to agreement with class
"""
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

# ---------- data (identical to final_exp.py) ----------
df = pd.read_csv(csv_path)
champs = json.load(open(json_path, encoding="utf-8"))["data"]
key2 = {int(v["key"]): v for v in champs.values()}
mins = df.duration / 60.0
f = pd.DataFrame({"champion_id": df.champion_id, "pos": df.position})
for c in ["kills","deaths","assists","damage_taken","vision_score"]: f[c+"_pm"] = df[c]/mins
for c in ["kda_ratio","kill_participation","gold_per_min","damage_per_min","damage_champ_per_min"]: f[c] = df[c]
play = [c for c in f.columns if c not in ("champion_id","pos")]
adj = f[["champion_id"]].copy()
lane_mean = f.groupby("pos")[play].transform("mean")
for c in play: adj[c] = f[c] / lane_mean[c]
n_games = f.groupby("champion_id").size()
keep = n_games[n_games >= 100].index
def avg(frame, cols): return frame.groupby("champion_id")[cols].mean().loc[keep].to_numpy(float)
lane_share = pd.crosstab(f.champion_id, f.pos, normalize="index").loc[keep]
main_lane = lane_share.idxmax(axis=1).to_numpy()

# design-only: base stats from champion.json (fixed per champion; no game data, no `info` ratings, no resource type)
design = pd.DataFrame([key2[i]["stats"] for i in keep], index=keep).astype(float)
const = [c for c in design.columns if design[c].nunique() == 1]
design = design.drop(columns=const)
print("design stats used:", list(design.columns), "| dropped constant:", const)

fin = [c for c in df.columns if c.startswith("final_")]
for c in fin: f[c] = df[c]
X = {"play": avg(f, play), "play_laneadj": avg(adj, play), "all23": avg(f, play + fin),
     "design": design.to_numpy(float)}
X["design_play"] = np.hstack([X["design"], X["play"]])
tags = [key2[i]["tags"] for i in keep]; y = np.array([t[0] for t in tags])
classes = sorted(set(y)); N = len(y)
print("N", N, {c: int((y==c).sum()) for c in classes}, "| main lane:", pd.Series(main_lane).value_counts().to_dict())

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
rng = np.random.default_rng(12345)
def boot(v):
    b = np.array([v[rng.integers(0, N, N)].mean() for _ in range(N_BOOT)])
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

if len(sys.argv) > 4 and sys.argv[4] == "misfits":
    # per-champion out-of-fold predictions of ridge on the 10 play stats (same seeds as final_exp.py)
    P = np.array(Parallel(n_jobs=-1)(delayed(cv_pred)(X["play"], y, s, "logit") for s in range(N_SEEDS)), dtype=object)
    print("ridge play accuracy (should be 0.744):", round(float((P == y[None, :]).mean()), 3))
    names = [key2[i]["name"] for i in keep]
    rows = []
    for i in range(N):
        vc = pd.Series(P[:, i]).value_counts()
        rows.append(dict(champion=names[i], riot_tags="/".join(tags[i]), correct_frac=float((P[:, i] == y[i]).mean()),
                         top_prediction=vc.index[0], top_pred_frac=float(vc.iloc[0] / N_SEEDS),
                         pred_in_tags=vc.index[0] in tags[i], main_lane=main_lane[i],
                         main_lane_share=float(lane_share.iloc[i].max()), games=int(n_games.loc[keep[i]])))
    out = pd.DataFrame(rows).sort_values(["correct_frac", "top_pred_frac"], ascending=[True, False])
    out.to_csv(os.path.join(outdir, "misfits_ridge_play.csv"), index=False)
    print(out.head(25).to_string(index=False)); sys.exit()
CLUSTER_ONLY = len(sys.argv) > 4 and sys.argv[4] == "clusteronly"
res, preds = {}, {}
# ---------- (b) design-only and design + play (play rerun so paired differences use identical folds) ----------
for xs in ([] if CLUSTER_ONLY else ["play", "design", "design_play"]):
    for kind in ["knn", "logit"]:
        P = np.array(Parallel(n_jobs=-1)(delayed(cv_pred)(X[xs], y, s, kind) for s in range(N_SEEDS)), dtype=object)
        preds[(xs, kind)] = P
        r = {}
        for nm, ok in [("primary", (P == y[None, :]).astype(float)),
                       ("either", np.array([[P[s, i] in tags[i] for i in range(N)] for s in range(N_SEEDS)], float))]:
            lo, hi = boot(ok.mean(0))
            r[nm] = dict(acc=float(ok.mean(1).mean()), lo=lo, hi=hi, seed_sd=float(ok.mean(1).std(ddof=1)))
        res[f"{xs}|{kind}"] = r
        print(xs, kind, {k: (round(v["acc"], 3), round(v["lo"], 3), round(v["hi"], 3)) for k, v in r.items()}, flush=True)
def pc(xs, kind): return (preds[(xs, kind)] == y[None, :]).astype(float).mean(0)
for kind in ([] if CLUSTER_ONLY else ["knn", "logit"]):
    for a, b in [("design_play", "design"), ("play", "design"), ("design_play", "play")]:
        d = pc(a, kind) - pc(b, kind); lo, hi = boot(d)
        res[f"diff|{a}-{b}|{kind}"] = dict(d=float(d.mean()), lo=lo, hi=hi)
        print("diff", kind, a, "-", b, round(d.mean(), 3), (round(lo, 3), round(hi, 3)), flush=True)

# ---------- (a) shuffled-label reference on lane-adjusted play stats (same protocol as final_exp.py) ----------
def shuf(i, xs, kind):
    ys = np.random.default_rng(777+i).permutation(y)
    return float((cv_pred(X[xs], ys, 500+i, kind) == ys).mean())
for xs in ([] if CLUSTER_ONLY else ["play_laneadj", "design"]):
    for kind in ["knn", "logit"]:
        a = np.array(Parallel(n_jobs=-1)(delayed(shuf)(i, xs, kind) for i in range(N_SHUF)))
        res[f"shuffled|{xs}|{kind}"] = dict(mean=float(a.mean()), p95=float(np.percentile(a, 95)), max=float(a.max()), n=N_SHUF)
        print("shuffled", xs, kind, res[f"shuffled|{xs}|{kind}"], flush=True)
if not CLUSTER_ONLY: json.dump(res, open(os.path.join(outdir, "extra_supervised.json"), "w"), indent=2)

# ---------- (c) clusters vs main lane, and vs class (same clustering as final_exp.py) ----------
rng = np.random.default_rng(54321)   # own seed, so clusteronly mode gives the same intervals
def ari_block(ref, lab):
    bs = [adjusted_rand_score(ref[ix], lab[ix]) for ix in (rng.integers(0, N, N) for _ in range(2000))]
    perm = [adjusted_rand_score(rng.permutation(ref), lab) for _ in range(N_PERM)]
    return dict(ari=float(adjusted_rand_score(ref, lab)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                shuf_p95=float(np.percentile(perm, 95)))
cl = {"class_vs_main_lane_ari": float(adjusted_rand_score(y, main_lane))}
print("ARI(class, main lane) =", round(cl["class_vs_main_lane_ari"], 3))
def maj_acc(lab):
    m = {c: pd.Series(y[lab == c]).value_counts().idxmax() for c in np.unique(lab)}
    return float(np.mean([m[c] == t for c, t in zip(lab, y)]))
for xs in ["play", "play_laneadj", "design", "all23"]:
    Z = StandardScaler().fit_transform(X[xs]); T = PCA(n_components=0.9, svd_solver="full").fit_transform(Z)
    sil = {k: silhouette_score(T, KMeans(k, n_init=20, random_state=0).fit_predict(T)) for k in range(2, 11)}
    kbest = max(sil, key=sil.get)
    cfg = {f"kmeans_k{kbest}(silhouette)": KMeans(kbest, n_init=20, random_state=0).fit_predict(T),
           "kmeans_k5": KMeans(5, n_init=20, random_state=0).fit_predict(T),
           "kmeans_k6": KMeans(6, n_init=20, random_state=0).fit_predict(T),
           "ward_k6": AgglomerativeClustering(6, linkage="ward").fit_predict(T)}
    for nm, lab in cfg.items():
        cl[f"{xs}|{nm}"] = {"vs_class": ari_block(y, lab), "vs_lane": ari_block(main_lane, lab), "maj_acc": maj_acc(lab)}
        print(xs, nm, "class", round(cl[f"{xs}|{nm}"]["vs_class"]["ari"], 3), "lane", round(cl[f"{xs}|{nm}"]["vs_lane"]["ari"], 3), "maj", round(cl[f"{xs}|{nm}"]["maj_acc"], 3), flush=True)
        if xs == "play" and nm == "kmeans_k6":
            print(pd.crosstab(lab, main_lane)); print(pd.crosstab(lab, y))
json.dump(cl, open(os.path.join(outdir, "extra_clustering.json"), "w"), indent=2)
print("done")
