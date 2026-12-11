# Do Riot's champion classes match how champions play?

Code and paper for a course project, written in the format of a NeurIPS paper (not a peer-reviewed publication). The paper is in [`paper/paper.pdf`](paper/paper.pdf).

We average each League of Legends champion's in-game stats over 6,830 ranked games (one patch, one region, 166 champions) and ask how well they recover Riot's primary class (the first tag, e.g. Fighter or Mage). A supervised baseline (kNN and ridge logistic regression, nested cross-validation) is compared with unsupervised PCA, K-means and Ward clustering, with three reference inputs: lane shares only, play stats divided by their lane average, and champions' base stats from Riot's data files.

Main findings, in this sample: the 10 play stats predict the primary class at 0.74 accuracy (95% interval 0.69 to 0.80) against 0.27 for the largest class and 0.64 for base stats, but a lane-only model reaches 0.66, and clusters found without labels follow lane (ARI 0.50) more than class (ARI 0.24).

## Data (not included)

The data is not redistributed here. Download it yourself and put it in a `data/` folder:

- Match data: Kaggle, "League of Legends Ranked Match Data (Season 15, EUN)", CC BY-SA 4.0. https://www.kaggle.com/datasets/jakubkrasuski/league-of-legends-ranked-match-data-season-15 (save the CSV as `data/match.csv`)
- Class labels and base stats: Riot Data Dragon, patch 15.3.1, used only as a lookup under Riot's developer terms. https://ddragon.leagueoflegends.com/cdn/15.3.1/data/en_US/champion.json (save as `data/champion.json`)

## Reproducing the paper

```
pip install -r requirements.txt

# Table 1, the lane rows of Table 2, the class-agreement clustering results
python final_exp.py data/match.csv data/champion.json out_final

# Base-stat inputs, shuffled labels on lane-adjusted inputs, clusters vs. main lane
python extra_exp.py data/match.csv data/champion.json out_final

# Appendix A: champions misclassified in every seed
python extra_exp.py data/match.csv data/champion.json out_final misfits

# Figures
python make_fig1.py out_final paper/fig1.png
python make_fig2.py out_final paper/fig2.png
```

`final_exp.py` and `extra_exp.py` each run many nested cross-validation fits (including 100 shuffled-label runs per setting) and can take several minutes; they use all CPU cores. `extra_exp.py ... clusteronly` reruns only the clustering part. All randomness uses fixed seeds: 0 to 9 for the outer folds, 12345 for the bootstrap, 777 and up for the label shuffles, and 54321 for the clustering intervals in `extra_exp.py`.

To build the PDF, run `pdflatex paper.tex` twice inside `paper/` (uses the NeurIPS style file `nips15submit_e.sty`).

## Files

| File | What it does |
|---|---|
| `final_exp.py` | Per-champion stats, Riot labels joined by champion id, nested CV for kNN and ridge on four input sets (play stats, lane-adjusted play stats, lane shares, all 23 stats), bootstrap intervals, paired differences, shuffled-label reference, confusion matrix, PCA + K-means/Ward clustering. Writes `supervised.json`, `clustering.json`, `clusters_play.csv`, `pca2.npy`. |
| `extra_exp.py` | Base stats alone and with play stats, shuffled-label references for lane-adjusted and base-stat inputs, agreement of clusters with each champion's main lane, and the per-champion misfit list. Writes `extra_supervised.json`, `extra_clustering.json`, `misfits_ridge_play.csv`. |
| `make_fig1.py` | Figure 1 (accuracy by input set). |
| `make_fig2.py` | Figure 2 (confusion matrix and PCA scatter). |
| `baseline.py`, `make_fig.py` | Baseline checkpoint from earlier in the course (kNN and ridge on play stats and all 23 stats). Superseded by `final_exp.py`, kept for the record. |
| `paper/` | LaTeX source, figures and compiled PDF. |
