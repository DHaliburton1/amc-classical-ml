"""Stage 02 - feature extraction and feature-space visualization (report 3.4, 4.1, 4.6).

Features are computed for every record (each record on its own, so no leakage).
All plots and statistics here use TRAINING records only.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from .. import plots as P
from ..store import feature_group, get_engineered
from ..utils import LOG, results_dir, save_json

STAGE = "02_features"


def _highlight_facets(Z, y, mods, title, path, rng, max_pts=4000):
    """2-D embedding as 11 small multiples: each panel colors one class over gray."""
    if len(Z) > max_pts:
        keep = rng.choice(len(Z), max_pts, replace=False)
        Z, y = Z[keep], y[keep]
    fig, axes = plt.subplots(3, 4, figsize=(11, 8), sharex=True, sharey=True)
    for i, m in enumerate(mods):
        ax = axes.flat[i]
        ax.scatter(Z[:, 0], Z[:, 1], s=2, color="#c8c8c8", linewidths=0)
        sel = y == i
        ax.scatter(Z[sel, 0], Z[sel, 1], s=3, color=P.CATEGORICAL[0], linewidths=0)
        ax.set_title(m)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(mods):]:
        ax.axis("off")
    fig.suptitle(title, fontweight="bold")
    P.save(fig, path, pd.DataFrame({"z1": Z[:, 0], "z2": Z[:, 1], "class": [mods[k] for k in y]}))


def run(cfg: dict, ctx: dict) -> dict:
    ds, tr = ctx["ds"], ctx["train_idx"]
    out = results_dir(cfg, STAGE)
    fc = cfg["features"]
    rng = np.random.default_rng(cfg["seed"])
    eng = get_engineered(cfg, ds)
    names = list(eng.columns)
    groups = {n: feature_group(n) for n in names}
    pd.DataFrame({"feature": names, "group": [groups[n] for n in names]}).to_csv(
        out / "feature_list.csv", index=False)
    LOG.info("Engineered features: %d (%s)", len(names),
             pd.Series(groups).value_counts().to_dict())

    Ftr = eng.iloc[tr].to_numpy()
    ytr, str_ = ds.y[tr], ds.snr[tr]
    mods, snrs = ds.mods, ds.snrs

    # --- class x SNR median heatmaps for key features
    key = [f for f in fc["key_features"] if f in names]
    for f in key:
        v = eng[f].to_numpy()[tr]
        mat = np.array([[np.median(v[(ytr == i) & (str_ == s)]) for s in snrs]
                        for i in range(len(mods))])
        lo, hi = np.nanpercentile(mat, [2, 98])
        P.heatmap(mat, mods, snrs, f"Median {f} by class and SNR (train)",
                  out / "feature_vs_snr" / f, vmin=lo, vmax=hi, fmt=None, xlabel="SNR (dB)",
                  cbar_label=f)

    # --- ANOVA F-score of every feature at every SNR: which features separate classes where
    F = np.zeros((len(names), len(snrs)))
    for j, s in enumerate(snrs):
        sel = str_ == s
        f_stat, _ = f_classif(Ftr[sel], ytr[sel])
        F[:, j] = np.log10(np.nan_to_num(f_stat, nan=1.0) + 1)
    order = np.argsort(-F[:, snrs.index(max(snrs))])
    P.heatmap(F[order], [names[i] for i in order], snrs,
              "Class separability per feature vs SNR: log10(1 + ANOVA F), train",
              out / "anova_f_vs_snr", vmin=0, vmax=float(F.max()), fmt=None,
              xlabel="SNR (dB)", cbar_label="log10(1+F)", figsize=(9, 0.18 * len(names) + 2))

    # --- feature correlation (train)
    corr = np.corrcoef(Ftr, rowvar=False)
    P.heatmap(corr, names, names, "Feature correlation (train, all SNR)", out / "correlation",
              cmap=P.DIV, vmin=-1, vmax=1, fmt=None, cbar_label="Pearson r",
              figsize=(0.18 * len(names) + 3, 0.18 * len(names) + 2))

    # --- box plots of key features per class at high SNR
    hi_snr = max(snrs)
    sel = str_ == hi_snr
    ncol = 3
    nrow = int(np.ceil(len(key) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.0 * nrow))
    for ax, f in zip(np.atleast_1d(axes).flat, key):
        v = eng[f].to_numpy()[tr][sel]
        ax.boxplot([v[ytr[sel] == i] for i in range(len(mods))], tick_labels=mods,
                   showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "#cce3fd", "edgecolor": P.CATEGORICAL[0]},
                   medianprops={"color": "#0e3d7e"})
        ax.tick_params(axis="x", rotation=60)
        ax.set_title(f)
    for ax in np.atleast_1d(axes).flat[len(key):]:
        ax.axis("off")
    fig.suptitle(f"Key features per class at {hi_snr} dB (train)", fontweight="bold")
    fig.tight_layout()
    P.save(fig, out / "key_features_box_high_snr")

    # --- 2-D projections at selected SNRs (fitted on train records at that SNR only)
    for s in [s for s in fc["projection_snrs"] if s in snrs]:
        m = str_ == s
        Z = StandardScaler().fit_transform(Ftr[m])
        _highlight_facets(PCA(2, random_state=cfg["seed"]).fit_transform(Z), ytr[m], mods,
                          f"PCA of engineered features at {s} dB (train)",
                          out / "projections" / f"pca_{s}dB", rng)
        _highlight_facets(LinearDiscriminantAnalysis(n_components=2).fit(Z, ytr[m]).transform(Z),
                          ytr[m], mods, f"LDA projection of engineered features at {s} dB (train)",
                          out / "projections" / f"lda_{s}dB", rng)
        if fc.get("tsne", True):
            n = min(fc.get("tsne_points", 3000), int(m.sum()))
            k = rng.choice(int(m.sum()), n, replace=False)
            Zt = TSNE(2, perplexity=30, init="pca", random_state=cfg["seed"]).fit_transform(Z[k])
            _highlight_facets(Zt, ytr[m][k], mods, f"t-SNE of engineered features at {s} dB (train)",
                              out / "projections" / f"tsne_{s}dB", rng)

    info = {"n_features": len(names), "groups": pd.Series(groups).value_counts().to_dict()}
    save_json(info, out / "summary.json")
    return info
