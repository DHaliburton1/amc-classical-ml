"""Stage 03 - hyperparameter tuning with stratified K-fold CV on TRAINING data only (4.8).

For each model: random search over its space (amc/models.py) on a stratified
subsample of the training set, stopped by a per-model time budget. Results are
appended to a CSV after every candidate, so the stage is resumable.
"""
from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import learning_curve

from .. import plots as P
from ..data import cv_splits, stratified_subsample
from ..models import MODEL_NAMES, SPECS, describe_space, make_pipeline
from ..search import best_params, expand_params, random_search
from ..store import get_matrix
from ..utils import LOG, load_json, n_jobs, results_dir, save_json

STAGE = "03_tune"


def _param_plots(df: pd.DataFrame, key: str, path):
    d = expand_params(df)
    params = [c for c in d.columns if c not in ("cand_id", "mean_acc", "std_acc", "fit_s",
                                                "pred_s", "wall_s") and not c.startswith("fold")]
    if not params:
        return
    npan = len(params) + 1
    ncol = min(npan, 3)
    nrow = int(np.ceil(npan / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.9 * nrow), sharey=True,
                             squeeze=False)
    axes = axes.ravel()
    for ax in axes[npan:]:
        ax.axis("off")
    axes = axes[:npan]
    for ax, p in zip(axes, params):
        v = d[p]
        if pd.api.types.is_numeric_dtype(v) and v.notna().all():
            ax.scatter(v, d["mean_acc"], s=14, color=P.model_color(key))
            if v.min() > 0 and v.max() / max(v.min(), 1e-12) > 50:
                ax.set_xscale("log")
        else:
            cats = v.map(lambda q: "None" if q is None or (isinstance(q, float) and np.isnan(q))
                         else str(q)).astype(object)
            levels = sorted(cats.unique(), key=lambda s: (len(s), s))
            xpos = cats.map({c: i for i, c in enumerate(levels)})
            jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(xpos))
            ax.scatter(xpos + jitter, d["mean_acc"], s=14, color=P.model_color(key))
            ax.set_xticks(range(len(levels)), levels, rotation=45, ha="right")
            ax.set_xlim(-0.6, len(levels) - 0.4)
        ax.set_xlabel(p)
    for i in range(0, npan, ncol):
        axes[i].set_ylabel("Mean CV accuracy")
    ax = axes[-1]
    ax.scatter(d["fit_s"], d["mean_acc"], s=14, color=P.model_color(key))
    ax.set_xlabel("Fit time per fold (s)")
    fig.suptitle(f"{MODEL_NAMES[key]}: CV accuracy across the random search", fontweight="bold")
    fig.tight_layout()
    P.save(fig, path, d)


def run(cfg: dict, ctx: dict) -> dict:
    ds, tr = ctx["ds"], ctx["train_idx"]
    tc = cfg["tune"]
    out = results_dir(cfg, STAGE)
    nj = n_jobs(cfg)
    X, names, use_pca = get_matrix(cfg, ds, tc["feature_set"])
    strat = ds.strat
    LOG.info("Tuning on feature set %s (%d features, PCA=%s), n_jobs=%d",
             tc["feature_set"], X.shape[1], use_pca, nj)

    best_path = out / "best_params.json"
    best_all = load_json(best_path) if best_path.exists() else {}
    rows = []
    for key in tc["models"]:
        mdir = results_dir(cfg, f"{STAGE}/{key}")
        sub = stratified_subsample(tr, strat, tc["tune_subsample"].get(key), cfg["seed"])
        folds = cv_splits(strat[sub], cfg["split"]["cv_folds"], cfg["seed"])
        pipe = make_pipeline(key, cfg["seed"], nj, pca=use_pca, cfg_models=cfg.get("models"))
        budget = float(tc["budget_hours"].get(key, 1.0)) * 3600
        LOG.info("[%s] tuning on %d training records, %d folds, budget %.2f h",
                 key, len(sub), len(folds), budget / 3600)
        t0 = time.perf_counter()
        df = random_search(key, pipe, X[sub], ds.y[sub], folds, mdir / "search.csv",
                           budget, tc["max_iter"].get(key, 30), tc.get("min_iter", 5),
                           cfg["seed"], nj)
        params, row = best_params(df)
        best_all[key] = {"params": params, "cv_mean_acc": float(row["mean_acc"]),
                         "cv_std_acc": float(row["std_acc"]), "n_candidates": int(len(df)),
                         "tune_records": int(len(sub)), "folds": len(folds),
                         "search_time_s": float(df["wall_s"].sum()),
                         "space": describe_space(key)}
        save_json(best_all, best_path)
        LOG.info("[%s] best CV acc %.4f +- %.4f with %s", key, row["mean_acc"], row["std_acc"],
                 params)
        _param_plots(df, key, mdir / "search_params")

        # learning curve with the best parameters (same subsample, 3-fold)
        lc_path = mdir / "learning_curve.csv"
        if tc.get("learning_curve", True) and not lc_path.exists():
            est = pipe.set_params(**params)
            multi = SPECS[key].multithreaded
            sizes, tr_s, va_s = learning_curve(
                est, X[sub], ds.y[sub], cv=cv_splits(strat[sub], 3, cfg["seed"]),
                train_sizes=tc.get("learning_curve_sizes", [0.1, 0.25, 0.5, 0.75, 1.0]),
                n_jobs=1 if multi else nj, shuffle=True, random_state=cfg["seed"])
            lc = pd.DataFrame({"train_size": sizes,
                               "train_mean": tr_s.mean(1), "train_std": tr_s.std(1),
                               "val_mean": va_s.mean(1), "val_std": va_s.std(1)})
            lc.to_csv(lc_path, index=False)
            fig, ax = plt.subplots(figsize=(5.2, 3.6))
            for col, c, lab in (("train", P.CATEGORICAL[0], "training"),
                                ("val", P.CATEGORICAL[1], "validation")):
                ax.plot(lc.train_size, lc[f"{col}_mean"], marker="o", color=c, label=lab)
                ax.fill_between(lc.train_size, lc[f"{col}_mean"] - lc[f"{col}_std"],
                                lc[f"{col}_mean"] + lc[f"{col}_std"], color=c, alpha=0.15, lw=0)
            ax.set_xlabel("Training records")
            ax.set_ylabel("Accuracy (all SNR)")
            ax.set_title(f"{MODEL_NAMES[key]}: learning curve (best params)")
            ax.legend()
            P.save(fig, mdir / "learning_curve")
        rows.append({"model": key, "name": MODEL_NAMES[key], "cv_mean_acc": row["mean_acc"],
                     "cv_std_acc": row["std_acc"], "n_candidates": len(df),
                     "tune_records": len(sub), "search_time_h": df["wall_s"].sum() / 3600,
                     "elapsed_h": (time.perf_counter() - t0) / 3600,
                     "best_params": json.dumps(params)})

    summ = pd.DataFrame(rows).set_index("model")
    summ.to_csv(out / "cv_summary.csv")
    P.bar_h(summ["cv_mean_acc"].rename(index=MODEL_NAMES), "Best mean CV accuracy (all SNR)",
            out / "cv_best_by_model", err=summ["cv_std_acc"].rename(index=MODEL_NAMES),
            xlabel="Accuracy (mean ± std over folds)", xlim=(0, 1))
    return {"best": {k: v["cv_mean_acc"] for k, v in best_all.items()}}
