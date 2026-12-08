"""Stage 05 - feature ablation with the classifier held fixed (4.6, Objective 2: raw vs processed).

The classifier and its hyperparameters are fixed (tuned on F4 in stage 03); only the
feature set changes. Each set gets K-fold CV on training data plus one test score.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import plots as P
from ..data import cv_splits, stratified_subsample
from ..features import FEATURE_SETS
from ..models import MODEL_NAMES, SPECS, make_pipeline
from ..search import fit_score
from ..store import get_matrix
from ..utils import LOG, load_json, n_jobs, results_dir, save_json
from joblib import Parallel, delayed

STAGE = "05_ablation"

PANELS = {
    "cumulative": (["F0_raw", "F1", "F2", "F3", "F4"],
                   "Adding feature groups (F0 raw → F4 all engineered)"),
    "raw_vs_engineered": (["F0_raw", "F0_raw_pca", "F0_polar", "F4", "F4_plus_raw"],
                          "Raw sample representations vs engineered features"),
    "leave_one_out": (["F4", "F4_no_amp", "F4_no_phase", "F4_no_cum", "F3"],
                      "Removing one group from F4 (F3 = F4 without spectral)"),
    "single_group": (["F1", "only_phase", "only_cum", "only_spec", "F4"],
                     "Each feature group on its own (F1 = amplitude only)"),
}


def run(cfg: dict, ctx: dict) -> dict:
    ds, tr, te = ctx["ds"], ctx["train_idx"], ctx["test_idx"]
    ac = cfg["ablation"]
    key = ac["model"]
    out = results_dir(cfg, STAGE)
    nj = n_jobs(cfg)
    best = load_json(results_dir(cfg, "03_tune") / "best_params.json")
    params = best[key]["params"] if key in best else {}
    sub = stratified_subsample(tr, ds.strat, ac.get("cv_subsample"), cfg["seed"])
    folds = cv_splits(ds.strat[sub], ac.get("cv_folds", 3), cfg["seed"])
    fit_idx = stratified_subsample(tr, ds.strat, ac.get("final_train_subsample"), cfg["seed"])
    snrs, yte, ste = ds.snrs, ds.y[te], ds.snr[te]
    LOG.info("Ablation with %s %s: CV on %d records (%d folds), final fit on %d",
             key, params, len(sub), len(folds), len(fit_idx))

    sets = [s for s in ac["feature_sets"] if s in FEATURE_SETS]
    for s in sets:
        f = out / "sets" / f"{s}.json"
        if f.exists():
            continue
        X, names, pca = get_matrix(cfg, ds, s)
        pipe = make_pipeline(key, cfg["seed"], nj, pca=pca, cfg_models=cfg.get("models"))
        pipe.set_params(**params)
        t0 = time.perf_counter()
        if SPECS[key].multithreaded:
            cv = [fit_score(pipe, {}, X[sub], ds.y[sub], a, b) for a, b in folds]
        else:
            cv = Parallel(n_jobs=min(nj, len(folds)))(
                delayed(fit_score)(pipe, {}, X[sub], ds.y[sub], a, b) for a, b in folds)
        cv_acc = [c[0] for c in cv]
        pipe.fit(X[fit_idx], ds.y[fit_idx])
        p = pipe.predict(X[te])
        n_comp = int(pipe.named_steps["pca"].n_components_) if pca else X.shape[1]
        res = {"set": s, "desc": FEATURE_SETS[s]["desc"], "n_features": int(X.shape[1]),
               "n_model_inputs": n_comp,
               "cv_mean_acc": float(np.mean(cv_acc)), "cv_std_acc": float(np.std(cv_acc)),
               "test_acc": float(np.mean(p == yte)),
               "test_acc_snr_ge0": float(np.mean(p[ste >= 0] == yte[ste >= 0])),
               "test_acc_by_snr": {int(v): float(np.mean(p[ste == v] == yte[ste == v]))
                                   for v in snrs},
               "elapsed_s": time.perf_counter() - t0}
        save_json(res, f)
        LOG.info("[ablation] %-12s %3d feats | CV %.4f ± %.4f | test %.4f | %.0f s", s,
                 X.shape[1], res["cv_mean_acc"], res["cv_std_acc"], res["test_acc"],
                 res["elapsed_s"])

    R = {s: load_json(out / "sets" / f"{s}.json") for s in sets}
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "test_acc_by_snr"}
                          for r in R.values()]).set_index("set")
    table.to_csv(out / "ablation_summary.csv")
    P.bar_h(table["cv_mean_acc"], f"Feature sets with {MODEL_NAMES[key]} fixed: CV accuracy",
            out / "ablation_cv_bar", err=table["cv_std_acc"],
            xlabel="Mean CV accuracy (± std), all SNR", xlim=(0, 1))
    curve = {s: np.array([R[s]["test_acc_by_snr"][str(v)] for v in snrs]) for s in sets}
    for panel, (members, title) in PANELS.items():
        mem = [m for m in members if m in curve]
        if len(mem) >= 2:
            P.lines_vs_snr({m: curve[m] for m in mem}, snrs, title, out / f"acc_vs_snr_{panel}")
    if "F4" in curve:
        others = [s for s in sets if s != "F4"]
        delta = np.array([curve[s] - curve["F4"] for s in others])
        lim = float(np.nanmax(np.abs(delta))) if delta.size else 0.1
        P.heatmap(delta, others, snrs, "Test accuracy minus F4 accuracy, per SNR",
                  out / "delta_vs_F4", cmap=P.DIV, vmin=-lim, vmax=lim, fmt=None,
                  xlabel="SNR (dB)", cbar_label="Δ accuracy")
    return {"sets": len(sets)}
