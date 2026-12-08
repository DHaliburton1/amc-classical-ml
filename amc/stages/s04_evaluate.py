"""Stage 04 - refit tuned models on the full training set, score the TEST set once (4.4, 4.5, 4.9).

Stochastic models are refit with several seeds so test results are reported as
mean ± std. Predictions are saved so later stages and notebooks never refit.
"""
from __future__ import annotations

import gc
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from .. import plots as P
from ..data import stratified_subsample
from ..models import MODEL_NAMES, SPECS, make_pipeline
from ..store import get_matrix
from ..utils import LOG, load_json, n_jobs, results_dir, save_json

STAGE = "04_evaluate"
STOCHASTIC = {"dt", "rf", "hgb"}


def acc_by_snr(y, p, snr, snrs):
    return np.array([np.mean(p[snr == s] == y[snr == s]) for s in snrs])


def run(cfg: dict, ctx: dict) -> dict:
    ds, tr, te = ctx["ds"], ctx["train_idx"], ctx["test_idx"]
    ec = cfg["evaluate"]
    out = results_dir(cfg, STAGE)
    nj = n_jobs(cfg)
    best = load_json(results_dir(cfg, "03_tune") / "best_params.json")
    X, names, use_pca = get_matrix(cfg, ds, cfg["tune"]["feature_set"])
    mods, snrs = ds.mods, ds.snrs
    yte, ste = ds.y[te], ds.snr[te]

    models = [m for m in cfg["tune"]["models"] if m in best]
    for key in models:
        mdir = results_dir(cfg, f"{STAGE}/{key}")
        if (mdir / "metrics.json").exists():
            LOG.info("[%s] already evaluated, skipping", key)
            continue
        fit_idx = stratified_subsample(tr, ds.strat, ec["final_train_subsample"].get(key),
                                       cfg["seed"])
        seeds = ec["seeds"] if key in STOCHASTIC else ec["seeds"][:1]
        preds, per_seed, proba = [], [], None
        for k, sd in enumerate(seeds):
            pipe = make_pipeline(key, sd, nj, pca=use_pca, cfg_models=cfg.get("models"))
            pipe.set_params(**best[key]["params"])
            t0 = time.perf_counter()
            pipe.fit(X[fit_idx], ds.y[fit_idx])
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            p = pipe.predict(X[te])
            pred_s = time.perf_counter() - t0
            if k == 0 and SPECS[key].has_proba:
                proba = pipe.predict_proba(X[te]).astype(np.float32)
            if k == 0 and ec.get("save_models", False):
                joblib.dump(pipe, mdir / "model.joblib", compress=3)
            del pipe          # forests are large; free before the next seed
            gc.collect()
            preds.append(p)
            per_seed.append({"seed": sd, "acc": float(np.mean(p == yte)),
                             "macro_f1": float(f1_score(yte, p, average="macro")),
                             "fit_s": fit_s, "pred_us_per_record": 1e6 * pred_s / len(te)})
            LOG.info("[%s] seed %d: test acc %.4f (fit %.1f s on %d records)", key, sd,
                     per_seed[-1]["acc"], fit_s, len(fit_idx))
        preds = np.array(preds)
        np.savez_compressed(mdir / "predictions.npz", y_true=yte, snr=ste, y_pred=preds,
                            test_idx=te, **({"proba": proba} if proba is not None else {}))
        ps = pd.DataFrame(per_seed)
        ps.to_csv(mdir / "per_seed.csv", index=False)
        abs_ = np.array([acc_by_snr(yte, p, ste, snrs) for p in preds])
        hi = np.array(snrs) >= 0
        metrics = {
            "model": key, "fit_records": int(len(fit_idx)), "n_seeds": len(seeds),
            "acc_mean": ps.acc.mean(), "acc_std": ps.acc.std(ddof=0),
            "macro_f1_mean": ps.macro_f1.mean(), "macro_f1_std": ps.macro_f1.std(ddof=0),
            "acc_snr_ge0_mean": float(abs_[:, hi].mean()),
            "acc_snr_lt0_mean": float(abs_[:, ~hi].mean()),
            "acc_peak": float(abs_.mean(0).max()),
            "fit_s_mean": ps.fit_s.mean(), "pred_us_per_record": ps.pred_us_per_record.mean(),
            "acc_by_snr_mean": dict(zip(snrs, abs_.mean(0))),
            "acc_by_snr_std": dict(zip(snrs, abs_.std(0))),
        }
        pr, rc, f1, _ = precision_recall_fscore_support(yte, preds[0], labels=range(len(mods)),
                                                        zero_division=0)
        pd.DataFrame({"precision": pr, "recall": rc, "f1": f1}, index=mods).to_csv(
            mdir / "per_class_seed0.csv")
        save_json(metrics, mdir / "metrics.json")

        # confusion matrices: overall and at selected SNRs (first seed)
        cm = confusion_matrix(yte, preds[0], labels=range(len(mods)), normalize="true")
        P.confusion(cm, mods, f"{MODEL_NAMES[key]}: confusion, all SNR (test)",
                    mdir / "confusion_all")
        for s in [s for s in ec["confusion_snrs"] if s in snrs]:
            m = ste == s
            cm = confusion_matrix(yte[m], preds[0][m], labels=range(len(mods)), normalize="true")
            P.confusion(cm, mods, f"{MODEL_NAMES[key]}: confusion at {s} dB (test)",
                        mdir / f"confusion_{s}dB")
        m = ste >= 0
        cm = confusion_matrix(yte[m], preds[0][m], labels=range(len(mods)), normalize="true")
        P.confusion(cm, mods, f"{MODEL_NAMES[key]}: confusion, SNR ≥ 0 dB (test)",
                    mdir / "confusion_snr_ge0")

    # ---------------- cross-model comparison
    rows, curves, ci, f1_rows, f1_curves = [], {}, {}, {}, {}
    for key in models:
        mdir = results_dir(cfg, f"{STAGE}/{key}")
        met = load_json(mdir / "metrics.json")
        z = np.load(mdir / "predictions.npz")
        p0 = z["y_pred"][0]
        rows.append({k: met[k] for k in ("model", "fit_records", "n_seeds", "acc_mean", "acc_std",
                                          "macro_f1_mean", "macro_f1_std", "acc_snr_ge0_mean",
                                          "acc_snr_lt0_mean", "acc_peak", "fit_s_mean",
                                          "pred_us_per_record")})
        curves[key] = np.array([met["acc_by_snr_mean"][str(s)] for s in snrs])
        k_ok = np.array([np.sum(p0[ste == s] == yte[ste == s]) for s in snrs])
        n_s = np.array([np.sum(ste == s) for s in snrs])
        ci[key] = P.wilson_ci(k_ok, n_s)
        f1_curves[key] = np.array([f1_score(yte[ste == s], p0[ste == s], average="macro")
                                   for s in snrs])
        f1_rows[MODEL_NAMES[key]] = pd.read_csv(mdir / "per_class_seed0.csv", index_col=0)["f1"]

    summ = pd.DataFrame(rows).set_index("model")
    summ.insert(0, "name", [MODEL_NAMES[k] for k in summ.index])
    summ.to_csv(out / "test_summary.csv")
    colors = {k: P.model_color(k) for k in models}
    P.lines_vs_snr(curves, snrs, "Test accuracy vs SNR (95% Wilson CI, seed 0)",
                   out / "acc_vs_snr_models", colors=colors, ci=ci, label_names=MODEL_NAMES)
    P.lines_vs_snr(f1_curves, snrs, "Test macro-F1 vs SNR", out / "macro_f1_vs_snr_models",
                   colors=colors, ylabel="Macro F1", label_names=MODEL_NAMES)
    f1m = pd.DataFrame(f1_rows).T
    P.heatmap(f1m.to_numpy(), f1m.index, f1m.columns, "Per-class F1 on the test set (all SNR)",
              out / "per_class_f1_models", xlabel="Class", cbar_label="F1")
    named = summ.set_index("name")
    P.bar_h(named["fit_s_mean"], "Training time (full fit)", out / "time_fit", xlabel="seconds",
            fmt=".1f")
    P.bar_h(named["pred_us_per_record"], "Inference time", out / "time_predict",
            xlabel="microseconds per record", fmt=".1f")
    # The model carried into later analysis is chosen by CV score, never by test score.
    best_key = max(models, key=lambda k: best[k]["cv_mean_acc"])
    save_json({"best_model_by_cv": best_key,
               "best_model_by_test": summ["acc_mean"].idxmax(),
               "summary": summ.reset_index().to_dict("records")}, out / "summary.json")
    LOG.info("Best model by CV: %s (test acc %.4f)", best_key, summ.loc[best_key, "acc_mean"])
    return {"best_model": best_key}
