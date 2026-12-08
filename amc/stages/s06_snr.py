"""Stage 06 - SNR failure-mode analysis (4.7 error analysis, 5.2 robustness, your extension).

  a) per-class accuracy vs SNR for every model (from stage 04 predictions)
  b) which class pairs get confused, and how that changes with SNR
  c) training-SNR regimes: train on all SNRs vs high SNR only vs per-SNR specialists
  d) permutation importance of features and feature groups within SNR bands
     (on a validation split carved from TRAINING data, never the test set)
  e) confidence vs accuracy as SNR drops
  f) representative misclassified records (constellations)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit

from .. import plots as P
from ..data import stratified_subsample
from ..models import MODEL_NAMES, make_pipeline
from ..store import feature_group, get_matrix
from ..utils import LOG, load_json, n_jobs, results_dir, save_json

STAGE = "06_snr"


def _load_preds(cfg, key):
    f = results_dir(cfg, f"04_evaluate/{key}") / "predictions.npz"
    return np.load(f) if f.exists() else None


def _perm_importance(pipe, X, y, col_groups: dict, n_repeats: int, rng) -> dict:
    """Accuracy drop when the columns in each group are shuffled together."""
    base = np.mean(pipe.predict(X) == y)
    out = {}
    for name, cols in col_groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, cols] = X[perm][:, cols]
            drops.append(base - np.mean(pipe.predict(Xp) == y))
        out[name] = float(np.mean(drops))
    return out


def _scaled_params(params: dict, n_train: int, n_tuned: int) -> dict:
    """Shrink leaf-size limits in proportion to a smaller training set.

    A tuned min_samples_leaf of e.g. 200 was chosen for ~140k-record CV folds. Reused on
    a 440- or 8,800-record regime it blocks almost every split and the model collapses
    toward predicting one class. Scaling keeps the same leaf size *as a fraction of the
    data*; it never increases a value.
    """
    out = dict(params)
    for k in ("clf__min_samples_leaf",):
        if k in out and isinstance(out[k], (int, float)) and n_train < n_tuned:
            out[k] = max(5, min(int(out[k]), int(round(out[k] * n_train / n_tuned))))
    return out


def _warn_if_constant(pred: np.ndarray, label: str):
    if len(np.unique(pred)) <= 1:
        LOG.warning("%s predicts a single class for every record; check its parameters", label)


def run(cfg: dict, ctx: dict) -> dict:
    ds, tr, te = ctx["ds"], ctx["train_idx"], ctx["test_idx"]
    sc = cfg["snr"]
    out = results_dir(cfg, STAGE)
    nj = n_jobs(cfg)
    rng = np.random.default_rng(cfg["seed"])
    mods, snrs = ds.mods, ds.snrs
    snr_arr = np.array(snrs)
    best = load_json(results_dir(cfg, "03_tune") / "best_params.json")
    ev = load_json(results_dir(cfg, "04_evaluate") / "summary.json")
    best_key = ev["best_model_by_cv"]
    models = [m for m in cfg["tune"]["models"] if _load_preds(cfg, m) is not None]
    summary = {"best_model_by_cv": best_key}

    # ---- a) per-class accuracy vs SNR, every model
    for key in models:
        z = _load_preds(cfg, key)
        y, s, p = z["y_true"], z["snr"], z["y_pred"][0]
        mat = np.array([[np.mean(p[(y == i) & (s == v)] == i) for v in snrs]
                        for i in range(len(mods))])
        P.heatmap(mat, mods, snrs, f"{MODEL_NAMES[key]}: per-class accuracy (recall) vs SNR",
                  out / "per_class_acc" / key, xlabel="SNR (dB)", cbar_label="Recall",
                  fmt=".2f" if len(snrs) <= 20 else None)

    # ---- b) confusion pairs vs SNR (best model)
    z = _load_preds(cfg, best_key)
    y, s, p = z["y_true"], z["snr"], z["y_pred"][0]
    cm = confusion_matrix(y[s >= 0], p[s >= 0], labels=range(len(mods)), normalize="true")
    np.fill_diagonal(cm, 0)
    flat = np.argsort(-cm.ravel())[: sc.get("top_pairs", 5)]
    pairs = [(mods[i // len(mods)], mods[i % len(mods)]) for i in flat]
    for a, b in sc.get("pairs", []):
        if a in mods and b in mods and (a, b) not in pairs:
            pairs.append((a, b))
    rates = {}
    for a, b in pairs:
        ia, ib = mods.index(a), mods.index(b)
        rates[f"{a}→{b}"] = np.array([np.mean(p[(y == ia) & (s == v)] == ib) for v in snrs])
    pd.DataFrame(rates, index=pd.Index(snrs, name="snr_db")).to_csv(out / "confusion_pairs.csv")
    items = list(rates.items())
    for k in range(0, len(items), 5):  # at most 5 lines per chart
        P.lines_vs_snr(dict(items[k:k + 5]), snrs,
                       f"{MODEL_NAMES[best_key]}: fraction of true class predicted as other",
                       out / f"confusion_pairs_{k // 5 + 1}", ylabel="Confusion rate",
                       ylim=(0, max(0.05, max(float(v.max()) for _, v in items[k:k + 5]) * 1.1)))
    summary["top_pairs_snr_ge0"] = [f"{a}→{b}: {cm[mods.index(a), mods.index(b)]:.3f}"
                                    for a, b in pairs]

    # ---- f) representative misclassified records for the top pairs (high SNR)
    x = ds.iq
    te_idx = z["test_idx"]
    for a, b in pairs[:3]:
        ia, ib = mods.index(a), mods.index(b)
        hi = s >= sc.get("examples_min_snr", 10)
        wrong = te_idx[np.where(hi & (y == ia) & (p == ib))[0]]
        right_a = te_idx[np.where(hi & (y == ia) & (p == ia))[0]]
        right_b = te_idx[np.where(hi & (y == ib) & (p == ib))[0]]
        groups = [(f"{a} predicted as {b}", wrong), (f"{a} correct", right_a),
                  (f"{b} correct", right_b)]
        if len(wrong) == 0:
            continue
        fig, axes = plt.subplots(3, 3, figsize=(7.5, 7.5))
        for r, (lab, pool) in enumerate(groups):
            pick = rng.choice(pool, size=min(3, len(pool)), replace=False) if len(pool) else []
            for c in range(3):
                ax = axes[r, c]
                ax.set_xticks([])
                ax.set_yticks([])
                if c < len(pick):
                    zz = x[pick[c]] / np.sqrt(np.mean(np.abs(x[pick[c]]) ** 2))
                    ax.scatter(zz.real, zz.imag, s=6, color=P.CATEGORICAL[0], linewidths=0)
                    ax.set_title(f"{ds.snr[pick[c]]} dB", fontsize=8)
                    ax.set_xlim(-2.5, 2.5)
                    ax.set_ylim(-2.5, 2.5)
                    ax.set_aspect("equal")
                if c == 0:
                    ax.set_ylabel(lab, fontsize=8)
        fig.suptitle(f"Error examples (≥ {sc.get('examples_min_snr', 10)} dB): {a} vs {b}",
                     fontweight="bold")
        P.save(fig, out / "error_examples" / f"{a}_as_{b}")

    # ---- e) confidence vs accuracy (best model with probabilities)
    for key in models:
        z2 = _load_preds(cfg, key)
        if "proba" not in z2.files:
            continue
        y2, s2, p2, pr = z2["y_true"], z2["snr"], z2["y_pred"][0], z2["proba"]
        conf = {"mean max probability": np.array([pr[s2 == v].max(1).mean() for v in snrs]),
                "accuracy": np.array([np.mean(p2[s2 == v] == y2[s2 == v]) for v in snrs])}
        P.lines_vs_snr(conf, snrs, f"{MODEL_NAMES[key]}: confidence vs accuracy",
                       out / "confidence" / key, ylabel="Value")

    # ---- c) training-SNR regimes (model fixed, tuned params)
    key = sc.get("model", "hgb")
    if key in best:
        X, names, use_pca = get_matrix(cfg, ds, cfg["tune"]["feature_set"])
        params = best[key]["params"]
        # size of one CV training fold during tuning: the data size the params were tuned for
        n_tuned = int(best[key]["tune_records"] * (1 - 1 / best[key]["folds"]))
        cap = sc.get("regime_train_subsample")
        yte, ste = ds.y[te], ds.snr[te]
        reg_file = out / "regimes.json"
        regimes = load_json(reg_file) if reg_file.exists() else {}
        for name, (lo, hi_) in sc["regimes"].items():
            if name in regimes:
                continue
            idx = tr[(ds.snr[tr] >= lo) & (ds.snr[tr] <= hi_)]
            idx = stratified_subsample(idx, ds.strat, cap, cfg["seed"])
            p_used = _scaled_params(params, len(idx), n_tuned)
            pipe = make_pipeline(key, cfg["seed"], nj, pca=use_pca, cfg_models=cfg.get("models"))
            pipe.set_params(**p_used).fit(X[idx], ds.y[idx])
            pp = pipe.predict(X[te])
            _warn_if_constant(pp, f"regime {name}")
            regimes[name] = {"train_snr": [lo, hi_], "n_train": int(len(idx)),
                             "params_used": p_used,
                             "acc_by_snr": [float(np.mean(pp[ste == v] == yte[ste == v]))
                                            for v in snrs]}
            save_json(regimes, reg_file)
            LOG.info("[regime %s] trained on %d records (%d..%d dB)", name, len(idx), lo, hi_)
        if sc.get("specialists", True) and "per_snr_specialists" not in regimes:
            acc = []
            for v in snrs:
                idx = tr[ds.snr[tr] == v]
                p_used = _scaled_params(params, len(idx), n_tuned)
                pipe = make_pipeline(key, cfg["seed"], nj, pca=use_pca,
                                     cfg_models=cfg.get("models"))
                pipe.set_params(**p_used).fit(X[idx], ds.y[idx])
                m = ste == v
                pp = pipe.predict(X[te][m])
                _warn_if_constant(pp, f"specialist {v} dB")
                acc.append(float(np.mean(pp == yte[m])))
            regimes["per_snr_specialists"] = {"train_snr": "each SNR separately",
                                              "n_train_each": int(len(idx)),
                                              "params_used": p_used, "acc_by_snr": acc}
            save_json(regimes, reg_file)
        curves = {n: np.array(r["acc_by_snr"]) for n, r in regimes.items()}
        P.lines_vs_snr(curves, snrs, f"{MODEL_NAMES[key]}: effect of training-SNR range",
                       out / "training_snr_regimes")
        summary["regimes"] = {n: {"mean_acc": float(np.mean(c)),
                                  "acc_snr_ge0": float(np.mean(c[snr_arr >= 0]))}
                              for n, c in curves.items()}

        # ---- d) permutation importance by SNR band (validation split of TRAINING data)
        imp_file = out / "importance.json"
        if sc.get("importance", True) and not imp_file.exists():
            sss = StratifiedShuffleSplit(1, test_size=0.2, random_state=cfg["seed"])
            a_i, b_i = next(sss.split(np.zeros(len(tr)), ds.strat[tr]))
            fit_i = stratified_subsample(tr[a_i], ds.strat, cap, cfg["seed"])
            val_i = tr[b_i]
            pipe = make_pipeline(key, cfg["seed"], nj, pca=use_pca, cfg_models=cfg.get("models"))
            pipe.set_params(**params).fit(X[fit_i], ds.y[fit_i])
            feat_groups = {n: [j] for j, n in enumerate(names)}
            grp_groups = {}
            for j, n in enumerate(names):
                grp_groups.setdefault(feature_group(n), []).append(j)
            imp = {"features": {}, "groups": {}}
            for band in sc["importance_bands"]:
                lo, hi_ = band
                bname = f"{lo}..{hi_} dB"
                m = (ds.snr[val_i] >= lo) & (ds.snr[val_i] <= hi_)
                vi = val_i[m]
                if len(vi) > sc.get("importance_max_records", 6000):
                    vi = stratified_subsample(vi, ds.strat, sc["importance_max_records"],
                                              cfg["seed"])
                Xv, yv = X[vi], ds.y[vi]
                imp["groups"][bname] = _perm_importance(pipe, Xv, yv, grp_groups,
                                                        sc["importance_repeats"], rng)
                if len(names) <= 120:
                    imp["features"][bname] = _perm_importance(pipe, Xv, yv, feat_groups,
                                                              sc["importance_repeats"], rng)
                LOG.info("[importance] band %s done (%d val records)", bname, len(vi))
            save_json(imp, imp_file)
        if imp_file.exists():
            imp = load_json(imp_file)
            g = pd.DataFrame(imp["groups"])
            P.heatmap(g.to_numpy(), g.index, g.columns,
                      "Accuracy drop when a feature group is shuffled (validation split)",
                      out / "importance_groups", vmin=0, vmax=max(1e-3, float(g.to_numpy().max())),
                      fmt=".3f", xlabel="SNR band", cbar_label="Accuracy drop", figsize=(6, 3.5))
            if imp["features"]:
                f = pd.DataFrame(imp["features"])
                top = f.max(axis=1).sort_values(ascending=False).index[: sc.get("top_features", 25)]
                f = f.loc[top]
                P.heatmap(f.to_numpy(), f.index, f.columns,
                          "Permutation importance of top features by SNR band",
                          out / "importance_features", vmin=0,
                          vmax=max(1e-3, float(f.to_numpy().max())), fmt=".3f",
                          xlabel="SNR band", cbar_label="Accuracy drop",
                          figsize=(6.5, 0.3 * len(f) + 2))

    save_json(summary, out / "summary.json")
    return summary
