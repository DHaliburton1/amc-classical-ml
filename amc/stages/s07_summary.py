"""Stage 07 - collect the key numbers into results/<name>/SUMMARY.md for writing the report."""
from __future__ import annotations

import json

import pandas as pd

from ..models import MODEL_NAMES
from ..utils import environment_info, fmt_hms, load_json, results_dir, save_json

STAGE = "07_summary"


def _md(df: pd.DataFrame, floatfmt: int = 4) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: f"{v:.{floatfmt}f}")
    cols = [str(c) for c in df.reset_index().columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.reset_index().itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def run(cfg: dict, ctx: dict) -> dict:
    root = results_dir(cfg)
    out = results_dir(cfg, STAGE)
    env = environment_info()
    save_json(env, out / "environment.json")
    parts = [f"# Run summary: `{cfg['name']}`", "",
             f"Config: `{cfg['_config_path']}`  |  seed {cfg['seed']}  |  "
             f"feature set for tuning: {cfg['tune']['feature_set']}", "",
             "## Environment", "", "```", json.dumps(env, indent=2), "```", ""]

    f = root / "01_explore" / "summary.json"
    if f.exists():
        s = load_json(f)
        parts += ["## Dataset", "",
                  f"{s['n_records']} records, {len(s['classes'])} classes, "
                  f"SNR {s['snrs'][0]} to {s['snrs'][-1]} dB, {s['samples_per_record']} samples "
                  f"per record. Train {s['n_train']} / test {s['n_test']}.", ""]

    f = root / "03_tune" / "best_params.json"
    if f.exists():
        b = load_json(f)
        parts += ["## Tuning (CV on training data only)", ""]
        rows = []
        for k, v in b.items():
            rows.append({"model": MODEL_NAMES.get(k, k), "cv_acc": v["cv_mean_acc"],
                         "cv_std": v["cv_std_acc"], "candidates": v["n_candidates"],
                         "tune_records": v["tune_records"],
                         "search_time": fmt_hms(v["search_time_s"])})
        parts += [_md(pd.DataFrame(rows).set_index("model")), ""]
        for k, v in b.items():
            parts += [f"**{MODEL_NAMES.get(k, k)}** search space: `{json.dumps(v['space'])}`  ",
                      f"best: `{json.dumps({p.replace('clf__', ''): x for p, x in v['params'].items()})}`",
                      ""]

    f = root / "04_evaluate" / "test_summary.csv"
    if f.exists():
        t = pd.read_csv(f, index_col=0).set_index("name")
        parts += ["## Test set (scored once, after tuning)", "", _md(t), ""]
        e = load_json(root / "04_evaluate" / "summary.json")
        parts += [f"Best model by CV: **{MODEL_NAMES[e['best_model_by_cv']]}**; "
                  f"best by test: {MODEL_NAMES[e['best_model_by_test']]}.", ""]

    f = root / "05_ablation" / "ablation_summary.csv"
    if f.exists():
        a = pd.read_csv(f, index_col=0).drop(columns=["elapsed_s"], errors="ignore")
        parts += [f"## Feature ablation ({MODEL_NAMES.get(cfg['ablation']['model'])} fixed)", "",
                  _md(a), ""]

    f = root / "06_snr" / "summary.json"
    if f.exists():
        s = load_json(f)
        parts += ["## SNR analysis", "", "Top confusions at SNR ≥ 0 dB:", ""]
        parts += [f"- {p}" for p in s.get("top_pairs_snr_ge0", [])] + [""]
        if "regimes" in s:
            r = pd.DataFrame(s["regimes"]).T
            parts += ["Training-SNR regimes (test accuracy):", "", _md(r), ""]

    f = root / "run_times.json"
    if f.exists():
        rt = load_json(f)
        parts += ["## Stage run times", ""] + [f"- {k}: {fmt_hms(v)}" for k, v in rt.items()]

    (root / "SUMMARY.md").write_text("\n".join(parts), encoding="utf-8")
    return {"summary": str(root / "SUMMARY.md")}
