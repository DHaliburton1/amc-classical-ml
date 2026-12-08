"""Model definitions and hyperparameter search spaces.

Every model is wrapped in a Pipeline: StandardScaler -> [PCA] -> classifier. The scaler
(and PCA) are therefore fitted on the training fold only, inside cross-validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from scipy.stats import loguniform, randint
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MODEL_NAMES = {
    "dt": "Decision tree",
    "rf": "Random forest",
    "hgb": "Gradient boosting (HistGB)",
    "svm": "SVM (RBF)",
    "lda": "LDA",
}


@dataclass
class ModelSpec:
    key: str
    space: dict = field(default_factory=dict)
    multithreaded: bool = False   # True: the model itself uses all cores (run folds serially)
    has_proba: bool = True


def make_classifier(key: str, seed: int, n_jobs: int, cfg_models: dict | None = None):
    m = (cfg_models or {}).get(key, {})
    if key == "dt":
        return DecisionTreeClassifier(random_state=seed)
    if key == "rf":
        return RandomForestClassifier(n_estimators=m.get("n_estimators", 300), n_jobs=n_jobs,
                                      random_state=seed)
    if key == "hgb":
        return HistGradientBoostingClassifier(max_iter=m.get("max_iter", 500), early_stopping=True,
                                              validation_fraction=0.1, n_iter_no_change=20,
                                              random_state=seed)
    if key == "svm":
        return SVC(kernel="rbf", cache_size=m.get("cache_mb", 500), random_state=seed)
    if key == "lda":
        return LinearDiscriminantAnalysis()
    raise ValueError(f"Unknown model '{key}'")


def make_pipeline(key: str, seed: int, n_jobs: int, pca: bool = False,
                  cfg_models: dict | None = None) -> Pipeline:
    steps = [("scale", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=0.95, svd_solver="full", random_state=seed)))
    steps.append(("clf", make_classifier(key, seed, n_jobs, cfg_models)))
    return Pipeline(steps)


SPECS = {
    "dt": ModelSpec("dt", {
        "clf__max_depth": [8, 12, 16, 20, 25, 30, None],
        "clf__min_samples_leaf": [1, 2, 5, 10, 20, 50, 100],
        "clf__criterion": ["gini", "entropy"],
        "clf__max_features": [None, "sqrt", 0.5],
    }),
    "rf": ModelSpec("rf", {
        "clf__max_depth": [None, 20, 30, 40],
        "clf__min_samples_leaf": [1, 2, 4, 8],
        "clf__max_features": ["sqrt", 0.2, 0.35, 0.5],
        "clf__criterion": ["gini", "entropy"],
    }, multithreaded=True),
    "hgb": ModelSpec("hgb", {
        "clf__learning_rate": loguniform(0.02, 0.3),
        "clf__max_leaf_nodes": randint(15, 128),
        "clf__min_samples_leaf": [10, 20, 50, 100, 200],
        "clf__l2_regularization": loguniform(1e-4, 10),
        "clf__max_features": [1.0, 0.7, 0.5],
    }, multithreaded=True),
    "svm": ModelSpec("svm", {
        "clf__C": loguniform(0.1, 1000),
        "clf__gamma": loguniform(1e-3, 1),
    }, has_proba=False),
    "lda": ModelSpec("lda", {}),
}


def describe_space(key: str) -> dict:
    """Human-readable search space for the report (section 4.8)."""
    out = {}
    for p, v in SPECS[key].space.items():
        name = p.replace("clf__", "")
        if isinstance(v, list):
            out[name] = [str(x) for x in v]
        else:  # scipy frozen distribution
            dist = v.dist.name
            a, b = v.support()
            if dist == "randint":
                out[name] = f"integer uniform [{int(a)}, {int(b)}]"
            else:
                out[name] = f"{dist} [{a:g}, {b:g}]"
    return out
