"""Abnormal EEG pattern detection: the five XGBoost pattern models.

Each model takes the same 592-feature vector that collapse_to_vector() produces
and returns the probability that the report would mention the pattern.

Files the site reads (copied from the training runs in slowing_model/):
  abnormal_patterns_models/<pattern>/  model.json, metadata.json, calibration.json
  abnormal_patterns_charts/<pattern>/  charts and reports for the model details tab
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_models import load_model, run_single_model

MODELS_DIR = Path(__file__).parent / "abnormal_patterns_models"
CHARTS_DIR = Path(__file__).parent / "abnormal_patterns_charts"

# (display name, folder name inside MODELS_DIR and CHARTS_DIR)
PATTERNS = [
    ("Focal slowing",         "focal_slowing"),
    ("Generalized slowing",   "generalized_slowing"),
    ("Burst suppression",     "burst_suppression"),
    ("Suppressed background", "suppressed_background"),
    ("Triphasic waves",       "triphasic_waves"),
]
# (display name, model folder)
PATTERN_MODELS = [(name, MODELS_DIR / key) for name, key in PATTERNS]


def load_pattern_models() -> dict:
    """Load every available pattern model: {name: (model, meta, calibration or None) or None}."""
    out = {}
    for name, folder in PATTERN_MODELS:
        if (folder / "model.json").exists() and (folder / "metadata.json").exists():
            model, meta = load_model(folder)
            cal_path = folder / "calibration.json"
            cal = json.loads(cal_path.read_text()) if cal_path.exists() else None
            out[name] = (model, meta, cal)
        else:
            out[name] = None
    return out


def apply_beta(cal_map: dict, s: float) -> float:
    """Beta calibration map (Kull et al. 2017), as fit by slowing_model/calibrate_models.py."""
    s = float(np.clip(s, 1e-12, 1 - 1e-12))
    z = cal_map["a"] * np.log(s) - cal_map["b"] * np.log(1 - s) + cal_map["c"]
    return float(1.0 / (1.0 + np.exp(-z)))


def shift_prior(p: float, train_rate: float, cohort_rate: float) -> float:
    """Move a calibrated probability from the training mix to the whole cohort by multiplying its
    odds by (cohort odds / training odds). Order-preserving, so flags do not change."""
    if p is None or train_rate in (None, 0, 1) or cohort_rate in (None, 0, 1) or train_rate == cohort_rate:
        return p
    p = float(np.clip(p, 1e-12, 1 - 1e-12))
    odds = p / (1 - p) * (cohort_rate / (1 - cohort_rate)) / (train_rate / (1 - train_rate))
    return float(odds / (1 + odds))


def run_pattern_models(params_df: pd.DataFrame, models: dict) -> list[dict]:
    """Score one recording with every pattern model."""
    rows = []
    for name, _ in PATTERN_MODELS:
        loaded = models.get(name)
        if loaded is None:
            rows.append({"pattern": name, "available": False})
            continue
        model, meta, cal = loaded
        res = run_single_model(model, meta, params_df)
        # unrounded score (run_single_model rounds to 4 decimals, too coarse for ~0.1% findings)
        feats = meta["final_features"]
        X = pd.DataFrame({f: params_df[f].values if f in params_df.columns else [np.nan] for f in feats})
        raw = float(model.predict_proba(X)[0, 1])
        cv = meta.get("cv_metrics", {}).get("xgb", {})
        base_rate = cv.get("pos_rate", meta.get("test_metrics", {}).get("xgb", {}).get("pos_rate"))
        row = {
            "pattern":       name,
            "available":     True,
            "raw_probability": raw,
            "base_rate":     base_rate,
            "test_auroc":    meta.get("test_metrics", {}).get("xgb", {}).get("auroc"),
            "n_missing":     len(res["missing_features"]),
            "n_features":    res["n_features_used"],
            "calibrated":    cal is not None,
        }
        if cal is not None:
            p_train = apply_beta(cal["map"], raw)
            thr = cal["thresholds"]
            test = cal["test_at_cutoff"]
            pr = cal.get("prior", {})
            tr, cr = pr.get("train_rate"), pr.get("cohort_rate")
            shifted = tr is not None and cr is not None and abs(tr - cr) > 1e-9
            sh = lambda q: shift_prior(q, tr, cr)
            row.update(
                probability=sh(p_train),
                prob_training_mix=p_train if shifted else None,
                train_rate=tr, base_rate=cr if cr is not None else base_rate,
                thr_youden=sh(thr["youden_cal"]), thr_f1=sh(thr["f1_cal"]),
                flag_youden=p_train >= thr["youden_cal"], flag_f1=p_train >= thr["f1_cal"],
                youden_recall=test["cal_youden"]["recall"], youden_precision=test["cal_youden"]["precision"],
                f1_recall=test["cal_f1"]["recall"], f1_precision=test["cal_f1"]["precision"],
            )
        else:
            row.update(probability=raw, thr_youden=res["threshold"], thr_f1=None,
                       flag_youden=bool(res["binary"]), flag_f1=None)
        row["folder"] = str(dict(PATTERN_MODELS)[name])
        row["charts"] = str(CHARTS_DIR / dict(PATTERNS)[name])
        row["cutoffs"] = ordered_cutoffs(row)
        row["position"] = relative_position(row["probability"], row["base_rate"])
        rows.append(row)
    return rows


def ordered_cutoffs(row: dict) -> list[dict]:
    """The two cut-offs as [lower, higher], each with its hold-out performance."""
    cuts = [dict(method="Youden", thr=row["thr_youden"], flag=bool(row["flag_youden"]),
                 recall=row.get("youden_recall"), precision=row.get("youden_precision"))]
    if row.get("thr_f1") is not None:
        cuts.append(dict(method="Max-F1", thr=row["thr_f1"], flag=bool(row["flag_f1"]),
                         recall=row.get("f1_recall"), precision=row.get("f1_precision")))
    cuts.sort(key=lambda c: c["thr"])
    for c, name in zip(cuts, ["lower", "higher"] if len(cuts) == 2 else ["only"]):
        c["name"] = name
    return cuts


def relative_position(p, usual):
    """Map a probability onto 0-1 relative to the pattern's usual rate: 0.5 = usual,
    above = more likely than usual. Equals odds(p) / odds(usual) squashed into 0-1."""
    if p is None or not usual:
        return p
    p = float(np.clip(p, 1e-9, 1 - 1e-9))
    lr = (p / (1 - p)) / (usual / (1 - usual))
    return float(lr / (1 + lr))


def call_for(row: dict) -> str:
    n_flags = sum(c["flag"] for c in row["cutoffs"])
    return "Abnormal" if n_flags == len(row["cutoffs"]) else "Borderline" if n_flags else "Normal"


# ----------------------------------------------------------------------------- explanations
NETWORKS = {
    "Executive_Control": "Executive control network", "Default_Mode": "Default mode network",
    "Dorsal_Attention": "Dorsal attention network",
    "Salience_Ventral_Attention": "Salience / ventral attention network", "Limbic": "Limbic network",
    "Somatomotor": "Somatomotor network", "Visual": "Visual network",
    "Temporal_Parietal": "Temporal-parietal network",
}
MEASURES = {
    "alpha_peak_cf": ("alpha peak frequency", "Alpha rhythm frequency"),
    "alpha_peak_pw": ("alpha peak power", "Alpha rhythm strength"),
    "alpha_peak_bw": ("alpha peak width", "Alpha rhythm width"),
    "aperiodic_offset": ("background power level", "Background power level"),
    "aperiodic_exponent": ("background slope", "Background slope"),
}
STAT_NAMES = {"median": "median", "IQR": "spread", "p5": "low end", "p95": "high end"}
GROUP_ORDER = ["Alpha rhythm frequency", "Alpha rhythm strength", "Alpha rhythm width",
               "Background slope", "Background power level",
               "Where alpha is found (brain maps)", "How much cortex shows alpha"]


def describe_feature(name: str) -> tuple[str, str]:
    """(readable label, feature group) for a model feature name."""
    if name == "n_total":
        return "Brain regions with an alpha peak", "How much cortex shows alpha"
    scope, rest = ("Whole brain", name[len("global_"):]) if name.startswith("global_") else (None, name)
    if scope is None and name.startswith("net8_"):
        rest = name[len("net8_"):]
        for key, label in NETWORKS.items():
            if rest.startswith(key + "_"):
                scope, rest = label, rest[len(key) + 1:]
                break
    scope = scope or "?"
    if rest in ("n", "proportion"):
        what = "regions with an alpha peak" if rest == "n" else "share of regions with an alpha peak"
        return f"{scope}: {what}", "How much cortex shows alpha"
    measure, _, stat = rest.rpartition("_")
    stat_label = STAT_NAMES.get(stat, stat)
    if measure in MEASURES:
        label, group = MEASURES[measure]
        return f"{scope}: {label} ({stat_label})", group
    return f"{scope}: {measure} map ({stat_label})", "Where alpha is found (brain maps)"


def contributions(name: str, params_df: pd.DataFrame, models: dict):
    """SHAP contributions (log-odds) of every feature for this recording.
    Returns (values, base, feature names) or None."""
    import xgboost as xgb
    loaded = models.get(name)
    if loaded is None:
        return None
    model, meta, _ = loaded
    feats = meta["final_features"]
    X = pd.DataFrame({f: params_df[f].values if f in params_df.columns else [np.nan] for f in feats})
    c = model.get_booster().predict(xgb.DMatrix(X, feature_names=feats), pred_contribs=True)[0]
    return c[:-1], float(c[-1]), feats
