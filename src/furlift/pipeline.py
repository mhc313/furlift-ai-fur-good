"""End-to-end FurLift Data Science Pipeline: training, leakage-free CV, ablation, calibration, charts, and JSON export."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cv_features import CV_FEATURE_NAMES
from .data_loader import (
    ADOPTION_FEATURE_NAMES,
    ANTI_ABUSE_FEATURE_NAMES,
    PAWPULARITY_META_COLS,
    load_all_datasets,
)
from .economics import (
    INTERVENTIONS,
    compute_unit_economics_per_1k_mau,
    estimate_monthly_care_myr,
    expected_stay_days_from_long_stay_prob,
)
from .tree_export import export_lgbm_model, predict_exported_matrix


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return round(float(ece), 5)


def fit_platt_scaler(raw_margins: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    """Fit Platt sigmoid calibration p = sigmoid(a * raw_margin + b) on out-of-fold margins."""
    cal = LogisticRegression(C=1e4, solver="lbfgs")
    cal.fit(raw_margins.reshape(-1, 1), y_true.astype(int))
    return float(cal.coef_[0, 0]), float(cal.intercept_[0])


def _apply_sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def train_adoption_model(df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Model 1: RescuerID-grouped 5-fold CV for Long-Stay Risk + calibration + error & counterfactual analysis."""
    X = df[ADOPTION_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = df["IsLongStay"].to_numpy(dtype=int)
    groups = df["RescuerID"].to_numpy()

    gkf = GroupKFold(n_splits=5)
    oof_dummy = np.zeros(len(y), dtype=np.float64)
    oof_logreg = np.zeros(len(y), dtype=np.float64)
    oof_lgb_raw = np.zeros(len(y), dtype=np.float64)
    oof_lgb_prob = np.zeros(len(y), dtype=np.float64)

    lgb_params = dict(
        n_estimators=90,
        max_depth=3,
        num_leaves=8,
        learning_rate=0.055,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        min_child_samples=40,
        reg_lambda=5.0,
        reg_alpha=1.0,
        random_state=42,
        verbose=-1,
        n_jobs=1,
    )

    for tr_idx, va_idx in gkf.split(X, y, groups):
        oof_dummy[va_idx] = float(np.mean(y[tr_idx]))

        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))
        lr.fit(X[tr_idx], y[tr_idx])
        oof_logreg[va_idx] = lr.predict_proba(X[va_idx])[:, 1]

        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(X[tr_idx], y[tr_idx])
        oof_lgb_raw[va_idx] = clf.predict(X[va_idx], raw_score=True)
        oof_lgb_prob[va_idx] = clf.predict_proba(X[va_idx])[:, 1]

    platt_a, platt_b = fit_platt_scaler(oof_lgb_raw, y)
    oof_lgb_cal = _apply_sigmoid(platt_a * oof_lgb_raw + platt_b)

    # Fit full export model
    final_clf = lgb.LGBMClassifier(**lgb_params)
    final_clf.fit(X, y)
    exported = export_lgbm_model(
        final_clf,
        ADOPTION_FEATURE_NAMES,
        task="binary",
        platt_a=platt_a,
        platt_b=platt_b,
    )

    # Verify exact export parity against final model raw_score + Platt calibration
    final_raw = final_clf.predict(X[:200], raw_score=True)
    expected_cal = _apply_sigmoid(platt_a * final_raw + platt_b)
    exported_preds = predict_exported_matrix(exported, X[:200])
    max_parity_err = float(np.max(np.abs(expected_cal - exported_preds)))

    # Subgroup error analysis (Species, Age Tier, Fee Tier, Klang Valley vs Outside)
    subgroups: List[Dict[str, Any]] = []
    slices = [
        ("Dogs", df["Type"] == 1.0),
        ("Cats", df["Type"] == 2.0),
        ("Young (<=6m)", df["Age"] <= 6.0),
        ("Adult (7-36m)", (df["Age"] > 6.0) & (df["Age"] <= 36.0)),
        ("Senior (>36m)", df["Age"] > 36.0),
        ("No Adoption Fee", df["Fee"] == 0.0),
        ("Paid Fee (>RM0)", df["Fee"] > 0.0),
        ("Klang Valley", df["IsKlangValley"] == 1.0),
        ("Outside KV", df["IsKlangValley"] == 0.0),
    ]
    for label, mask in slices:
        m = mask.to_numpy()
        if int(np.sum(m)) < 30 or len(np.unique(y[m])) < 2:
            continue
        subgroups.append({
            "group": label,
            "count": int(np.sum(m)),
            "long_stay_rate": round(float(np.mean(y[m])), 4),
            "roc_auc": round(float(roc_auc_score(y[m], oof_lgb_cal[m])), 4),
            "brier": round(float(brier_score_loss(y[m], oof_lgb_cal[m])), 4),
            "ece": expected_calibration_error(y[m], oof_lgb_cal[m]),
        })

    # Counterfactual intervention sensitivity across high-risk unvaccinated/under-documented cohort
    counterfactual_summary: List[Dict[str, Any]] = []
    base_probs = predict_exported_matrix(exported, X)
    for key, spec in INTERVENTIONS.items():
        patch = spec["feature_patch"]
        eligible = np.ones(len(df), dtype=bool)
        if key == "vaccinate":
            eligible = df["VaccinatedScore"].to_numpy() < 0.8
        elif key == "deworm":
            eligible = df["DewormedScore"].to_numpy() < 0.8
        elif key == "sterilize":
            eligible = df["SterilizedScore"].to_numpy() < 0.8
        elif key == "photo_upgrade":
            eligible = df["PhotoAmt"].to_numpy() <= 2.0
        elif key == "story_upgrade":
            eligible = df["DescWords"].to_numpy() < 35.0
        if int(np.sum(eligible)) == 0:
            continue
        X_mod = X[eligible].copy()
        for feat_name, new_val in patch.items():
            f_idx = ADOPTION_FEATURE_NAMES.index(feat_name)
            if feat_name in ("PhotoAmt", "DescWords"):
                X_mod[:, f_idx] = np.maximum(X_mod[:, f_idx], new_val)
            elif feat_name == "SentimentScore":
                X_mod[:, f_idx] = np.maximum(X_mod[:, f_idx], new_val)
            else:
                X_mod[:, f_idx] = new_val
        mod_probs = predict_exported_matrix(exported, X_mod)
        delta_p = float(np.mean(base_probs[eligible] - mod_probs))
        days_saved = float(np.mean([
            expected_stay_days_from_long_stay_prob(p0) - expected_stay_days_from_long_stay_prob(p1)
            for p0, p1 in zip(base_probs[eligible], mod_probs)
        ]))
        avg_monthly = float(np.mean([
            estimate_monthly_care_myr(t, ms, int(h + 1))
            for t, ms, h in zip(
                df.loc[eligible, "Type"],
                df.loc[eligible, "MaturitySize"],
                df.loc[eligible, "HealthSeverity"],
            )
        ]))
        board_saved_myr = round(days_saved / 30.0 * avg_monthly, 2)
        counterfactual_summary.append({
            "id": key,
            "label": spec["label"],
            "eligible_count": int(np.sum(eligible)),
            "cost_myr": spec["cost_myr"],
            "avg_risk_reduction_pct": round(delta_p * 100.0, 2),
            "avg_days_saved": round(days_saved, 1),
            "avg_boarding_saved_myr": board_saved_myr,
        })

    # Normalized feature importances (gain)
    gains = final_clf.booster_.feature_importance(importance_type="gain").astype(np.float64)
    gains_norm = gains / max(float(np.sum(gains)), 1e-9)
    feat_imp = sorted(
        [{"feature": f, "gain_share": round(float(g), 4)} for f, g in zip(ADOPTION_FEATURE_NAMES, gains_norm)],
        key=lambda d: d["gain_share"],
        reverse=True,
    )

    metrics = {
        "n_samples": int(len(y)),
        "n_rescuers": int(df["RescuerID"].nunique()),
        "positive_rate": round(float(np.mean(y)), 4),
        "cv_scheme": "5-fold GroupKFold(RescuerID)",
        "baselines": {
            "dummy_prior": {
                "roc_auc": round(float(roc_auc_score(y, oof_dummy)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_dummy)), 4),
                "brier": round(float(brier_score_loss(y, oof_dummy)), 4),
                "log_loss": round(float(log_loss(y, np.clip(oof_dummy, 1e-6, 1 - 1e-6))), 4),
            },
            "logistic_regression": {
                "roc_auc": round(float(roc_auc_score(y, oof_logreg)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_logreg)), 4),
                "brier": round(float(brier_score_loss(y, oof_logreg)), 4),
                "log_loss": round(float(log_loss(y, np.clip(oof_logreg, 1e-6, 1 - 1e-6))), 4),
                "ece": expected_calibration_error(y, oof_logreg),
            },
            "lgbm_raw": {
                "roc_auc": round(float(roc_auc_score(y, oof_lgb_prob)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_lgb_prob)), 4),
                "brier": round(float(brier_score_loss(y, oof_lgb_prob)), 4),
                "log_loss": round(float(log_loss(y, np.clip(oof_lgb_prob, 1e-6, 1 - 1e-6))), 4),
                "ece": expected_calibration_error(y, oof_lgb_prob),
            },
            "lgbm_platt_calibrated": {
                "roc_auc": round(float(roc_auc_score(y, oof_lgb_cal)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_lgb_cal)), 4),
                "brier": round(float(brier_score_loss(y, oof_lgb_cal)), 4),
                "log_loss": round(float(log_loss(y, np.clip(oof_lgb_cal, 1e-6, 1 - 1e-6))), 4),
                "ece": expected_calibration_error(y, oof_lgb_cal),
            },
        },
        "max_export_parity_error": round(max_parity_err, 8),
        "subgroups": subgroups,
        "counterfactuals": counterfactual_summary,
        "top_features": feat_imp[:10],
    }
    diagnostics = {"y": y, "oof_logreg": oof_logreg, "oof_lgb_cal": oof_lgb_cal}
    return exported, metrics, diagnostics


def train_pawpularity_model(df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Model 2: Zero-GPU Pixel-CV Pawpularity Regressor + full 5-fold ablation vs metadata baselines."""
    X_cv = df[CV_FEATURE_NAMES].to_numpy(dtype=np.float64)
    meta_cols_present = [c for c in PAWPULARITY_META_COLS if c in df.columns]
    X_meta = df[meta_cols_present].to_numpy(dtype=np.float64) if meta_cols_present else None
    X_both = np.hstack([X_cv, X_meta]) if X_meta is not None else X_cv
    y = df["Pawpularity"].to_numpy(dtype=np.float64)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_mean = np.zeros(len(y), dtype=np.float64)
    oof_ridge_cv = np.zeros(len(y), dtype=np.float64)
    oof_lgb_cv = np.zeros(len(y), dtype=np.float64)
    oof_lgb_meta = np.zeros(len(y), dtype=np.float64)
    oof_lgb_both = np.zeros(len(y), dtype=np.float64)

    reg_params = dict(
        n_estimators=70,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.06,
        colsample_bytree=0.85,
        subsample=0.85,
        min_child_samples=20,
        reg_lambda=2.5,
        random_state=42,
        verbose=-1,
        n_jobs=1,
    )

    for tr_idx, va_idx in kf.split(X_cv):
        oof_mean[va_idx] = float(np.mean(y[tr_idx]))

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=15.0))
        ridge.fit(X_cv[tr_idx], y[tr_idx])
        oof_ridge_cv[va_idx] = np.clip(ridge.predict(X_cv[va_idx]), 1.0, 100.0)

        m_cv = lgb.LGBMRegressor(**reg_params)
        m_cv.fit(X_cv[tr_idx], y[tr_idx])
        oof_lgb_cv[va_idx] = np.clip(m_cv.predict(X_cv[va_idx]), 1.0, 100.0)

        if X_meta is not None:
            m_meta = lgb.LGBMRegressor(**reg_params)
            m_meta.fit(X_meta[tr_idx], y[tr_idx])
            oof_lgb_meta[va_idx] = np.clip(m_meta.predict(X_meta[va_idx]), 1.0, 100.0)

            m_both = lgb.LGBMRegressor(**reg_params)
            m_both.fit(X_both[tr_idx], y[tr_idx])
            oof_lgb_both[va_idx] = np.clip(m_both.predict(X_both[va_idx]), 1.0, 100.0)

    def _reg_stats(pred: np.ndarray) -> Dict[str, float]:
        rmse = float(np.sqrt(mean_squared_error(y, pred)))
        mae = float(mean_absolute_error(y, pred))
        r2 = float(r2_score(y, pred))
        rho = float(spearmanr(y, pred).statistic) if np.std(pred) > 1e-8 else 0.0
        return {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "spearman_rho": round(rho, 4),
        }

    # Export pure Pixel-CV LightGBM model (zero manual tagging needed in browser!)
    final_cv = lgb.LGBMRegressor(**reg_params)
    final_cv.fit(X_cv, y)

    quantiles: Dict[str, Dict[str, float]] = {}
    for col in CV_FEATURE_NAMES:
        vals = df[col].to_numpy(dtype=np.float64)
        quantiles[col] = {
            "p10": round(float(np.percentile(vals, 10)), 5),
            "p50": round(float(np.percentile(vals, 50)), 5),
            "p90": round(float(np.percentile(vals, 90)), 5),
        }

    exported = export_lgbm_model(
        final_cv,
        CV_FEATURE_NAMES,
        task="regression",
        clip_min=1.0,
        clip_max=100.0,
        feature_quantiles=quantiles,
    )

    expected_cv = np.clip(final_cv.predict(X_cv[:200]), 1.0, 100.0)
    exported_cv = predict_exported_matrix(exported, X_cv[:200])
    max_parity_err = float(np.max(np.abs(expected_cv - exported_cv)))

    gains = final_cv.booster_.feature_importance(importance_type="gain").astype(np.float64)
    gains_norm = gains / max(float(np.sum(gains)), 1e-9)
    feat_imp = sorted(
        [{"feature": f, "gain_share": round(float(g), 4)} for f, g in zip(CV_FEATURE_NAMES, gains_norm)],
        key=lambda d: d["gain_share"],
        reverse=True,
    )

    ablation: Dict[str, Dict[str, float]] = {
        "mean_baseline": _reg_stats(oof_mean),
        "ridge_pixel_cv": _reg_stats(oof_ridge_cv),
        "lgbm_pixel_cv_browser": _reg_stats(oof_lgb_cv),
    }
    if X_meta is not None:
        ablation["lgbm_metadata_only"] = _reg_stats(oof_lgb_meta)
        ablation["lgbm_pixel_cv_plus_meta"] = _reg_stats(oof_lgb_both)

    metrics = {
        "n_samples": int(len(y)),
        "target_mean": round(float(np.mean(y)), 2),
        "target_std": round(float(np.std(y)), 2),
        "cv_scheme": "5-fold KFold",
        "ablation": ablation,
        "max_export_parity_error": round(max_parity_err, 8),
        "top_features": feat_imp[:10],
    }
    diagnostics = {"y": y, "oof_lgb_cv": oof_lgb_cv, "ablation": ablation, "top_features": feat_imp[:8]}
    return exported, metrics, diagnostics


def train_anti_abuse_model(df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Model 3: Sponsor-Pool Anti-Abuse & Perceptual-Hash Fraud Guard (LightGBM vs Rule & IsolationForest)."""
    X = df[ANTI_ABUSE_FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = df["is_abuse"].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_rule = np.zeros(len(y), dtype=np.float64)
    oof_iso = np.zeros(len(y), dtype=np.float64)
    oof_lgb_raw = np.zeros(len(y), dtype=np.float64)

    clf_params = dict(
        n_estimators=55,
        max_depth=4,
        num_leaves=15,
        learning_rate=0.07,
        min_child_samples=20,
        reg_lambda=1.5,
        random_state=42,
        verbose=-1,
        n_jobs=1,
    )

    # Simple static rule score (velocity + hard min_inter_click_ms)
    rule_score = (
        (df["min_inter_click_ms"].to_numpy() < 350).astype(np.float64) * 0.45
        + (df["actions_last_5m"].to_numpy() >= 8).astype(np.float64) * 0.35
        + (df["device_reuse_accounts"].to_numpy() >= 4).astype(np.float64) * 0.20
    )

    for tr_idx, va_idx in skf.split(X, y):
        oof_rule[va_idx] = rule_score[va_idx]

        iso = IsolationForest(n_estimators=120, contamination=0.22, random_state=42)
        iso.fit(X[tr_idx][y[tr_idx] == 0])
        # Higher anomaly score -> higher abuse risk
        oof_iso[va_idx] = -iso.decision_function(X[va_idx])

        clf = lgb.LGBMClassifier(**clf_params)
        clf.fit(X[tr_idx], y[tr_idx])
        oof_lgb_raw[va_idx] = clf.predict(X[va_idx], raw_score=True)

    platt_a, platt_b = fit_platt_scaler(oof_lgb_raw, y)
    oof_lgb_cal = _apply_sigmoid(platt_a * oof_lgb_raw + platt_b)

    # Threshold at <= 1% False Positive Rate on genuine supporters
    legit_scores = oof_lgb_cal[y == 0]
    thr_1pct_fpr = float(np.quantile(legit_scores, 0.99))
    recall_at_1pct_fpr = float(np.mean(oof_lgb_cal[y == 1] >= thr_1pct_fpr))
    actual_fpr = float(np.mean(oof_lgb_cal[y == 0] >= thr_1pct_fpr))

    # Per-archetype recall breakdown
    archetype_recall: Dict[str, float] = {}
    for arch in ["click_bot", "low_jitter_script", "dhash_photo_farm", "multi_account_burst"]:
        m = (df["attack_archetype"] == arch).to_numpy()
        if np.any(m):
            archetype_recall[arch] = round(float(np.mean(oof_lgb_cal[m] >= thr_1pct_fpr)), 4)

    # Sponsor-pool budget leakage simulation (RM 5,000 pool under 30% adversarial traffic mix)
    pool_myr = 5000.0
    unguarded_leak_pct = 30.0
    guarded_leak_pct = round(30.0 * (1.0 - recall_at_1pct_fpr), 2)
    sponsor_saved_myr = round(pool_myr * (unguarded_leak_pct - guarded_leak_pct) / 100.0, 2)

    final_clf = lgb.LGBMClassifier(**clf_params)
    final_clf.fit(X, y)
    exported = export_lgbm_model(
        final_clf,
        ANTI_ABUSE_FEATURE_NAMES,
        task="binary",
        platt_a=platt_a,
        platt_b=platt_b,
    )
    exported["decision_threshold"] = round(thr_1pct_fpr, 5)

    final_raw = final_clf.predict(X[:200], raw_score=True)
    expected_cal = _apply_sigmoid(platt_a * final_raw + platt_b)
    exported_preds = predict_exported_matrix(exported, X[:200])
    max_parity_err = float(np.max(np.abs(expected_cal - exported_preds)))

    metrics = {
        "n_samples": int(len(y)),
        "abuse_rate": round(float(np.mean(y)), 4),
        "cv_scheme": "5-fold StratifiedKFold",
        "baselines": {
            "static_velocity_rule": {
                "roc_auc": round(float(roc_auc_score(y, oof_rule)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_rule)), 4),
            },
            "isolation_forest_unsupervised": {
                "roc_auc": round(float(roc_auc_score(y, oof_iso)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_iso)), 4),
            },
            "lgbm_fraud_guard": {
                "roc_auc": round(float(roc_auc_score(y, oof_lgb_cal)), 4),
                "pr_auc": round(float(average_precision_score(y, oof_lgb_cal)), 4),
                "decision_threshold_1pct_fpr": round(thr_1pct_fpr, 4),
                "recall_at_1pct_fpr": round(recall_at_1pct_fpr, 4),
                "actual_fpr": round(actual_fpr, 4),
            },
        },
        "archetype_recall": archetype_recall,
        "sponsor_pool_simulation": {
            "pool_budget_myr": pool_myr,
            "unguarded_leakage_pct": unguarded_leak_pct,
            "guarded_leakage_pct": guarded_leak_pct,
            "sponsor_budget_saved_myr": sponsor_saved_myr,
        },
        "max_export_parity_error": round(max_parity_err, 8),
    }
    diagnostics = {"y": y, "oof_rule": oof_rule, "oof_iso": oof_iso, "oof_lgb_cal": oof_lgb_cal}
    return exported, metrics, diagnostics


def save_validation_dashboard(
    out_path: Path,
    adopt_diag: Dict[str, Any],
    paw_diag: Dict[str, Any],
    abuse_diag: Dict[str, Any],
    adopt_metrics: Dict[str, Any],
    source_tag: str,
) -> None:
    """Render a clean 4-panel validation dashboard PNG for Kaggle Writeup & README."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    fig.patch.set_facecolor("#fbf8f3")

    palette = {"primary": "#c95b3c", "teal": "#246a64", "slate": "#475569", "amber": "#d97706"}

    # Panel 1: Model 1 ROC Curve (RescuerID GroupKFold)
    ax = axes[0, 0]
    ax.set_facecolor("#ffffff")
    fpr_lr, tpr_lr, _ = roc_curve(adopt_diag["y"], adopt_diag["oof_logreg"])
    fpr_lgb, tpr_lgb, _ = roc_curve(adopt_diag["y"], adopt_diag["oof_lgb_cal"])
    ax.plot(fpr_lgb, tpr_lgb, color=palette["primary"], lw=2.3,
            label=f"LightGBM + Platt (AUC={adopt_metrics['baselines']['lgbm_platt_calibrated']['roc_auc']:.3f})")
    ax.plot(fpr_lr, tpr_lr, color=palette["teal"], lw=1.8, linestyle="--",
            label=f"Logistic Baseline (AUC={adopt_metrics['baselines']['logistic_regression']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#cbd5e1", lw=1.2, linestyle=":")
    ax.set_title("Model 1: Long-Stay Risk ROC (5-Fold RescuerID GroupKFold)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel 2: Model 2 Pawpularity Ablation RMSE (Lower is Better)
    ax = axes[0, 1]
    ax.set_facecolor("#ffffff")
    abl = paw_diag["ablation"]
    labels = [
        ("Mean\nBaseline", "mean_baseline", "#94a3b8"),
        ("Metadata\nOnly", "lgbm_metadata_only", "#64748b"),
        ("Ridge\nPixel-CV", "ridge_pixel_cv", palette["amber"]),
        ("Browser LGBM\nPixel-CV", "lgbm_pixel_cv_browser", palette["primary"]),
        ("LGBM\nCV + Meta", "lgbm_pixel_cv_plus_meta", palette["teal"]),
    ]
    names, vals, cols = [], [], []
    for lbl, key, col in labels:
        if key in abl:
            names.append(lbl)
            vals.append(abl[key]["rmse"])
            cols.append(col)
    bars = ax.bar(names, vals, color=cols, width=0.58)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("Model 2: Pixel-CV Pawpularity 5-Fold RMSE (Lower Better)", fontsize=10.2, fontweight="bold")
    ax.set_ylabel("5-Fold CV RMSE")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Model 3 Anti-Abuse Precision-Recall Curve
    ax = axes[1, 0]
    ax.set_facecolor("#ffffff")
    for label, scores, col, ls in [
        ("LightGBM + dHash Guard", abuse_diag["oof_lgb_cal"], palette["primary"], "-"),
        ("Isolation Forest (Unsup.)", abuse_diag["oof_iso"], palette["teal"], "--"),
        ("Static Velocity Rules", abuse_diag["oof_rule"], palette["slate"], ":"),
    ]:
        prec, rec, _ = precision_recall_curve(abuse_diag["y"], scores)
        ap = average_precision_score(abuse_diag["y"], scores)
        ax.plot(rec, prec, color=col, lw=2.1, linestyle=ls, label=f"{label} (PR-AUC={ap:.3f})")
    ax.set_title("Model 3: Sponsor-Pool Anti-Abuse Precision-Recall Curve", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Recall (Fraud Blocked)")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left", frameon=True, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel 4: Counterfactual Intervention Boarding Savings (MYR)
    ax = axes[1, 1]
    ax.set_facecolor("#ffffff")
    cfs = adopt_metrics["counterfactuals"]
    cf_labels = [c["label"].replace(" (", "\n(") for c in cfs]
    cf_saved = [c["avg_boarding_saved_myr"] for c in cfs]
    cf_cost = [c["cost_myr"] for c in cfs]
    y_pos = np.arange(len(cf_labels))
    ax.barh(y_pos - 0.17, cf_saved, height=0.34, color=palette["teal"], label="Est. Shelter Boarding Saved (MYR)")
    ax.barh(y_pos + 0.17, cf_cost, height=0.34, color=palette["amber"], label="Micro-Sponsorship Cost (MYR)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cf_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Malaysian Ringgit (MYR)")
    ax.set_title("Counterfactual Shelter Savings vs Intervention Cost", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"FurLift Data Science Validation Dashboard  |  Source: {source_tag}",
        fontsize=12.5,
        fontweight="bold",
        color="#1e293b",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_pipeline(
    data_dir: Optional[str] = None,
    bundle_out: Path = Path("web/assets/model_bundle.json"),
    summary_out: Path = Path("docs/validation_summary.json"),
    chart_out: Path = Path("docs/validation_charts/furlift_validation_dashboard.png"),
    max_paw_images: Optional[int] = None,
) -> Dict[str, Any]:
    """Run all 3 models end-to-end, export compact JSON bundle, summary, and validation chart."""
    adoption_df, paw_df, abuse_df, source_tag = load_all_datasets(
        data_dir=data_dir,
        max_paw_images=max_paw_images,
    )

    adopt_model, adopt_metrics, adopt_diag = train_adoption_model(adoption_df)
    paw_model, paw_metrics, paw_diag = train_pawpularity_model(paw_df)
    abuse_model, abuse_metrics, abuse_diag = train_anti_abuse_model(abuse_df)

    unit_econ = compute_unit_economics_per_1k_mau(
        bot_leakage_pct=abuse_metrics["sponsor_pool_simulation"]["guarded_leakage_pct"]
    )

    bundle = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_source": source_tag,
        "models": {
            "adoption_long_stay": adopt_model,
            "pawpularity_cv": paw_model,
            "anti_abuse_guard": abuse_model,
        },
        "validation": {
            "adoption_long_stay": adopt_metrics,
            "pawpularity_cv": paw_metrics,
            "anti_abuse_guard": abuse_metrics,
        },
        "economics_baseline_1k_mau": unit_econ,
        "interventions": INTERVENTIONS,
    }

    bundle_out.parent.mkdir(parents=True, exist_ok=True)
    with bundle_out.open("w", encoding="utf-8") as fh:
        json.dump(bundle, fh, separators=(",", ":"))

    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at_utc": bundle["generated_at_utc"],
        "data_source": source_tag,
        "bundle_size_bytes": bundle_out.stat().st_size,
        "validation": bundle["validation"],
        "economics_baseline_1k_mau": unit_econ,
    }
    with summary_out.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    save_validation_dashboard(chart_out, adopt_diag, paw_diag, abuse_diag, adopt_metrics, source_tag)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FurLift end-to-end ML training & export pipeline.")
    parser.add_argument("--data-dir", type=str, default=None, help="Optional path to Kaggle competition data directory.")
    parser.add_argument("--bundle-out", type=Path, default=Path("web/assets/model_bundle.json"))
    parser.add_argument("--summary-out", type=Path, default=Path("docs/validation_summary.json"))
    parser.add_argument("--chart-out", type=Path, default=Path("docs/validation_charts/furlift_validation_dashboard.png"))
    parser.add_argument("--max-paw-images", type=int, default=None)
    args = parser.parse_args()

    summary = run_pipeline(
        data_dir=args.data_dir,
        bundle_out=args.bundle_out,
        summary_out=args.summary_out,
        chart_out=args.chart_out,
        max_paw_images=args.max_paw_images,
    )
    print(json.dumps({
        "data_source": summary["data_source"],
        "bundle_size_kb": round(summary["bundle_size_bytes"] / 1024.0, 1),
        "adoption_auc": summary["validation"]["adoption_long_stay"]["baselines"]["lgbm_platt_calibrated"]["roc_auc"],
        "adoption_ece": summary["validation"]["adoption_long_stay"]["baselines"]["lgbm_platt_calibrated"]["ece"],
        "pawpularity_rmse": summary["validation"]["pawpularity_cv"]["ablation"]["lgbm_pixel_cv_browser"]["rmse"],
        "anti_abuse_pr_auc": summary["validation"]["anti_abuse_guard"]["baselines"]["lgbm_fraud_guard"]["pr_auc"],
        "anti_abuse_recall_1pct_fpr": summary["validation"]["anti_abuse_guard"]["baselines"]["lgbm_fraud_guard"]["recall_at_1pct_fpr"],
        "infra_cost_usd_1k_mau": summary["economics_baseline_1k_mau"]["total_infra_cost_usd_per_1k_mau"],
    }, indent=2))


if __name__ == "__main__":
    main()
