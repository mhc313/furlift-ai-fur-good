"""End-to-end tests for FurLift ML pipeline, leakage-free CV, economics, and Python<->Node.js parity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from furlift.cv_features import (
    CV_FEATURE_NAMES,
    compute_dhash_from_rgb128,
    dhash_hamming_distance,
    extract_cv_features_from_rgb128,
    synthesize_pet_photo_rgb128,
)
from furlift.data_loader import (
    ADOPTION_FEATURE_NAMES,
    ANTI_ABUSE_FEATURE_NAMES,
    generate_benchmark_adoption_df,
    lexical_sentiment_score,
)
from furlift.economics import compute_unit_economics_per_1k_mau
from furlift.pipeline import run_pipeline
from furlift.tree_export import predict_exported_row

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cv_features_and_dhash_determinism():
    rng = np.random.default_rng(7)
    rgb_bright = synthesize_pet_photo_rgb128(rng, exposure=0.88, blur_sigma=0.0, clutter=0.08, warmth=0.3, subject_scale=0.6)
    rgb_dark = synthesize_pet_photo_rgb128(rng, exposure=0.12, blur_sigma=1.8, clutter=0.75, warmth=-0.5, subject_scale=0.3, collage_border=False)
    rgb_collage = synthesize_pet_photo_rgb128(rng, exposure=0.50, blur_sigma=0.4, clutter=0.2, warmth=0.0, subject_scale=0.5, collage_border=True)

    f_a = extract_cv_features_from_rgb128(rgb_bright, 800, 800)
    f_b = extract_cv_features_from_rgb128(rgb_dark, 800, 1400)
    f_c = extract_cv_features_from_rgb128(rgb_collage, 800, 800)

    assert set(f_a.keys()) == set(CV_FEATURE_NAMES)
    assert f_a["luma_mean"] > f_b["luma_mean"]
    assert f_a["laplacian_sharpness"] > f_b["laplacian_sharpness"]
    assert f_c["border_uniformity_collage"] > f_a["border_uniformity_collage"]
    assert f_b["aspect_deviation"] > f_a["aspect_deviation"]

    h_a = compute_dhash_from_rgb128(rgb_bright)
    h_b = compute_dhash_from_rgb128(rgb_dark)
    assert len(h_a) == 16 and len(h_b) == 16
    assert dhash_hamming_distance(h_a, h_a) == 0
    assert dhash_hamming_distance(h_a, h_b) > 0


def test_unit_economics_zero_infra_cost():
    econ = compute_unit_economics_per_1k_mau()
    assert econ["hosting_cost_usd_per_1k_mau"] == 0.0
    assert econ["inference_cost_usd_per_1k_mau"] == 0.0
    assert econ["total_infra_cost_usd_per_1k_mau"] == 0.0
    assert econ["net_distributable_myr"] > 1500.0
    assert econ["shelter_payout_myr"] > econ["platform_ops_myr"]


def test_pipeline_metrics_and_python_js_exact_parity(tmp_path: Path):
    bundle_path = tmp_path / "model_bundle.json"
    summary_path = tmp_path / "validation_summary.json"
    chart_path = tmp_path / "dashboard.png"

    summary = run_pipeline(
        data_dir=None,
        bundle_out=bundle_path,
        summary_out=summary_path,
        chart_out=chart_path,
    )
    assert bundle_path.exists()
    assert summary_path.exists()
    assert chart_path.exists()
    assert bundle_path.stat().st_size < 600_000  # Compact browser bundle

    # Model 1 beats logistic & dummy baselines and maintains tight calibration
    m1 = summary["validation"]["adoption_long_stay"]["baselines"]
    assert m1["lgbm_platt_calibrated"]["roc_auc"] > 0.72
    assert m1["lgbm_platt_calibrated"]["brier"] < m1["dummy_prior"]["brier"]
    assert m1["lgbm_platt_calibrated"]["ece"] < 0.05
    assert summary["validation"]["adoption_long_stay"]["max_export_parity_error"] < 1e-5

    # Model 2 Pixel-CV beats mean baseline
    m2 = summary["validation"]["pawpularity_cv"]["ablation"]
    assert m2["lgbm_pixel_cv_browser"]["rmse"] < m2["mean_baseline"]["rmse"]
    assert summary["validation"]["pawpularity_cv"]["max_export_parity_error"] < 1e-5

    # Model 3 Anti-Abuse beats static rules and achieves high recall at <=1% FPR
    m3 = summary["validation"]["anti_abuse_guard"]["baselines"]
    assert m3["lgbm_fraud_guard"]["pr_auc"] > m3["static_velocity_rule"]["pr_auc"]
    assert m3["lgbm_fraud_guard"]["recall_at_1pct_fpr"] > 0.85
    assert summary["validation"]["anti_abuse_guard"]["max_export_parity_error"] < 1e-5

    # Cross-language parity check: Python vs Node.js on identical RGB128 image + feature vectors
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    rng = np.random.default_rng(123)
    rgb = synthesize_pet_photo_rgb128(rng, exposure=0.52, blur_sigma=0.4, clutter=0.35, warmth=0.2, subject_scale=0.65)
    py_cv = extract_cv_features_from_rgb128(rgb, 960, 720)
    py_dhash = compute_dhash_from_rgb128(rgb)

    df_adopt = generate_benchmark_adoption_df(n_rows=30, seed=9)
    adopt_vec = [float(df_adopt.iloc[0][c]) for c in ADOPTION_FEATURE_NAMES]
    paw_vec = [float(py_cv[c]) for c in CV_FEATURE_NAMES]
    abuse_vec = [140.0, 0.04, 0.12, 3.0, 18.0, 70.0, 0.2, 1.2, 3.0, 0.08]
    assert len(abuse_vec) == len(ANTI_ABUSE_FEATURE_NAMES)

    py_adopt_pred, _, _ = predict_exported_row(bundle["models"]["adoption_long_stay"], adopt_vec)
    py_paw_pred, _, _ = predict_exported_row(bundle["models"]["pawpularity_cv"], paw_vec)
    py_abuse_pred, _, _ = predict_exported_row(bundle["models"]["anti_abuse_guard"], abuse_vec)

    payload = {
        "bundle_path": str(bundle_path.resolve()),
        "rgb_bytes": rgb.reshape(-1).tolist(),
        "orig_w": 960,
        "orig_h": 720,
        "adopt_vec": adopt_vec,
        "abuse_vec": abuse_vec,
        "sample_text": "Sweet friendly vaccinated kampung pup rescued from drain",
    }
    payload_file = tmp_path / "parity_payload.json"
    payload_file.write_text(json.dumps(payload), encoding="utf-8")

    node_script = f"""
import fs from 'node:fs';
import {{ extractFromRgb128 }} from '{(REPO_ROOT / 'web/js/cv_extractor.js').as_uri()}';
import {{ predictExportedModel, lexicalSentimentScore }} from '{(REPO_ROOT / 'web/js/ml_engine.js').as_uri()}';

const payload = JSON.parse(fs.readFileSync({json.dumps(str(payload_file.resolve()))}, 'utf8'));
const bundle = JSON.parse(fs.readFileSync(payload.bundle_path, 'utf8'));
const cvRes = extractFromRgb128(Uint8Array.from(payload.rgb_bytes), payload.orig_w, payload.orig_h);
const adoptRes = predictExportedModel(bundle.models.adoption_long_stay, payload.adopt_vec);
const pawRes = predictExportedModel(bundle.models.pawpularity_cv, cvRes.features);
const abuseRes = predictExportedModel(bundle.models.anti_abuse_guard, payload.abuse_vec);
console.log(JSON.stringify({{
  features: cvRes.features,
  dhash: cvRes.dhash,
  adoptPred: adoptRes.prediction,
  pawPred: pawRes.prediction,
  abusePred: abuseRes.prediction,
  sentiment: lexicalSentimentScore(payload.sample_text),
}}));
"""
    proc = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True, check=True)
    js_out = json.loads(proc.stdout.strip())

    assert js_out["dhash"] == py_dhash, f"dHash drift: {js_out['dhash']} != {py_dhash}"
    for k in CV_FEATURE_NAMES:
        assert abs(js_out["features"][k] - py_cv[k]) < 1e-5, f"CV feature {k} drift: {js_out['features'][k]} vs {py_cv[k]}"
    assert abs(js_out["adoptPred"] - py_adopt_pred) < 1e-5
    assert abs(js_out["pawPred"] - py_paw_pred) < 1e-4
    assert abs(js_out["abusePred"] - py_abuse_pred) < 1e-5
    assert abs(js_out["sentiment"] - lexical_sentiment_score(payload["sample_text"])) < 1e-5


if __name__ == "__main__":
    import tempfile

    test_cv_features_and_dhash_determinism()
    test_unit_economics_zero_infra_cost()
    with tempfile.TemporaryDirectory() as td:
        test_pipeline_metrics_and_python_js_exact_parity(Path(td))
    print("All Python ML pipeline & cross-language parity assertions PASSED.")

