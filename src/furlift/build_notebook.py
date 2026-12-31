"""Generates a self-contained, end-to-end executable Kaggle Notebook (notebooks/furlift_ds_pipeline.ipynb).

When uploaded to Kaggle and attached to PetFinder.my - AI Fur Good, the notebook automatically
detects `/kaggle/input/petfinder-ai-fur-good/` (14,993 Adoption profiles + 9,912 Pawpularity photos),
runs leakage-free 5-fold CV, renders all validation charts inline, and writes `/kaggle/working/model_bundle.json`
ready to drop straight into the zero-cost GitHub Pages web app with zero code edits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def _md_cell(source: str) -> Dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def _code_cell(source: str) -> Dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().splitlines()],
    }


def build_kaggle_notebook(repo_root: Path, output_path: Path) -> None:
    """Bundle clean inline source modules into a standalone Kaggle Notebook with zero external repo fetch."""
    src_dir = repo_root / "src" / "furlift"
    cv_code = (src_dir / "cv_features.py").read_text(encoding="utf-8")
    tree_code = (src_dir / "tree_export.py").read_text(encoding="utf-8")
    econ_code = (src_dir / "economics.py").read_text(encoding="utf-8")
    loader_code = (src_dir / "data_loader.py").read_text(encoding="utf-8")
    pipe_code = (src_dir / "pipeline.py").read_text(encoding="utf-8")

    # Convert relative imports (including multi-line blocks) and strip CLI __main__ guards
    def _flatten(code: str) -> str:
        lines = []
        skip_multiline = False
        for line in code.splitlines():
            stripped = line.strip()
            if stripped.startswith('if __name__ == "__main__":') or stripped.startswith("if __name__ == '__main__':"):
                break
            if skip_multiline:
                if ")" in stripped:
                    skip_multiline = False
                continue
            if stripped.startswith("from ."):
                if "(" in stripped and ")" not in stripped:
                    skip_multiline = True
                continue
            lines.append(line)
        return "\n".join(lines)

    cells: List[Dict] = [
        _md_cell("""
# FurLift — Zero-Cost Client-Side ML Fundraising, Photo Uplift & Sponsor Anti-Abuse Engine
**PetFinder.my - AI Fur Good (Kaggle Research Hackathon)**

This self-contained, offline-compatible Kaggle Notebook trains and rigorously validates **three interconnected machine learning models** that power the live **FurLift Studio** web application (`https://mhc313.github.io/furlift-ai-fur-good/`):

1. **Model 1 — Adoption Long-Stay Risk & Counterfactual Uplift (`petfinder-adoption-prediction`, 14,993 profiles)**
   - Strict **5-fold `GroupKFold(RescuerID)`** preventing rescuer/shelter data leakage.
   - Compares Dummy Prior vs. Regularized Logistic Regression vs. LightGBM + out-of-fold Platt Calibration.
   - Evaluates ROC-AUC, PR-AUC, Brier Score, Expected Calibration Error (ECE), subgroup calibration (Species, Age, Fee, Klang Valley), and counterfactual intervention savings (Vaccination, Deworming, Sterilization, Photo Uplift, Bio Upgrade).
2. **Model 2 — Zero-GPU Pixel-CV Pawpularity Scorer (`petfinder-pawpularity-score`, 9,912 photos)**
   - Extracts **14 deterministic pure-pixel CV features** (128×128 Rec.709 luminance, 4-neighbor Laplacian sharpness, center bokeh ratio, center saliency, border clutter entropy, collage frame detector, HSV saturation, warmth) mirrored identically in browser HTML5 Canvas (`< 1e-5` cross-language parity).
   - Full 5-fold ablation: Mean Baseline vs. Metadata-Only vs. Ridge Pixel-CV vs. Browser-Exported LightGBM Pixel-CV vs. Combined CV+Meta.
3. **Model 3 — Sponsor-Pool Anti-Abuse & Perceptual-Hash (`dHash`) Fraud Guard**
   - Benchmarks Static Velocity Rules vs. Unsupervised Isolation Forest vs. Calibrated LightGBM against 4 adversarial abuse archetypes (rapid click-bots, low-jitter scripts, cropped duplicate-photo `dHash` farming, multi-account bursts) at `<= 1%` false positive rate on genuine supporters.
4. **Zero-Server Browser Bundle Export (`model_bundle.json`)**
   - Compiles all three LightGBM models into compact JSON decision trees preserving internal node values for exact client-side path-based feature attributions — enabling **$0.00 hosting** and **$0.00 / 1,000 MAU ML inference**.
"""),
        _code_cell("""
import os
from pathlib import Path

KAGGLE_ROOT = Path('/kaggle/input')
print('/kaggle/input exists:', KAGGLE_ROOT.exists())
if KAGGLE_ROOT.exists():
    for dirpath, dirnames, filenames in os.walk(str(KAGGLE_ROOT), followlinks=True):
        depth = len(Path(dirpath).relative_to(KAGGLE_ROOT).parts)
        if depth <= 3:
            csvs = [f for f in filenames if f.endswith('.csv')]
            print('  ' * depth + f"- {dirpath} (dirs={len(dirnames)}, csvs={csvs[:5]})")
"""),
        _md_cell("## 1. Deterministic Pixel-Math CV Feature Extractor & 64-Bit Perceptual `dHash`"),
        _code_cell(_flatten(cv_code)),
        _md_cell("## 2. Compact LightGBM JSON Exporter & Exact Path Attribution Evaluator"),
        _code_cell(_flatten(tree_code)),
        _md_cell("## 3. Malaysian Shelter Unit Economics & Cost per 1,000 Active Users"),
        _code_cell(_flatten(econ_code)),
        _md_cell("## 4. Official PetFinder.my Data Loader (Auto-Detects `/kaggle/input/petfinder-ai-fur-good`)"),
        _code_cell(_flatten(loader_code)),
        _md_cell("## 5. End-to-End 5-Fold Leakage-Free Training, Calibration, Ablation & Export"),
        _code_cell(_flatten(pipe_code)),
        _md_cell("## 6. Execute Full Pipeline & Inspect Validation Summary"),
        _code_cell("""
from IPython.display import display, Image as IPyImage

OUT_DIR = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')
bundle_path = OUT_DIR / 'model_bundle.json'
summary_path = OUT_DIR / 'validation_summary.json'
chart_path = OUT_DIR / 'furlift_validation_dashboard.png'

summary = run_pipeline(
    data_dir=str(KAGGLE_ROOT) if KAGGLE_ROOT.exists() else None,
    bundle_out=bundle_path,
    summary_out=summary_path,
    chart_out=chart_path,
    max_paw_images=None,  # Full 9,912 photos on Kaggle CPU (~25-40s with 4 threads)
)
if KAGGLE_ROOT.exists():
    assert summary['data_source'] == 'petfinder_official_kaggle_data', (
        f"Expected official Kaggle data under /kaggle/input, got {summary['data_source']}"
    )

print('Data source used:', summary['data_source'])
print(f"Exported browser model bundle size: {summary['bundle_size_bytes'] / 1024:.1f} KB")
print('\\n--- Model 1: Adoption Long-Stay Risk (5-Fold RescuerID GroupKFold) ---')
display(pd.DataFrame(summary['validation']['adoption_long_stay']['baselines']).T)
print('\\n--- Model 1: Subgroup Calibration & Error Analysis ---')
display(pd.DataFrame(summary['validation']['adoption_long_stay']['subgroups']))
print('\\n--- Model 1: Counterfactual Micro-Sponsorship ROI ---')
display(pd.DataFrame(summary['validation']['adoption_long_stay']['counterfactuals']))
print('\\n--- Model 2: Zero-GPU Pawpularity 5-Fold Ablation ---')
display(pd.DataFrame(summary['validation']['pawpularity_cv']['ablation']).T)
print('\\n--- Model 3: Sponsor-Pool Anti-Abuse Benchmarks ---')
display(pd.DataFrame(summary['validation']['anti_abuse_guard']['baselines']).T)
print('Archetype Recall @ <=1% FPR:', summary['validation']['anti_abuse_guard']['archetype_recall'])
print('Sponsor Pool Simulation:', summary['validation']['anti_abuse_guard']['sponsor_pool_simulation'])
print('\\n--- Unit Economics per 1,000 Monthly Active Users ---')
display(pd.Series(summary['economics_baseline_1k_mau']).to_frame('Value'))
"""),
        _md_cell("## 7. Validation Dashboard Visualization"),
        _code_cell("""
from IPython.display import Image as IPyImage, display
display(IPyImage(filename=str(chart_path)))
"""),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    build_kaggle_notebook(root, root / "notebooks" / "furlift_ds_pipeline.ipynb")
    print("Generated notebooks/furlift_ds_pipeline.ipynb")
