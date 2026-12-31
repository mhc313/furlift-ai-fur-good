# FurLift Studio — Zero-Cost Client-Side AI Fundraising Engine for PetFinder.my

[![CI & GitHub Pages](https://github.com/mhc313/furlift-ai-fur-good/actions/workflows/ci-and-pages.yml/badge.svg)](https://github.com/mhc313/furlift-ai-fur-good/actions/workflows/ci-and-pages.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)

- **Live Zero-Cost Web App:** https://mhc313.github.io/furlift-ai-fur-good/
- **Walkthrough Demo Video (2:32):** https://youtu.be/6tGTz38-nZo
- **Public Kaggle Notebook (Official 14,993 + 9,912 Data Run):** https://www.kaggle.com/code/mhc123123/furlift-studio-zero-cost-ml-fundraising-pipeline
- **Competition:** [Kaggle — PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)
- **Target Tracks:** Main Track ($35k) • Budget Deployment Award ($5k) • Premium Feature Award ($5k) • Community Engagement Award ($5k)

---

## Verified Official PetFinder.my Data Benchmarks (`Version 2`, `scriptVersionId=390805790`)

The live web app (`web/assets/model_bundle.json`, **116.3 KB**) runs weights trained directly on Kaggle's official **14,993 Adoption Prediction profiles** (across 5,595 rescuers, with NLP sentiment JSONs) and **9,912 Pawpularity JPG photos**:

| Model | Validation Scheme | Official Kaggle Result | Live Product Role |
|---|---|---|---|
| **Model 1: Adoption Long-Stay Risk** (`P(AdoptionSpeed == 4)`) | 5-Fold `GroupKFold(RescuerID)` (`N=14,993`, `5,595` rescuers) | **ROC-AUC `0.7324`** (+0.0286 vs. Logistic), **PR-AUC `0.5028`**, Brier `0.1739`, **Platt ECE `0.00515`** | Prioritizes overlooked long-stay rescues for RM 25–120 shelter care milestones; identifies `PhotoAmt` (`-6.10%` risk) & `DescWords` (`-2.81%`) uplift while guarding against `Sterilized` selection bias |
| **Model 2: Zero-GPU Pixel-CV Pawpularity** | 5-Fold KFold (`N=9,912` real JPGs) | **Ridge Pixel-CV RMSE `20.5585`** (`ρ=+0.0563`) & Browser LGBM `20.5906` — both beat Mean (`20.5919`) and PetFinder's 12 human metadata tags (`20.5986`) at `$0.00` cost | Instant `<30 ms` in-browser photo quality coaching, 1-click pixel auto-enhancer with live ML re-scoring, and RM 9 **PawCard Pro** HD poster + 12-month `.ics` care calendar |
| **Model 3: Anti-Abuse & `dHash` Fraud Guard** | 5-Fold StratifiedKFold (`N=4,500` documented synthetic adversarial log) | **PR-AUC `0.9988`** vs. Static Rules `0.6509` & Isolation Forest `0.9648`; **`99.9%` recall @ `1.02%` FPR** | Shields RM 5,000 brand-matched meal pools from click-bots and duplicate/cropped photo re-uploads (cutting simulated leakage from `30%` to `0.03%`) |

**Operating Cost per 1,000 Active Users:** **US$0.00** hosting (GitHub/Cloudflare Pages) + **US$0.00** ML inference (100% browser execution; `< 1e-5` Python↔JS numerical parity & 0-bit `dHash` parity verified in CI).

---

## Reproducing Locally

```bash
pip install -r requirements.txt
PYTHONPATH=src python tests/test_pipeline_and_parity.py
node --test tests/js_engine.test.mjs
python -m http.server 8000 --directory web
```

To retrain on the official Kaggle dataset locally (if downloaded), pass `--data-dir <path>` to `python -m furlift.pipeline`, or run `notebooks/furlift_ds_pipeline.ipynb` directly on Kaggle.

---

## Compliance & Licensing

- **Zero live scraping:** FurLift never scrapes, crawls, or queries live PetFinder.my endpoints.
- **Purely digital fundraising:** No physical goods, warehousing, or logistics.
- **Transparent sandbox hooks:** DuitNow QR / FPX checkouts and sponsor receipts are explicitly badged `[SANDBOX]`.
- **Open Source:** MIT License (`LICENSE`) permitting unrestricted commercial and nonprofit use.
