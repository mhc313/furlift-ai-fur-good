# FurLift Studio — Zero-Cost Client-Side AI Fundraising Engine for PetFinder.my

[![CI & GitHub Pages](https://github.com/mhc313/furlift-ai-fur-good/actions/workflows/ci-and-pages.yml/badge.svg)](https://github.com/mhc313/furlift-ai-fur-good/actions/workflows/ci-and-pages.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)

**Live Zero-Cost Web App:** https://mhc313.github.io/furlift-ai-fur-good/  
**Competition:** [Kaggle — PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good)  
**Target Tracks:** Main Track ($35k) • Budget Deployment Award ($5k) • Premium Feature Award ($5k) • Community Engagement Award ($5k)

---

## Why FurLift?

Malaysian animal shelters and solo street rescuers face a compounding **"Long-Stay Cost Trap"**: adult, dark-coated, unvaccinated, or under-photographed pets sit unadopted for 100+ days (`AdoptionSpeed = 4`), draining RM 145–430/month per animal while donations cluster around cute, already-popular listings. Meanwhile, shelters cannot afford recurring cloud GPU or LLM API bills.

**FurLift** solves both fundraising conversion and operating cost with **three interconnected LightGBM models compiled into a 119.5 KB static JSON bundle** that runs **100% client-side in the user's browser** (`$0.00` hosting + `$0.00 / 1,000 MAU` ML inference):

1. **PawCard Pro & AI Photo Coach (Premium Feature — RM 9 / ~US$2)**
   - Extracts **14 deterministic pure-pixel CV features** + a **64-bit perceptual `dHash`** from any uploaded pet photo in `< 30 ms` on HTML5 Canvas, predicts its **Pawpularity Score (1–100)** with exact LightGBM path-based feature attributions, runs a **1-click pixel auto-enhancer** with live before/after ML re-scoring, and generates a studio **PawCard Pro PNG Poster + 12-month `.ics` Vaccine & Care Calendar**.
   - Free watermarked preview; **RM 9** unlock removes watermarks and sends **85% directly to the designated Malaysian shelter** and **15% to PetFinder.my platform operations**.
2. **Shelter Triage & Counterfactual Micro-Sponsorship Hub (Model-Driven Donations)**
   - Scores any PetFinder.my listing using a **5-fold `GroupKFold(RescuerID)` LightGBM + Platt Calibrated** Long-Stay Risk model (`P(AdoptionSpeed == 4)`).
   - Converts missing listing/medical factors into **verifiable micro-sponsorship milestones** (Core Vaccination RM 45, Deworming RM 25, Spay/Neuter RM 120, plus free AI Photo/Bio upgrades) displaying counterfactual risk drop, expected boarding days saved, and shelter RM ROI.
3. **Community Pledge & Perceptual-Hash Anti-Bot Guard (Sponsor-Matched Meals)**
   - Protects brand-funded RM 1.00/meal community campaigns using a **LightGBM behavioral fraud classifier + 64-bit `dHash` duplicate-photo detector** calibrated at `<= 1%` false positive rate on genuine supporters (including fast shelter volunteers on shared clinic tablets).

---

## Architecture & Exact Python ↔ Browser JS Parity

```text
Kaggle Notebook (Python / LightGBM / PIL)
 ├── Model 1: Adoption Long-Stay Risk (5-fold RescuerID GroupKFold + Platt Calibration)
 ├── Model 2: Pixel-CV Pawpularity Regressor (14 deterministic 128x128 pixel features)
 └── Model 3: Sponsor-Pool Anti-Abuse Guard (Behavioral + 64-bit dHash distance)
          │
          ▼  (exports compact 119.5 KB JSON with internal node values)
   web/assets/model_bundle.json
          │
          ▼  (100% browser execution — < 1e-5 float parity & 0-bit dHash parity verified in CI)
   GitHub Pages Static Web App (web/index.html + ml_engine.js + cv_extractor.js + anti_abuse.js)
```

---

## Reproducing Locally & 1-Click Kaggle Official Data Refit

### Run Locally (CPU Only — No GPU Needed)

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m furlift.pipeline
PYTHONPATH=src python -m furlift.build_notebook
PYTHONPATH=src python tests/test_pipeline_and_parity.py
node --test tests/js_engine.test.mjs
```

Preview the static web app locally:

```bash
python -m http.server 8000 --directory web
# Open http://127.0.0.1:8000
```

### Refit on Official PetFinder.my Kaggle Data (`14,993` Profiles + `9,912` Photos)

1. Upload `notebooks/furlift_ds_pipeline.ipynb` to Kaggle and attach the **`PetFinder.my - AI Fur Good`** competition dataset (`/kaggle/input/petfinder-ai-fur-good/`).
2. Run **Run All** (runs offline on Kaggle CPU in ~2–4 minutes with zero internet needed).
3. The notebook automatically detects `/kaggle/input/petfinder-ai-fur-good/`, sets `"data_source": "petfinder_official_kaggle_data"`, computes real 5-fold `GroupKFold(RescuerID)` and Pawpularity image-CV metrics, and saves `/kaggle/working/model_bundle.json`.
4. Replace `web/assets/model_bundle.json` with the Kaggle-exported file and push — GitHub Actions automatically verifies Python↔JS parity and deploys the updated live app to GitHub Pages.

---

## Compliance & Licensing

- **Zero live scraping:** FurLift never scrapes, crawls, or sends automated requests to PetFinder.my.
- **Purely digital fundraising:** No physical inventory, warehousing, or shipping logistics.
- **Transparent simulation:** DuitNow QR / FPX checkout and sponsor payout receipts in the live demo are clearly labeled `[SANDBOX]` and structured for drop-in production webhook integration.
- **Open Source:** Released under the **MIT License** (`LICENSE`), permitting unrestricted nonprofit and commercial use by PetFinder.my, shelters, and rescuers.
