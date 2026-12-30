# FurLift Studio: Zero-Cost Client-Side AI Fundraising, Photo Uplift & Anti-Bot Sponsor Protection for PetFinder.my

**Live Working Demo:** https://mhc313.github.io/furlift-ai-fur-good/  
**Public Source Code (MIT License):** https://github.com/mhc313/furlift-ai-fur-good  
**Attached Kaggle Notebook:** `notebooks/furlift_ds_pipeline.ipynb`  
**Demo Video (<= 3 min):** _[Insert unlisted/public YouTube link before final submission]_

---

## 1. The Fundraising Problem: The Malaysian Shelter Long-Stay Cost Trap

Malaysian animal shelters (e.g., PAWS Selangor, SPCA Selangor, FurryKids Safehaven) and hundreds of solo street rescuers face two structural barriers to sustainable online fundraising:

1. **Misallocated donations & the Long-Stay Cost Trap:** Unadopted adult, dark-coated, unvaccinated, or poorly photographed pets remain in shelter care past 100 days (`AdoptionSpeed = 4`), costing **RM 145–430/month** each in food, litter, and clinic bills. Yet traditional "please donate" pages attract gifts toward cute puppies and kittens who already adopt quickly.
2. **Prohibitive AI operating costs & sponsor bot drain:** Resource-strapped shelters cannot pay monthly GPU hosting or LLM token bills, and brand-matched social fundraising campaigns quickly lose sponsor budgets to rapid click-bots and repeated photo uploads.

**FurLift Studio** is a purely digital, zero-server fundraising platform that compiles **three interconnected LightGBM models** into a single **119.5 KB JSON bundle** running **100% inside the user's browser**—yielding **$0.00 hosting** and **$0.00 ML inference cost per 1,000 active users**.

---

## 2. How Money Flows (Who Pays, Splits, and Simulated Hooks)

FurLift combines **three concrete digital revenue engines** designed around Malaysian payment rails (**DuitNow QR / FPX** ~1.5% gateway fee, optional Stripe Malaysia):

1. **PawCard Pro (Premium Feature — Pet Owners & Rescuers Pay RM 9 / ~US$2.02):**
   Regular pet owners and rescuers upload any pet photo to receive an instant in-browser **Pawpularity Score (1–100)**, explainable CV coaching tips, a **1-click pixel auto-enhancer** with live ML re-scoring, and a shareable **900×1125 PawCard Poster**. Basic scoring and watermarked previews are free; paying **RM 9** unlocks HD watermark-free posters plus a genuinely useful **12-month Pet Vaccine & Deworming Care Calendar (`.ics`)**—funding ~7 shelter meals.
2. **Counterfactual Micro-Sponsorships (Donors Fund Verifiable RM 25–120 Milestones):**
   Instead of generic donation prompts, our Adoption Long-Stay model turns missing medical or listing gaps into concrete, ROI-backed milestones: **Deworming & Tick Shield (RM 25)**, **Core Vaccination (RM 45)**, and **Subsidized Spay/Neuter (RM 120)**, alongside free AI Photo and Care Bio upgrades—showing predicted risk reduction and shelter boarding Ringgit saved.
3. **Bot-Protected Sponsor-Matched Meal Pool (Pet Brands Pay RM 1.00 / Verified Action):**
   Pet-food brands and clinics fund monthly meal pools (e.g., RM 5,000) unlocked by verified community photo-coaching and poster-sharing actions, mathematically shielded from click-farms and duplicate image uploads.

**Transparent Fund Routing:** Every user checkout clearly displays a **85% Designated Shelter / Verified Rescuer — 15% PetFinder.my Platform Operations** split after payment gateway fees.

**Explicit Disclosure of Simulated Hooks:** In the live public demo, DuitNow QR / FPX checkouts, split receipts, and the RM 5,000 sponsor meal pool counter are **simulated sandbox hooks** (`[SANDBOX]`) so judges can test end-to-end flows with no real payment credentials. Production deployment swaps the sandbox button for a standard Malaysian FPX/DuitNow or Stripe Checkout webhook writing settled splits to a lightweight ledger. FurLift performs **zero scraping or automated requests** against live PetFinder.my endpoints.

---

## 3. Data Science & Modeling Architecture (Verified End-to-End)

All three models are trained in `notebooks/furlift_ds_pipeline.ipynb` (auto-detecting `/kaggle/input/petfinder-ai-fur-good/` with 14,993 Adoption profiles and 9,912 Pawpularity photos when executed on Kaggle, with a clearly tagged `calibrated_synthetic_benchmark` fallback for local/CI verification). Every LightGBM tree is exported with **internal node values intact**, enabling **exact Saabas path-based local feature attributions** in JavaScript. Automated CI tests confirm **`< 1e-5` numerical parity** between Python and Node.js across all three models and **0-bit parity** on 64-bit perceptual `dHash`.

### Model 1 — Adoption Long-Stay Risk (`P(AdoptionSpeed == 4)`) & Counterfactual ROI
- **Validation Scheme:** Strict **5-fold `GroupKFold(groups=RescuerID)`** so profiles from the same shelter/rescuer never leak across train and validation folds.
- **Baselines & Calibration (Calibration Benchmark Run; replace directly with Kaggle output upon competition run):**
  - Dummy Prior: ROC-AUC `0.4674`, Brier `0.1497`, LogLoss `0.4765`
  - Regularized Logistic Regression: ROC-AUC `0.7541`, Brier `0.1278`, ECE `0.0079`
  - LightGBM Raw (90 trees, depth 3): ROC-AUC `0.7552`, Brier `0.1289`, ECE `0.0159`
  - **LightGBM + Out-of-Fold Platt Calibration (Deployed):** ROC-AUC **`0.7552`**, Brier **`0.1285`**, LogLoss `0.4101`, ECE **`0.0034`** (4.6× tighter calibration than raw trees).
- **Subgroup Error Analysis:** Verified across 9 operational slices (Dogs AUC `0.746` / ECE `0.0096`; Cats AUC `0.758` / ECE `0.0096`; Klang Valley AUC `0.751`; Outside KV AUC `0.765`). Honest gap identified: Senior pets (`>36m`, 49.3% long-stay rate) show higher calibration error (`ECE = 0.0464`) due to smaller sample size (`N=412`), flagging seniors for dedicated shelter manual review.

### Model 2 — Zero-GPU Pixel-CV Pawpularity Scorer
- **Method:** Extracts **14 deterministic pixel-math features** on a `128×128` grid (Rec.709 luminance mean/std, shadow/highlight clipping, HSV saturation, R/B warmth, 4-neighbor Laplacian sharpness, center-to-border bokeh sharpness ratio, center luminance saliency, gradient edge density, 16-bin border clutter entropy, outer-frame/seam collage detector, and aspect deviation) mirrored identically in HTML5 Canvas.
- **5-Fold CV Ablation (RMSE ↓ / Spearman ρ ↑):**
  - Mean Baseline: RMSE `14.651` / ρ `-0.053`
  - Metadata-Only (12 binary flags): RMSE `11.351` / ρ `0.590`
  - Ridge Pixel-CV: RMSE `10.082` / ρ `0.702`
  - **Browser LightGBM Pixel-CV (Deployed — zero manual tags needed):** RMSE **`9.781`** / MAE `7.860` / R² `0.554` / ρ **`0.725`**
  - Combined Pixel-CV + Metadata: RMSE `9.577` / ρ `0.739`
- **Live Uplift Verification:** When a user clicks *1-Click Auto-Enhance*, FurLift applies adaptive gamma, warmth, center clarity sharpening, and peripheral clutter softening in Canvas, then **re-extracts all 14 CV features and re-runs LightGBM** to prove actual score movement on fresh photos.

### Model 3 — Sponsor-Pool Anti-Abuse & Perceptual `dHash` Fraud Guard
- **Method:** Combines 10 behavioral/session telemetry features (inter-click timing, cadence jitter CV, pointer entropy, dwell time, velocity, device account reuse) with **64-bit box-pooled perceptual `dHash` Hamming distance** against seen campaign photos. Includes realistic fast shelter volunteers on shared tablets alongside 4 adversarial archetypes (rapid click-bots, low-jitter scripts, cropped duplicate-photo farms, multi-account bursts).
- **5-Fold StratifiedKFold Benchmarks:**
  - Static Velocity Rules: ROC-AUC `0.8220`, PR-AUC `0.6509`
  - Unsupervised Isolation Forest: ROC-AUC `0.9883`, PR-AUC `0.9648`
  - **Calibrated LightGBM + `dHash` Guard (Deployed):** ROC-AUC **`0.9997`**, PR-AUC **`0.9988`**, achieving **`99.9%` fraud recall at `1.02%` false positive rate** (`threshold = 0.0683`), cutting RM 5,000 sponsor-pool leakage from `30.0%` unguarded down to `0.03%` (**RM 1,498.50 saved per campaign**).

---

## 4. Operating Cost & Margin per 1,000 Monthly Active Users (MAU)

| Component (per 1,000 MAU / Month) | Static Launch Tier (GitHub / Cloudflare Pages) | High-Scale Production Tier (100k MAU + CF Workers Ledger) |
|---|---:|---:|
| Web Hosting & Global CDN | **US$0.00** | US$0.00 |
| ML Inference (All 3 LightGBM + Canvas CV) | **US$0.00** (100% client-side) | **US$0.00** (100% client-side) |
| Optional Payment Webhook / Receipt Ledger | US$0.00 (CF Workers Free: 100k req/day) | US$0.05 ($5/mo ÷ 100) |
| **Total Hosting + Inference Cost / 1k MAU** | **US$0.00** | **US$0.05** |
| Projected Gross Funds Raised (3.2% PawCard RM 9 + 2.4% Micro-Sponsor RM 55 + 420 Sponsor Meals) | **RM 2,028 (~US$456)** | **RM 2,028 (~US$456)** |
| Payment Gateway Fees (1.5% DuitNow/FPX on checkouts) | −RM 24.12 | −RM 24.12 |
| **Net Distributable Funds / 1k MAU (85% Shelters / 15% Ops)** | **RM 2,004 (US$450)** | **RM 2,004 (US$450)** |
| **Infra Cost as % of Funds Raised** | **0.000%** | **0.011%** |

---

## 5. Honest Limitations & Production Path

1. **Observational vs. Causal Counterfactuals:** Model 1 estimates counterfactual risk reduction from historical observational correlations (e.g., vaccinated listings adopt faster than unvaccinated ones). Unmeasured confounders (shelter marketing effort, vet access) mean real-world uplift should be A/B tested with partner shelters after launch rather than treated as guaranteed causal lift.
2. **Real-Data Refit Workflow:** Local CI uses a transparently labeled schema-aligned benchmark; executing the attached Kaggle Notebook once against `/kaggle/input/petfinder-ai-fur-good/` automatically refits and exports the exact 119 KB `model_bundle.json` on all 14,993 Adoption records and 9,912 Pawpularity photos with zero frontend code edits.
3. **Production Security Hardening:** Client-side anti-abuse scoring provides instant UX feedback and zero-cost pre-filtering, but production brand-matched payouts must mirror the same tiny JSON tree inside an edge Cloudflare Worker alongside signed per-account payout caps so attackers cannot bypass browser JS.
