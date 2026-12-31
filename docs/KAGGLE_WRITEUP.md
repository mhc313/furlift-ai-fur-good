# FurLift Studio: Zero-Cost Client-Side AI Fundraising, Photo Uplift & Anti-Bot Sponsor Protection for PetFinder.my

**Live Working Demo:** https://mhc313.github.io/furlift-ai-fur-good/  
**Public Source Code (MIT License):** https://github.com/mhc313/furlift-ai-fur-good  
**Public Kaggle Notebook (Version 2 — Official Data):** https://www.kaggle.com/code/mhc123123/furlift-studio-zero-cost-ml-fundraising-pipeline  
**Demo Video (<= 3 min):** _[Insert unlisted/public YouTube link before final submission]_

---

## 1. The Fundraising Problem: The Malaysian Shelter Long-Stay Cost Trap

Across **14,993 historical PetFinder.my adoption listings**, **27.99%** of pets remain unadopted past 100 days (`AdoptionSpeed = 4`), rising to **42.71%** for adult pets (7–36 months) and **35.05%** outside Klang Valley. Each long-stay animal costs Malaysian shelters and solo rescuers **RM 145–430/month** in food, litter, and clinic care, yet traditional donation pages attract funds toward fast-adopted puppies and kittens. Meanwhile, resource-strapped rescues cannot pay recurring GPU hosting or LLM token bills, and brand-matched social campaigns lose sponsor budgets to rapid click-bots and duplicate photo re-uploads.

**FurLift Studio** is a purely digital, zero-server fundraising platform that compiles **three LightGBM models trained on official PetFinder.my data** into a single **116.3 KB (`119,092`-byte) JSON bundle** executing **100% client-side in the user's browser**—delivering **US$0.00 hosting** and **US$0.00 ML inference cost per 1,000 active users**.

---

## 2. Revenue Model, Fund Routing & Simulated Hooks

FurLift connects **three digital fundraising engines** built for Malaysian payment rails (**DuitNow QR / FPX** ~1.5% gateway fee, or Stripe Malaysia):

1. **PawCard Pro (Premium Feature — Pet Owners & Rescuers Pay RM 9 / ~US$2.02):**
   Everyday pet parents and rescuers upload any pet photo to run instant browser-side Pixel-CV scoring (`< 30 ms`), get actionable photo fixes, apply a **1-click Canvas auto-enhancer** with real ML re-scoring, and design a **900×1125 PawCard Poster**. Basic scoring and watermarked previews are free; paying **RM 9** unlocks HD watermark-free PNG export plus a genuinely useful **12-month Pet Vaccine & Deworming Care Calendar (`.ics`)**—funding ~7 shelter meals.
2. **Urgency-Matched Micro-Sponsorships (Donors Fund Verifiable RM 25–120 Milestones):**
   Model 1's calibrated `P(Long-Stay)` prioritizes overlooked high-risk rescues for concrete shelter care milestones (**Deworming RM 25**, **Core Vaccination RM 45**, **Subsidized Spay/Neuter RM 120**), while guiding rescuers through zero-cost, unconfounded listing upgrades (**AI Photo Coach** and **Structured Care Bio**) that measurably cut predicted long-stay risk.
3. **Bot-Protected Brand-Matched Meal Pool (Pet Brands Pay RM 1.00 / Verified Action):**
   Pet-food brands and vet clinics fund monthly meal pools (e.g., RM 5,000) unlocked by verified community photo-coaching and poster-sharing actions, protected against click-farms and duplicate photo uploads.

**Transparent Fund Split:** Every user checkout routes **85% directly to the designated Malaysian shelter or verified rescuer** and **15% to PetFinder.my platform operations** after gateway fees.

**Explicit Disclosure of Simulated Hooks:** In the live public demo, DuitNow QR / FPX checkouts, split receipts, and the RM 5,000 sponsor meal pool counter are **simulated sandbox hooks (`[SANDBOX]`)** so judges can test all flows without real money. Production integration replaces the sandbox button with a standard Malaysian FPX/DuitNow or Stripe webhook recording settled splits. FurLift performs **zero scraping or automated requests** against live PetFinder.my pages or APIs.

---

## 3. Data Science & Modeling Results (Official PetFinder.my Data)

All models are trained end-to-end in our attached public Kaggle Notebook (`Version 2`, `scriptVersionId=390805790`) on **14,993 official Adoption Prediction profiles** (with Google NLP sentiment JSONs) and **9,912 official Pawpularity JPG photos**, plus documented synthetic adversarial telemetry for anti-abuse stress testing. LightGBM trees are exported with internal node values intact for exact browser-side Saabas path attributions; automated CI tests prove **`< 1e-5` numerical parity** between Python and Node.js and **0-bit parity** on 64-bit perceptual `dHash`.

### Model 1 — Adoption Long-Stay Risk (`P(AdoptionSpeed == 4)`)
- **Validation:** Strict **5-fold `GroupKFold(groups=RescuerID)`** across **5,595 distinct rescuers** (zero rescuer leakage; prevalence `27.99%`).
- **Out-of-Fold Baselines & Calibration:**
  - Dummy Prior: ROC-AUC `0.4732`, PR-AUC `0.2673`, Brier `0.2018`, LogLoss `0.5934`
  - Regularized Logistic Regression: ROC-AUC `0.7038`, PR-AUC `0.4579`, Brier `0.1815`, ECE `0.0173`
  - LightGBM Raw (90 trees, depth 3): ROC-AUC `0.7324`, PR-AUC `0.5028`, Brier `0.1747`, ECE `0.0267`
  - **LightGBM + Platt Calibration (Deployed):** ROC-AUC **`0.7324`** (+0.0286 over Logistic), PR-AUC **`0.5028`** (+0.0449 over Logistic), Brier **`0.1739`**, LogLoss **`0.5230`**, ECE **`0.00515`** (5.2× tighter calibration than raw trees; export parity error `2.14e-06`).
- **Subgroup Calibration & Honest Confounding Discovery:**
  - Stable discrimination across Dogs (`AUC 0.732`, `ECE 0.010`), Cats (`AUC 0.730`, `ECE 0.007`), Klang Valley (`26.6%` long-stay, `ECE 0.005`), and Outside KV (`35.1%` long-stay, `ECE 0.023`). Senior pets (`>36m`, `N=958`) show higher calibration error (`ECE 0.055`), warranting manual shelter triage review.
  - **Critical Observational Confounding Finding:** Across 14,993 real PetFinder.my records, naively flipping `Sterilized=Yes` increases predicted long-stay risk (`+10.56%`) due to **age/tenure selection bias** (young puppies/kittens adopt rapidly before spay age, whereas long-stay adults are sterilized while waiting in shelters). Conversely, unconfounded listing levers deliver strong positive counterfactual lift: **Photo Upgrade (`PhotoAmt -> 5`) cuts long-stay risk by `6.10%` (`7.8 days` / `RM 53.59` boarding saved across 5,934 eligible pets)** and **Care Bio Upgrade cuts risk by `2.81%` (`3.6 days` / `RM 23.90` saved across 6,082 pets)**. FurLift therefore refuses to fabricate causal ROI for veterinary milestones and instead routes vet micro-sponsorships via calibrated long-stay urgency.

### Model 2 — Zero-GPU Pixel-CV Pawpularity Scorer (`9,912` Official Photos)
- **Method:** Extracts **14 deterministic pixel-math features** on a `128×128` grid (luminance, contrast, clipping, HSV saturation, warmth, 4-neighbor Laplacian sharpness, center bokeh ratio, center saliency, gradient density, border clutter entropy, collage seam detector, aspect deviation) mirrored identically in HTML5 Canvas.
- **5-Fold CV Ablation (Honest Real-Data Performance):**
  - Mean Baseline (`mean=38.04`, `std=20.59`): RMSE `20.5919`, Spearman ρ `-0.0127`
  - Metadata-Only (PetFinder's 12 manual tags): RMSE `20.5986`, ρ `+0.0356`
  - **Ridge Pixel-CV (14 zero-GPU pixel features):** RMSE **`20.5585`**, ρ **`+0.0563`** (outperforms both Mean and PetFinder's 12 human tags at $0.00 cost!)
  - **Browser LightGBM Pixel-CV (Deployed):** RMSE `20.5906`, ρ `+0.0526` (export parity `6.63e-06`)
  - Combined Pixel-CV + Metadata: RMSE `20.5768`, ρ `+0.0593`
- **Honest Error Analysis:** Top features on real photos are `laplacian_sharpness` (`14.0%`), `center_sharpness_ratio` (`11.3%`), and `luma_mean` (`8.6%`). Because Pawpularity variance (`std=20.59`) is heavily driven by high-level semantic cuteness and breed appeal (where GPU Swin/ConvNeXt models reach ~17.5 RMSE), lightweight zero-GPU pixel features yield modest predictive `R²` while reliably quantifying technical photo defects (blur, dark shadows, clutter, collage borders) for interactive photo coaching at **$0.00 server cost**.

### Model 3 — Sponsor-Pool Anti-Abuse & Perceptual `dHash` Fraud Guard
- **Method:** Combines 10 session/behavioral telemetry features with **64-bit box-pooled perceptual `dHash` Hamming distance** against seen campaign images, evaluated on documented synthetic telemetry spanning normal supporters, fast shelter volunteers on shared tablets, and 4 adversarial attack profiles.
- **5-Fold StratifiedKFold Benchmarks:** Static Velocity Rules (`PR-AUC 0.6509`) → Unsupervised Isolation Forest (`PR-AUC 0.9648`) → **LightGBM + `dHash` Guard (`ROC-AUC 0.9997`, `PR-AUC 0.9988`, `99.9%` recall at `1.02%` FPR)**, reducing RM 5,000 sponsor-pool leakage from `30.0%` unguarded to `0.03%` (**RM 1,498.50 saved per campaign**).

---

## 4. Monthly Hosting & Inference Cost per 1,000 Active Users (MAU)

| Line Item (per 1,000 MAU / Month) | Static Launch Tier (GitHub / CF Pages) | Scale Production Tier (100k MAU + CF Worker Ledger) |
|---|---:|---:|
| Web Hosting & Global CDN | **US$0.00** | US$0.00 |
| ML Inference (All 3 LightGBM + Canvas CV) | **US$0.00** (100% client-side) | **US$0.00** (100% client-side) |
| Payment Webhook / Receipt Ledger | US$0.00 (CF Free: 100k req/day) | US$0.05 ($5/mo ÷ 100) |
| **Total Hosting + Inference Cost / 1k MAU** | **US$0.00** | **US$0.05** |
| Projected Gross Funds Raised (3.2% PawCard RM 9 + 2.4% Micro-Sponsor RM 55 + 420 Meals) | **RM 2,028 (~US$456)** | **RM 2,028 (~US$456)** |
| Payment Gateway Fees (1.5% DuitNow/FPX on checkouts) | −RM 24.12 | −RM 24.12 |
| **Net Distributable Funds / 1k MAU (85% Shelters / 15% Ops)** | **RM 2,004 (US$450)** | **RM 2,004 (US$450)** |
| **Infra Cost % of Raised Funds** | **0.000%** | **0.011%** |

---

## 5. Limitations & Production Roadmap

1. **Semantic Photo Scoring Ceiling:** Adding a quantized 4 MB MobileNetV3-Small ONNX head in WebGL/WASM could narrow the gap to GPU Pawpularity models while staying `$0.00` client-side, at the tradeoff of a larger initial browser download vs. our current `116.3 KB` instant-load bundle.
2. **Causal A/B Verification:** Post-launch shelter pilots should randomize Photo Coach prompts to measure true causal adoption lift rather than relying solely on observational listing correlations.
3. **Edge Verification for Real Sponsor Payouts:** While browser-side anti-abuse scoring gives instant UX feedback at zero cost, live brand-matched payouts should mirror the same `116 KB` JSON model inside a Cloudflare Worker alongside signed per-account daily payout caps.
