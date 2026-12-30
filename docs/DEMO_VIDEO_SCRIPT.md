# FurLift Studio — 2:45 Demo Video Script & Shot List (<= 3:00 Kaggle Requirement)

**Target Runtime:** 2 minutes 40 seconds (strictly under the 3:00 maximum)  
**Style:** Straightforward screen recording + clear voiceover (per rubric: *"flashy editing earns no extra points"*).

---

## Shot-by-Shot Walkthrough

### [0:00 – 0:25] Hook, Problem & Zero-Cost Architecture
- **Visual:** Open live app `https://mhc313.github.io/furlift-ai-fur-good/`. Highlight the top telemetry ribbon (`Infra & ML Inference: US$0.00 / 1,000 MAU`, `119.5 KB Bundle`, `Zero Scraping • MIT`).
- **Voiceover:** "Malaysian animal shelters face a painful long-stay trap: adult, unvaccinated, or dark-lit rescue pets sit unadopted past 100 days costing RM 150 to 430 a month, while shelters cannot afford cloud GPU or LLM API bills. FurLift solves both with three LightGBM models compiled into a 120-kilobyte JSON bundle running 100% locally inside the user's browser at zero server and zero inference cost."

### [0:25 – 1:10] Studio 1 — PawCard Pro & Live Pixel-CV Photo Coach
- **Visual:** Start on **Tab 1 (`PawCard Pro & Photo Coach`)**. Click a real local JPG dog/cat photo via `<input type="file">` (showing it works on fresh inputs!). Show the instant Pawpularity Score, 64-bit `dHash`, actionable tips, and exact LightGBM path attributions. Click **1-Click AI Auto-Enhance & Re-Score** and point to the live Before vs. After score delta. Then click **Unlock HD PawCard Pro — RM 9 (Sandbox DuitNow QR)** showing watermark removal, transparent **85% Shelter / 15% PetFinder.my Ops** receipt, Poster PNG download, and 12-Month Care Calendar `.ics` export.
- **Voiceover:** "First, PawCard Pro gives everyday pet parents and rescuers a reason to pay RM 9—about two US dollars. Dropping any fresh photo computes 14 deterministic pixel-CV features and a 64-bit perceptual dHash on HTML5 Canvas in under 30 milliseconds, scoring Pawpularity with exact tree-path explanations. One click enhances exposure, warmth, and subject focus and re-runs the real model. Unlocking HD removes the preview watermark, exports a 12-month vaccine calendar, and routes 85% directly to the shelter."

### [1:10 – 1:45] Studio 2 — Shelter Triage & Counterfactual Micro-Sponsorship
- **Visual:** Switch to **Tab 2 (`Shelter Triage & Micro-Sponsorship`)**. Show **Kopi** (high-risk unvaccinated adult kampung dog) with calibrated Long-Stay Risk % and boarding cost in RM. Point to the counterfactual milestone cards (`Core Vaccination RM 45`, `Spay/Neuter RM 120`, `AI Photo Upgrade RM 0`). Click **Fund RM 45 (Sandbox)** -> show the DuitNow sandbox split receipt and watch the Long-Stay Risk % drop live!
- **Voiceover:** "Second, Shelter Triage uses our 5-fold RescuerID-grouped LightGBM model with Platt calibration to quantify long-stay risk and convert missing medical steps into ROI-backed micro-sponsorships. Instead of asking vaguely for donations, donors fund Kopi's RM 45 vaccination bundle, see the transparent 85/15 shelter split, and immediately see Kopi's predicted long-stay risk drop."

### [1:45 – 2:15] Studio 3 — Community Pledge & Perceptual `dHash` Anti-Bot Guard
- **Visual:** Switch to **Tab 3 (`Community Pledge & Anti-Bot Guard`)**. Click **Submit Verified Photo Pledge** once -> turns green (`VERIFIED`, RM 1.00 sponsor meal unlocked). Click it a second time with the same photo -> immediately turns red (`QUARANTINED (DUPLICATE PHOTO)`, `dHash Hamming = 0`). Then click **Headless Rapid Click-Bot** -> blocked by the `<= 1% FPR` LightGBM gate, incrementing *Abuse Blocked (RM Saved)*.
- **Voiceover:** "Third, brand-matched meal campaigns fail if click-farms drain the budget. Submitting a genuine photo unlocks a RM 1 sponsor meal, but re-uploading the same image is instantly quarantined via 64-bit perceptual dHash, and rapid click-bots are caught at 99.9% recall with a 1% false-positive ceiling that protects legitimate shelter volunteers."

### [2:15 – 2:40] Studio 4 — Public Kaggle Notebook, Benchmarks & $0.00 / 1k MAU Economics
- **Visual:** Switch to **Tab 4 (`Data Science & Unit Economics`)**. Briefly scroll the 5-fold CV tables, Subgroup Calibration table, and adjust the MAU slider from `1,000` to `10,000` showing `Hosting + AI / 1k MAU = $0.00` vs. thousands of RM raised for shelters. Flash the public Kaggle Notebook (`notebooks/furlift_ds_pipeline.ipynb`) and validation dashboard PNG.
- **Voiceover:** "Everything is backed by our open-source MIT Kaggle Notebook with leakage-free GroupKFold validation, ablation tables, subgroup calibration checks, and verified Python-to-JavaScript parity under 1e-5—delivering zero-cost, sustainable digital fundraising for PetFinder.my."
