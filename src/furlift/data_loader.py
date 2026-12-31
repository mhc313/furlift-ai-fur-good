"""Data loaders for FurLift supporting official PetFinder.my Kaggle archives and local CI benchmarks.

Explicitly distinguishes real Kaggle competition data (`petfinder_official_kaggle_data`)
from the local schema-aligned calibration benchmark (`calibrated_synthetic_benchmark`)
so data provenance is always transparent and verifiable.
"""

from __future__ import annotations

import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .cv_features import (
    CV_FEATURE_NAMES,
    extract_cv_features_from_image,
    extract_cv_features_from_rgb128,
    synthesize_pet_photo_rgb128,
)

ADOPTION_FEATURE_NAMES: List[str] = [
    "Type",
    "Age",
    "AgeLog",
    "IsMixedBreed",
    "Gender",
    "MaturitySize",
    "FurLength",
    "VaccinatedScore",
    "DewormedScore",
    "SterilizedScore",
    "HealthSeverity",
    "Quantity",
    "Fee",
    "FeeLog",
    "IsKlangValley",
    "PhotoAmt",
    "VideoAmt",
    "HasName",
    "DescWords",
    "SentimentScore",
    "IsDarkCoat",
]

PAWPULARITY_META_COLS: List[str] = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]

ANTI_ABUSE_FEATURE_NAMES: List[str] = [
    "min_inter_click_ms",
    "cadence_cv",
    "pointer_entropy",
    "dhash_min_hamming",
    "actions_last_5m",
    "actions_last_24h",
    "unique_pet_ratio",
    "dwell_seconds",
    "device_reuse_accounts",
    "scroll_interaction_ratio",
]

POSITIVE_WORDS = {
    "friendly", "gentle", "sweet", "playful", "loving", "affectionate", "vaccinated",
    "healthy", "trained", "litter", "calm", "happy", "smart", "loyal", "adorable",
    "cuddly", "social", "good", "manja", "comel", "sihat", "jinak",
}
NEGATIVE_WORDS = {
    "urgent", "injured", "sick", "abandon", "abandoned", "stray", "shy", "scared",
    "blind", "limp", "mange", "parvo", "malnourished", "trauma", "euthanize", "dumped",
}


def lexical_sentiment_score(text: str) -> float:
    """Deterministic lightweight English/Malay sentiment proxy matching browser JS exactly."""
    if not text:
        return 0.0
    tokens = re.findall(r"[a-zA-Z]+", str(text).lower())
    if not tokens:
        return 0.0
    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    return round(max(-1.0, min(1.0, (pos - neg) / math.sqrt(len(tokens) + 4.0))), 4)


def _find_kaggle_paths(data_dir: Optional[str] = None) -> Tuple[Optional[Path], Optional[Path]]:
    """Locate official PetFinder Adoption Prediction and Pawpularity CSV files recursively (symlink-safe)."""
    candidates: List[Path] = []
    if data_dir:
        candidates.append(Path(data_dir))
    env_dir = os.environ.get("FURLIFT_DATA_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        Path("/kaggle/input/competitions/petfinder-ai-fur-good"),
        Path("/kaggle/input/petfinder-ai-fur-good"),
        Path("/kaggle/input"),
    ])

    adopt_csv: Optional[Path] = None
    paw_csv: Optional[Path] = None

    for root in candidates:
        if not root.exists():
            continue
        for dirpath, _dirnames, filenames in os.walk(str(root), followlinks=True):
            if "train.csv" not in filenames:
                continue
            csv_cand = Path(dirpath) / "train.csv"
            try:
                cols = set(pd.read_csv(csv_cand, nrows=2).columns)
            except Exception:
                continue
            if "AdoptionSpeed" in cols and adopt_csv is None:
                adopt_csv = csv_cand
            elif "Pawpularity" in cols and paw_csv is None:
                paw_csv = csv_cand
            if adopt_csv is not None and paw_csv is not None:
                return adopt_csv, paw_csv
    return adopt_csv, paw_csv


def _map_status_score(series: pd.Series) -> pd.Series:
    return series.map({1: 1.0, 2: 0.0, 3: 0.5}).fillna(0.5).astype(np.float64)


def _load_real_adoption_df(adopt_csv: Path) -> pd.DataFrame:
    raw = pd.read_csv(adopt_csv)
    adopt_root = adopt_csv.parent.parent if adopt_csv.parent.name == "train" else adopt_csv.parent
    sent_dir = adopt_root / "train_sentiment"
    if not sent_dir.exists():
        sent_dir = adopt_csv.parent / "train_sentiment"
    print(f"[FurLift] Loaded official PetFinder Adoption CSV: {adopt_csv} ({len(raw)} rows, sentiment_dir_exists={sent_dir.exists()})")
    sent_scores: List[float] = []
    if sent_dir.exists():
        for pet_id, desc in zip(raw["PetID"].astype(str), raw["Description"].fillna("")):
            jf = sent_dir / f"{pet_id}.json"
            if jf.exists():
                try:
                    with jf.open("r", encoding="utf-8") as fh:
                        doc = json.load(fh).get("documentSentiment", {})
                    sent_scores.append(float(doc.get("score", 0.0)))
                    continue
                except Exception:
                    pass
            sent_scores.append(lexical_sentiment_score(desc))
    else:
        sent_scores = [lexical_sentiment_score(d) for d in raw["Description"].fillna("")]

    df = pd.DataFrame()
    df["PetID"] = raw["PetID"].astype(str)
    df["RescuerID"] = raw["RescuerID"].astype(str)
    df["State"] = raw["State"].fillna(41326).astype(int)
    df["Type"] = raw["Type"].fillna(1).astype(np.float64)
    df["Age"] = raw["Age"].fillna(12).clip(0, 255).astype(np.float64)
    df["AgeLog"] = np.log1p(df["Age"])
    df["IsMixedBreed"] = ((raw["Breed1"] == 307) | (raw["Breed2"] > 0)).astype(np.float64)
    df["Gender"] = raw["Gender"].fillna(1).astype(np.float64)
    df["MaturitySize"] = raw["MaturitySize"].replace(0, 2).fillna(2).astype(np.float64)
    df["FurLength"] = raw["FurLength"].replace(0, 1).fillna(1).astype(np.float64)
    df["VaccinatedScore"] = _map_status_score(raw["Vaccinated"])
    df["DewormedScore"] = _map_status_score(raw["Dewormed"])
    df["SterilizedScore"] = _map_status_score(raw["Sterilized"])
    df["HealthSeverity"] = raw["Health"].map({1: 0.0, 2: 1.0, 3: 2.0, 0: 0.5}).fillna(0.0).astype(np.float64)
    df["Quantity"] = raw["Quantity"].fillna(1).clip(1, 20).astype(np.float64)
    df["Fee"] = raw["Fee"].fillna(0).clip(0, 3000).astype(np.float64)
    df["FeeLog"] = np.log1p(df["Fee"])
    df["IsKlangValley"] = raw["State"].isin([41326, 41401]).astype(np.float64)
    df["PhotoAmt"] = raw["PhotoAmt"].fillna(0).clip(0, 30).astype(np.float64)
    df["VideoAmt"] = raw["VideoAmt"].fillna(0).clip(0, 8).astype(np.float64)
    name_clean = raw["Name"].fillna("").astype(str).str.strip().str.lower()
    df["HasName"] = (~name_clean.isin(["", "no name", "noname", "unnamed"])).astype(np.float64)
    df["DescWords"] = raw["Description"].fillna("").astype(str).apply(lambda s: float(len(s.split()))).clip(0, 500)
    df["SentimentScore"] = np.clip(np.asarray(sent_scores, dtype=np.float64), -1.0, 1.0)
    df["IsDarkCoat"] = (raw["Color1"] == 1).astype(np.float64)
    df["AdoptionSpeed"] = raw["AdoptionSpeed"].astype(int)
    df["IsLongStay"] = (df["AdoptionSpeed"] == 4).astype(int)
    return df


def _load_real_pawpularity_df(paw_csv: Path, max_images: Optional[int] = None) -> pd.DataFrame:
    raw = pd.read_csv(paw_csv)
    if max_images is not None and len(raw) > max_images:
        raw = raw.sample(n=max_images, random_state=42).reset_index(drop=True)

    paw_root = paw_csv.parent
    sample_id = str(raw["Id"].iloc[0])
    img_dir = paw_root / "train"
    if not (img_dir / f"{sample_id}.jpg").exists():
        # Symlink-safe search for the real image archive
        for dirpath, _dirnames, filenames in os.walk(str(paw_root), followlinks=True):
            if f"{sample_id}.jpg" in filenames:
                img_dir = Path(dirpath)
                break
    print(f"[FurLift] Loaded official PetFinder Pawpularity CSV: {paw_csv} ({len(raw)} rows, img_dir={img_dir})")

    found_count = 0

    def _extract_one(pet_id: str) -> Tuple[Dict[str, float], int]:
        path = img_dir / f"{pet_id}.jpg"
        if path.exists():
            feats, _ = extract_cv_features_from_image(path)
            return feats, 1
        return {k: 0.0 for k in CV_FEATURE_NAMES}, 0

    ids = raw["Id"].astype(str).tolist()
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        results = list(ex.map(_extract_one, ids))

    cv_rows = [r[0] for r in results]
    found_count = sum(r[1] for r in results)
    print(f"[FurLift] Extracted 14 pixel-CV features from {found_count}/{len(raw)} official Pawpularity JPG photos.")
    cv_df = pd.DataFrame(cv_rows)
    out = pd.concat([raw.reset_index(drop=True), cv_df], axis=1)
    return out


def generate_benchmark_adoption_df(n_rows: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Generate a schema-identical Malaysian PetFinder benchmark dataset for local CI."""
    rng = np.random.default_rng(seed)
    n_rescuers = max(120, n_rows // 14)
    rescuer_ids = [f"RESCUER_{i:04d}" for i in range(n_rescuers)]
    # Power-law shelter/rescuer activity concentration (mimicking PetFinder.my rescuer clusters)
    weights = rng.pareto(1.6, size=n_rescuers) + 0.4
    weights /= weights.sum()
    rescuers = rng.choice(rescuer_ids, size=n_rows, p=weights)
    rescuer_effect = {rid: float(rng.normal(0.0, 0.35)) for rid in rescuer_ids}

    pet_type = rng.choice([1.0, 2.0], size=n_rows, p=[0.54, 0.46])
    age = np.round(np.exp(rng.normal(1.85, 1.15, size=n_rows)) - 1.0).clip(0, 180)
    is_mixed = rng.binomial(1, np.where(pet_type == 1, 0.62, 0.56)).astype(np.float64)
    gender = rng.choice([1.0, 2.0, 3.0], size=n_rows, p=[0.38, 0.48, 0.14])
    maturity = rng.choice([1.0, 2.0, 3.0, 4.0], size=n_rows, p=[0.24, 0.60, 0.14, 0.02])
    fur = rng.choice([1.0, 2.0, 3.0], size=n_rows, p=[0.58, 0.34, 0.08])
    vacc = rng.choice([1.0, 0.0, 0.5], size=n_rows, p=[0.42, 0.45, 0.13])
    deworm = rng.choice([1.0, 0.0, 0.5], size=n_rows, p=[0.56, 0.32, 0.12])
    steril = rng.choice([1.0, 0.0, 0.5], size=n_rows, p=[0.23, 0.65, 0.12])
    health = rng.choice([0.0, 1.0, 2.0], size=n_rows, p=[0.94, 0.05, 0.01])
    qty = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=n_rows, p=[0.74, 0.13, 0.06, 0.04, 0.03])
    has_fee = rng.binomial(1, 0.16, size=n_rows)
    fee = np.where(has_fee == 1, rng.choice([50.0, 100.0, 150.0, 250.0, 400.0], size=n_rows), 0.0)
    states = rng.choice([41326, 41401, 41327, 41336, 41324, 41332], size=n_rows, p=[0.52, 0.24, 0.08, 0.06, 0.06, 0.04])
    is_kv = np.isin(states, [41326, 41401]).astype(np.float64)
    photo_amt = np.round(rng.gamma(2.1, 1.75, size=n_rows)).clip(0, 25)
    video_amt = rng.binomial(1, 0.05, size=n_rows).astype(np.float64)
    has_name = rng.binomial(1, 0.88, size=n_rows).astype(np.float64)
    desc_words = np.round(rng.gamma(2.4, 24.0, size=n_rows)).clip(0, 400)
    sentiment = np.clip(rng.normal(0.28, 0.34, size=n_rows), -1.0, 1.0)
    is_dark = rng.binomial(1, 0.44, size=n_rows).astype(np.float64)

    age_log = np.log1p(age)
    fee_log = np.log1p(fee)
    r_eff = np.array([rescuer_effect[r] for r in rescuers], dtype=np.float64)

    # Realistic PetFinder non-linear long-stay log-odds (calibrated to ~28% AdoptionSpeed==4 prevalence)
    age_step = np.where(age <= 3, -0.75, np.where(age <= 10, -0.15, np.where(age <= 36, 0.55, 1.15)))
    photo_cliff = np.where(photo_amt == 0, 0.95, np.where(photo_amt <= 2, 0.25, -0.35))
    fee_mixed_pen = np.where((fee > 100) & (is_mixed == 1), 0.72, 0.0)
    unvacc_sick = np.where((vacc < 0.5) & (health >= 1.0), 0.75, 0.0)
    senior_dark_dog = np.where((pet_type == 1) & (age > 24) & (is_dark == 1), 0.52, 0.0)

    logit = (
        -1.05
        + age_step
        + 0.22 * age_log
        + 0.36 * is_mixed
        - 0.26 * (pet_type == 2).astype(np.float64)
        + 0.22 * (maturity >= 3).astype(np.float64)
        - 0.25 * (fur >= 2).astype(np.float64)
        - 0.52 * vacc
        - 0.26 * deworm
        - 0.58 * steril
        + 0.75 * health
        + 0.16 * (qty > 1).astype(np.float64)
        + 0.06 * fee_log
        + fee_mixed_pen
        + unvacc_sick
        + senior_dark_dog
        - 0.30 * is_kv
        + photo_cliff
        - 0.24 * has_name
        - 0.005 * np.minimum(desc_words, 140.0)
        - 0.32 * sentiment
        + 0.22 * is_dark
        + r_eff
        + rng.normal(0.0, 0.52, size=n_rows)
    )
    prob_long = 1.0 / (1.0 + np.exp(-logit))
    is_long = rng.binomial(1, prob_long)
    fast_tiers = rng.choice([0, 1, 2, 3], size=n_rows, p=[0.04, 0.28, 0.37, 0.31])
    adoption_speed = np.where(is_long == 1, 4, fast_tiers)

    return pd.DataFrame({
        "PetID": [f"BENCH_{i:05d}" for i in range(n_rows)],
        "RescuerID": rescuers,
        "State": states,
        "Type": pet_type,
        "Age": age,
        "AgeLog": age_log,
        "IsMixedBreed": is_mixed,
        "Gender": gender,
        "MaturitySize": maturity,
        "FurLength": fur,
        "VaccinatedScore": vacc,
        "DewormedScore": deworm,
        "SterilizedScore": steril,
        "HealthSeverity": health,
        "Quantity": qty,
        "Fee": fee,
        "FeeLog": fee_log,
        "IsKlangValley": is_kv,
        "PhotoAmt": photo_amt,
        "VideoAmt": video_amt,
        "HasName": has_name,
        "DescWords": desc_words,
        "SentimentScore": np.round(sentiment, 4),
        "IsDarkCoat": is_dark,
        "AdoptionSpeed": adoption_speed,
        "IsLongStay": is_long,
    })


def generate_benchmark_pawpularity_df(n_rows: int = 1500, seed: int = 101) -> pd.DataFrame:
    """Generate real 128x128 synthetic pet images and extract exact CV features for local CI."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []
    meta_rows: List[Dict[str, int]] = []
    targets: List[float] = []

    for idx in range(n_rows):
        exposure = float(rng.uniform(0.10, 0.95))
        blur_sigma = float(rng.choice([0.0, 0.0, 0.0, 0.6, 1.3, 2.0]))
        clutter = float(rng.beta(1.5, 2.5))
        warmth = float(rng.uniform(-0.8, 0.9))
        subject_scale = float(rng.uniform(0.15, 0.95))
        collage_border = bool(rng.random() < 0.10)
        orig_w = int(rng.choice([480, 640, 800, 1080]))
        orig_h = int(rng.choice([480, 640, 800, 1080, 1440]))

        rgb = synthesize_pet_photo_rgb128(
            rng=rng,
            exposure=exposure,
            blur_sigma=blur_sigma,
            clutter=clutter,
            warmth=warmth,
            subject_scale=subject_scale,
            collage_border=collage_border,
        )
        cv = extract_cv_features_from_rgb128(rgb, orig_w, orig_h)
        cv["Id"] = f"PAW_{idx:05d}"
        rows.append(cv)

        blur_flag = int(blur_sigma >= 1.2)
        near_flag = int(subject_scale >= 0.60)
        focus_flag = int(blur_sigma < 0.5 and clutter < 0.40)
        eyes_flag = int(blur_sigma < 1.2 and exposure > 0.22)
        face_flag = int(subject_scale >= 0.30)
        meta_rows.append({
            "Subject Focus": focus_flag,
            "Eyes": eyes_flag,
            "Face": face_flag,
            "Near": near_flag,
            "Action": int(rng.random() < 0.06),
            "Accessory": int(rng.random() < 0.08),
            "Group": int(rng.random() < 0.13),
            "Collage": int(collage_border),
            "Human": int(rng.random() < 0.16),
            "Occlusion": int(clutter > 0.60),
            "Info": int(collage_border or rng.random() < 0.06),
            "Blur": blur_flag,
        })

        # Ground-truth Pawpularity calibrated to PetFinder.my mean ~38.0, std ~20.6
        luma_opt = -52.0 * ((cv["luma_mean"] - 0.56) ** 2)
        sharp_gain = 4.6 * min(cv["laplacian_sharpness"], 4.2)
        center_gain = 5.4 * min(cv["center_sharpness_ratio"], 2.8)
        saliency_gain = 26.0 * min(cv["center_contrast_saliency"], 0.45)
        warmth_opt = -14.0 * ((cv["warmth_rb_ratio"] - 1.15) ** 2)
        clutter_pen = -24.0 * min(cv["bg_clutter_entropy"], 0.9)
        collage_pen = -14.0 * cv["border_uniformity_collage"]
        clip_pen = -18.0 * (cv["shadow_clip_ratio"] + cv["highlight_clip_ratio"])
        aspect_pen = -4.0 * cv["aspect_deviation"]

        score = (
            29.5
            + luma_opt
            + sharp_gain
            + center_gain
            + saliency_gain
            + warmth_opt
            + clutter_pen
            + collage_pen
            + clip_pen
            + aspect_pen
            + 3.5 * eyes_flag
            - 5.0 * blur_flag
            + float(rng.normal(0.0, 9.5))
        )
        targets.append(round(float(np.clip(score, 1.0, 100.0)), 2))

    df = pd.concat([pd.DataFrame(rows), pd.DataFrame(meta_rows)], axis=1)
    df["Pawpularity"] = targets
    return df


def generate_anti_abuse_telemetry_df(n_rows: int = 4500, seed: int = 2027) -> pd.DataFrame:
    """Documented synthetic sponsor-pool engagement telemetry with 4 realistic attack profiles.

    Competition Rules explicitly permit documented synthetic transaction/abuse logs
    for testing sponsor safeguards without scraping live PetFinder.my traffic.
    """
    rng = np.random.default_rng(seed)
    # 78% legitimate supporters (including 10% fast shelter volunteers!), 22% realistic overlapping attacks
    classes = rng.choice(
        ["legit", "legit_power_volunteer", "click_bot", "low_jitter_script", "dhash_photo_farm", "multi_account_burst"],
        size=n_rows,
        p=[0.68, 0.10, 0.06, 0.05, 0.06, 0.05],
    )
    records: List[Dict[str, float]] = []
    for cls in classes:
        if cls == "legit":
            rec = {
                "min_inter_click_ms": float(np.clip(rng.lognormal(7.5, 0.72), 320, 30000)),
                "cadence_cv": float(np.clip(rng.normal(0.45, 0.18), 0.08, 1.3)),
                "pointer_entropy": float(np.clip(rng.normal(2.15, 0.65), 0.35, 3.6)),
                "dhash_min_hamming": float(np.clip(rng.normal(28.0, 7.5), 9, 52)),
                "actions_last_5m": float(rng.poisson(1.8) + 1),
                "actions_last_24h": float(rng.poisson(5.0) + 1),
                "unique_pet_ratio": float(np.clip(rng.normal(0.84, 0.17), 0.25, 1.0)),
                "dwell_seconds": float(np.clip(rng.lognormal(2.9, 0.72), 2.5, 180.0)),
                "device_reuse_accounts": float(rng.choice([1, 2, 3], p=[0.84, 0.12, 0.04])),
                "scroll_interaction_ratio": float(np.clip(rng.normal(0.78, 0.18), 0.15, 1.0)),
                "is_abuse": 0.0,
            }
        elif cls == "legit_power_volunteer":
            # Legitimate shelter volunteer rapidly sharing multiple rescues from shared clinic tablet
            rec = {
                "min_inter_click_ms": float(np.clip(rng.normal(820, 360), 220, 3200)),
                "cadence_cv": float(np.clip(rng.normal(0.28, 0.12), 0.07, 0.8)),
                "pointer_entropy": float(np.clip(rng.normal(1.45, 0.55), 0.35, 3.0)),
                "dhash_min_hamming": float(np.clip(rng.normal(22.0, 6.5), 9, 44)),
                "actions_last_5m": float(rng.integers(3, 11)),
                "actions_last_24h": float(rng.integers(10, 36)),
                "unique_pet_ratio": float(np.clip(rng.normal(0.76, 0.16), 0.35, 1.0)),
                "dwell_seconds": float(np.clip(rng.normal(8.5, 4.2), 2.0, 30.0)),
                "device_reuse_accounts": float(rng.choice([1, 2, 3, 4], p=[0.40, 0.30, 0.20, 0.10])),
                "scroll_interaction_ratio": float(np.clip(rng.normal(0.62, 0.20), 0.18, 1.0)),
                "is_abuse": 0.0,
            }
        elif cls == "click_bot":
            rec = {
                "min_inter_click_ms": float(np.clip(rng.uniform(40, 520), 30, 700)),
                "cadence_cv": float(np.clip(rng.uniform(0.01, 0.22), 0.01, 0.35)),
                "pointer_entropy": float(np.clip(rng.uniform(0.0, 0.85), 0.0, 1.2)),
                "dhash_min_hamming": float(np.clip(rng.normal(24.0, 8.5), 7, 48)),
                "actions_last_5m": float(rng.integers(7, 36)),
                "actions_last_24h": float(rng.integers(20, 160)),
                "unique_pet_ratio": float(np.clip(rng.uniform(0.10, 0.65), 0.05, 0.85)),
                "dwell_seconds": float(np.clip(rng.uniform(0.3, 4.5), 0.1, 6.0)),
                "device_reuse_accounts": float(rng.integers(1, 5)),
                "scroll_interaction_ratio": float(np.clip(rng.uniform(0.0, 0.32), 0.0, 0.5)),
                "is_abuse": 1.0,
            }
        elif cls == "low_jitter_script":
            # Stealthier browser automation with human-like pace but unnaturally uniform cadence & low pointer entropy
            rec = {
                "min_inter_click_ms": float(np.clip(rng.uniform(550, 2600), 380, 3500)),
                "cadence_cv": float(np.clip(rng.uniform(0.01, 0.13), 0.005, 0.20)),
                "pointer_entropy": float(np.clip(rng.uniform(0.05, 0.75), 0.0, 1.1)),
                "dhash_min_hamming": float(np.clip(rng.normal(22.0, 8.0), 5, 45)),
                "actions_last_5m": float(rng.integers(3, 14)),
                "actions_last_24h": float(rng.integers(14, 90)),
                "unique_pet_ratio": float(np.clip(rng.uniform(0.25, 0.85), 0.1, 0.95)),
                "dwell_seconds": float(np.clip(rng.uniform(2.0, 11.0), 0.8, 16.0)),
                "device_reuse_accounts": float(rng.integers(1, 5)),
                "scroll_interaction_ratio": float(np.clip(rng.uniform(0.05, 0.45), 0.0, 0.6)),
                "is_abuse": 1.0,
            }
        elif cls == "dhash_photo_farm":
            # Human-paced attacker re-uploading slightly cropped/filtered duplicates to farm meals
            rec = {
                "min_inter_click_ms": float(np.clip(rng.lognormal(7.2, 0.55), 450, 12000)),
                "cadence_cv": float(np.clip(rng.normal(0.35, 0.15), 0.08, 0.85)),
                "pointer_entropy": float(np.clip(rng.normal(1.75, 0.55), 0.4, 3.1)),
                "dhash_min_hamming": float(rng.integers(0, 11)),  # Near-duplicate photo (occasionally noisy crop = 9-10)
                "actions_last_5m": float(rng.integers(2, 10)),
                "actions_last_24h": float(rng.integers(8, 40)),
                "unique_pet_ratio": float(np.clip(rng.uniform(0.15, 0.65), 0.05, 0.8)),
                "dwell_seconds": float(np.clip(rng.uniform(4.0, 22.0), 1.5, 35.0)),
                "device_reuse_accounts": float(rng.integers(1, 3)),
                "scroll_interaction_ratio": float(np.clip(rng.normal(0.62, 0.20), 0.15, 0.95)),
                "is_abuse": 1.0,
            }
        else:  # multi_account_burst
            rec = {
                "min_inter_click_ms": float(np.clip(rng.uniform(300, 2000), 150, 3200)),
                "cadence_cv": float(np.clip(rng.normal(0.22, 0.11), 0.03, 0.55)),
                "pointer_entropy": float(np.clip(rng.normal(1.10, 0.50), 0.1, 2.4)),
                "dhash_min_hamming": float(np.clip(rng.normal(15.0, 8.0), 0, 38)),
                "actions_last_5m": float(rng.integers(4, 18)),
                "actions_last_24h": float(rng.integers(16, 80)),
                "unique_pet_ratio": float(np.clip(rng.uniform(0.15, 0.65), 0.05, 0.8)),
                "dwell_seconds": float(np.clip(rng.uniform(2.0, 12.0), 0.5, 18.0)),
                "device_reuse_accounts": float(rng.integers(3, 12)),
                "scroll_interaction_ratio": float(np.clip(rng.normal(0.32, 0.18), 0.05, 0.75)),
                "is_abuse": 1.0,
            }
        rec["attack_archetype"] = cls
        records.append(rec)
    return pd.DataFrame(records)


def load_all_datasets(
    data_dir: Optional[str] = None,
    max_paw_images: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Load Adoption, Pawpularity, and Anti-Abuse datasets + provenance tag."""
    adopt_csv, paw_csv = _find_kaggle_paths(data_dir)
    if adopt_csv is not None and paw_csv is not None:
        adoption_df = _load_real_adoption_df(adopt_csv)
        paw_df = _load_real_pawpularity_df(paw_csv, max_images=max_paw_images)
        source_tag = "petfinder_official_kaggle_data"
    else:
        adoption_df = generate_benchmark_adoption_df(n_rows=6000, seed=42)
        paw_df = generate_benchmark_pawpularity_df(n_rows=1500, seed=101)
        source_tag = "calibrated_synthetic_benchmark"

    abuse_df = generate_anti_abuse_telemetry_df(n_rows=4500, seed=2027)
    return adoption_df, paw_df, abuse_df, source_tag
