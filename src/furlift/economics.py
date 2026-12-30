"""Malaysian shelter unit economics, counterfactual intervention ROI, and cost-per-1k-MAU model."""

from __future__ import annotations

from typing import Any, Dict

USD_TO_MYR = 4.45

# Conservative expected days in shelter by PetFinder AdoptionSpeed tier
ADOPTION_SPEED_EXPECTED_DAYS = {
    0: 1.0,
    1: 4.5,
    2: 18.0,
    3: 60.0,
    4: 155.0,  # Censored >100 days (conservative floor)
}

# Malaysian shelter monthly care benchmarks (MYR / month)
MONTHLY_CARE_MYR = {
    "dog_small": 180.0,
    "dog_medium": 240.0,
    "dog_large": 310.0,
    "cat": 145.0,
    "medical_surcharge": 120.0,
}

# Verifiable micro-sponsorship interventions (MYR)
INTERVENTIONS: Dict[str, Dict[str, Any]] = {
    "vaccinate": {
        "id": "vaccinate",
        "label": "Core Vaccination Bundle",
        "cost_myr": 45.0,
        "feature_patch": {"VaccinatedScore": 1.0},
        "description": "DHPPiL (dog) or FVRCP (cat) clinic vaccination + digital vet badge.",
    },
    "deworm": {
        "id": "deworm",
        "label": "Deworming & Tick/Flea Shield",
        "cost_myr": 25.0,
        "feature_patch": {"DewormedScore": 1.0},
        "description": "Broad-spectrum internal deworming + topical flea/tick protection.",
    },
    "sterilize": {
        "id": "sterilize",
        "label": "Subsidized Spay / Neuter",
        "cost_myr": 120.0,
        "feature_patch": {"SterilizedScore": 1.0},
        "description": "Partner vet clinic sterilization reducing surrender & long-stay risk.",
    },
    "photo_upgrade": {
        "id": "photo_upgrade",
        "label": "AI Photo Coach (+3 Clear Portraits)",
        "cost_myr": 0.0,
        "feature_patch": {"PhotoAmt": 5.0},
        "description": "Zero-cost FurLift Photo Coach workflow adding bright, clear portraits.",
    },
    "story_upgrade": {
        "id": "story_upgrade",
        "label": "Structured Care Bio Upgrade",
        "cost_myr": 0.0,
        "feature_patch": {"DescWords": 75.0, "SentimentScore": 0.55},
        "description": "Guided temperament, medical & home-fit summary for PetFinder.my listing.",
    },
}


def estimate_monthly_care_myr(pet_type: int, maturity_size: int, health: int) -> float:
    """Estimate monthly shelter boarding & care cost in Malaysian Ringgit (MYR)."""
    if int(pet_type) == 2:  # Cat
        base = MONTHLY_CARE_MYR["cat"]
    else:  # Dog
        if int(maturity_size) <= 1:
            base = MONTHLY_CARE_MYR["dog_small"]
        elif int(maturity_size) == 2:
            base = MONTHLY_CARE_MYR["dog_medium"]
        else:
            base = MONTHLY_CARE_MYR["dog_large"]
    if int(health) >= 2:
        base += MONTHLY_CARE_MYR["medical_surcharge"]
    return round(base, 2)


def expected_stay_days_from_long_stay_prob(p_long_stay: float) -> float:
    """Map calibrated P(AdoptionSpeed == 4) to conservative expected shelter stay days."""
    p = max(0.0, min(1.0, float(p_long_stay)))
    # Non-long-stay weighted average across tiers 0..3 is ~26.5 days; tier 4 floor is 155 days
    return round((1.0 - p) * 26.5 + p * 155.0, 1)


def compute_unit_economics_per_1k_mau(
    pawcard_conversion_pct: float = 3.2,
    pawcard_price_myr: float = 9.0,
    micro_sponsor_conversion_pct: float = 2.4,
    micro_sponsor_avg_myr: float = 55.0,
    pledge_actions_per_1k_mau: int = 420,
    sponsor_match_per_action_myr: float = 1.0,
    bot_leakage_pct: float = 2.5,
    payment_fee_pct: float = 1.5,
    shelter_share_pct: float = 85.0,
    hosting_tier: str = "github_pages_free",
) -> Dict[str, Any]:
    """Compute realistic monthly revenue, net shelter payout, and hosting+inference cost per 1,000 MAU."""
    pawcard_buyers = 1000.0 * (pawcard_conversion_pct / 100.0)
    pawcard_gross_myr = pawcard_buyers * pawcard_price_myr

    micro_donors = 1000.0 * (micro_sponsor_conversion_pct / 100.0)
    micro_gross_myr = micro_donors * micro_sponsor_avg_myr

    valid_pledges = pledge_actions_per_1k_mau * (1.0 - bot_leakage_pct / 100.0)
    sponsor_match_myr = valid_pledges * sponsor_match_per_action_myr

    gross_total_myr = pawcard_gross_myr + micro_gross_myr + sponsor_match_myr
    # Payment gateway fee applies to user checkout flows (DuitNow QR / FPX ~1.5%)
    payment_fees_myr = (pawcard_gross_myr + micro_gross_myr) * (payment_fee_pct / 100.0)
    net_distributable_myr = gross_total_myr - payment_fees_myr

    shelter_payout_myr = net_distributable_myr * (shelter_share_pct / 100.0)
    platform_ops_myr = net_distributable_myr * (1.0 - shelter_share_pct / 100.0)

    # Hosting & ML inference costs per 1,000 MAU
    if hosting_tier == "github_pages_free":
        hosting_usd = 0.0
    elif hosting_tier == "cloudflare_workers_scale":
        hosting_usd = 0.05  # $5/mo Cloudflare Workers Paid spread across 100k MAU
    else:
        hosting_usd = 0.15

    inference_usd = 0.0  # 100% browser-side Canvas CV + pure-JS LightGBM inference
    total_infra_usd = hosting_usd + inference_usd
    total_infra_myr = total_infra_usd * USD_TO_MYR
    net_funds_usd = net_distributable_myr / USD_TO_MYR

    return {
        "mau_unit": 1000,
        "usd_to_myr": USD_TO_MYR,
        "gross_pawcard_myr": round(pawcard_gross_myr, 2),
        "gross_micro_sponsor_myr": round(micro_gross_myr, 2),
        "gross_sponsor_match_myr": round(sponsor_match_myr, 2),
        "gross_total_myr": round(gross_total_myr, 2),
        "payment_fees_myr": round(payment_fees_myr, 2),
        "net_distributable_myr": round(net_distributable_myr, 2),
        "net_distributable_usd": round(net_funds_usd, 2),
        "shelter_payout_myr": round(shelter_payout_myr, 2),
        "platform_ops_myr": round(platform_ops_myr, 2),
        "hosting_cost_usd_per_1k_mau": round(hosting_usd, 4),
        "inference_cost_usd_per_1k_mau": round(inference_usd, 4),
        "total_infra_cost_usd_per_1k_mau": round(total_infra_usd, 4),
        "total_infra_cost_myr_per_1k_mau": round(total_infra_myr, 4),
        "infra_cost_pct_of_raised": round((total_infra_myr / max(gross_total_myr, 1e-6)) * 100.0, 4),
    }
