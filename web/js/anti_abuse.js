/**
 * Client-Side Sponsor-Pool Anti-Abuse & Perceptual-Hash Fraud Guard.
 * Uses the exported LightGBM fraud model + 64-bit dHash dedup to protect sponsor budgets.
 */

import { predictExportedModel } from "./ml_engine.js";
import { dhashHammingDistance } from "./cv_extractor.js";

export const ATTACK_PRESETS = {
  legit_supporter: {
    label: "Genuine Pet Parent (Normal Session)",
    description: "Natural reading dwell (28s), varied click cadence, mouse/scroll activity, fresh unique pet photo.",
    telemetry: {
      min_inter_click_ms: 2450,
      cadence_cv: 0.48,
      pointer_entropy: 2.45,
      dhash_min_hamming: 31,
      actions_last_5m: 2,
      actions_last_24h: 4,
      unique_pet_ratio: 0.92,
      dwell_seconds: 28.0,
      device_reuse_accounts: 1,
      scroll_interaction_ratio: 0.88,
    },
  },
  rapid_click_bot: {
    label: "Headless Rapid Click-Bot",
    description: "Automated script hammering pledge clicks every 140ms with near-zero pointer entropy or scrolling.",
    telemetry: {
      min_inter_click_ms: 140,
      cadence_cv: 0.04,
      pointer_entropy: 0.12,
      dhash_min_hamming: 26,
      actions_last_5m: 24,
      actions_last_24h: 96,
      unique_pet_ratio: 0.18,
      dwell_seconds: 0.9,
      device_reuse_accounts: 3,
      scroll_interaction_ratio: 0.05,
    },
  },
  dhash_photo_farm: {
    label: "Duplicate / Cropped Photo Farm",
    description: "Human-paced attacker re-uploading slightly cropped copies of the same rescue image (dHash Hamming = 3).",
    telemetry: {
      min_inter_click_ms: 1800,
      cadence_cv: 0.34,
      pointer_entropy: 1.75,
      dhash_min_hamming: 3,
      actions_last_5m: 7,
      actions_last_24h: 26,
      unique_pet_ratio: 0.22,
      dwell_seconds: 6.5,
      device_reuse_accounts: 2,
      scroll_interaction_ratio: 0.62,
    },
  },
  multi_account_burst: {
    label: "Coordinated Multi-Account Burst",
    description: "7 supporter accounts sharing one browser fingerprint cycling fixed-interval pledges.",
    telemetry: {
      min_inter_click_ms: 680,
      cadence_cv: 0.06,
      pointer_entropy: 0.42,
      dhash_min_hamming: 11,
      actions_last_5m: 14,
      actions_last_24h: 64,
      unique_pet_ratio: 0.20,
      dwell_seconds: 2.6,
      device_reuse_accounts: 7,
      scroll_interaction_ratio: 0.18,
    },
  },
};

export function findNearestDhashDistance(candidateHex, seenHashes) {
  if (!seenHashes || seenHashes.length === 0) return 32;
  let minD = 64;
  for (const prev of seenHashes) {
    const d = dhashHammingDistance(candidateHex, prev);
    if (d < minD) minD = d;
  }
  return minD;
}

export function evaluatePledgeTrust(antiAbuseModel, telemetry) {
  const res = predictExportedModel(antiAbuseModel, telemetry);
  const abuseProb = res.prediction;
  const threshold = Number(antiAbuseModel.decision_threshold ?? 0.5);
  const hardDupFlag = Number(telemetry.dhash_min_hamming ?? 32) <= 6;
  const isBlocked = abuseProb >= threshold || hardDupFlag;
  const trustScore = Math.round((1.0 - abuseProb) * 1000) / 10;

  let verdict = "VERIFIED";
  let sponsorGrantMyr = 1.0;
  let reason = "Passed behavioral + perceptual hash checks; RM 1.00 sponsor meal unlocked.";
  if (hardDupFlag) {
    verdict = "QUARANTINED (DUPLICATE PHOTO)";
    sponsorGrantMyr = 0.0;
    reason = `Perceptual dHash Hamming distance (${telemetry.dhash_min_hamming} <= 6) flagged near-duplicate re-upload.`;
  } else if (isBlocked) {
    verdict = "QUARANTINED (BOT RISK)";
    sponsorGrantMyr = 0.0;
    reason = `Abuse probability ${(abuseProb * 100).toFixed(1)}% exceeded the <=1% FPR gate (${(threshold * 100).toFixed(1)}%).`;
  }

  return {
    verdict,
    isBlocked,
    abuseProb,
    threshold,
    trustScore,
    sponsorGrantMyr,
    reason,
    rankedFactors: res.rankedFactors,
  };
}
