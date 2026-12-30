import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildAdoptionFeatureMap,
  computeUnitEconomics1kMau,
  evaluateCounterfactualInterventions,
  predictExportedModel,
} from "../web/js/ml_engine.js";
import { dhashHammingDistance, extractFromRgb128 } from "../web/js/cv_extractor.js";
import { ATTACK_PRESETS, evaluatePledgeTrust, findNearestDhashDistance } from "../web/js/anti_abuse.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const bundlePath = path.resolve(__dirname, "../web/assets/model_bundle.json");

test("exported model_bundle.json exists and runs all 3 client-side models", () => {
  assert.ok(fs.existsSync(bundlePath), "model_bundle.json must be generated before JS tests");
  const bundle = JSON.parse(fs.readFileSync(bundlePath, "utf8"));

  // 1. Adoption counterfactual engine on high-risk unvaccinated adult dog
  const pet = buildAdoptionFeatureMap({
    Type: 1,
    Age: 42,
    IsMixedBreed: 1,
    Gender: 1,
    MaturitySize: 3,
    FurLength: 1,
    VaccinatedScore: 0,
    DewormedScore: 0,
    SterilizedScore: 0,
    HealthSeverity: 1,
    Quantity: 1,
    Fee: 0,
    IsKlangValley: 0,
    PhotoAmt: 1,
    VideoAmt: 0,
    HasName: 1,
    Description: "Rescued injured kampung dog looking for sponsor.",
    IsDarkCoat: 1,
  });
  const cf = evaluateCounterfactualInterventions(
    bundle.models.adoption_long_stay,
    bundle.interventions,
    pet
  );
  assert.ok(cf.baseProb > 0.3 && cf.baseProb < 0.99);
  assert.ok(cf.interventions.length >= 4);
  assert.ok(cf.interventions.some((c) => c.riskDropPct > 0));

  // 2. Pure-JS CV extractor + Pawpularity model on 128x128 synthetic gradient
  const rgb = new Uint8Array(128 * 128 * 3);
  for (let i = 0; i < 128 * 128; i++) {
    rgb[i * 3] = (i * 3) % 255;
    rgb[i * 3 + 1] = (i * 5) % 255;
    rgb[i * 3 + 2] = (i * 7) % 255;
  }
  const { features, dhash } = extractFromRgb128(rgb, 800, 600);
  const paw = predictExportedModel(bundle.models.pawpularity_cv, features);
  assert.equal(dhash.length, 16);
  assert.ok(paw.prediction >= 1 && paw.prediction <= 100);

  // 3. Anti-abuse fraud guard separates legit supporter from click-bot & dHash duplicate farm
  const legit = evaluatePledgeTrust(
    bundle.models.anti_abuse_guard,
    ATTACK_PRESETS.legit_supporter.telemetry
  );
  const bot = evaluatePledgeTrust(
    bundle.models.anti_abuse_guard,
    ATTACK_PRESETS.rapid_click_bot.telemetry
  );
  const dup = evaluatePledgeTrust(
    bundle.models.anti_abuse_guard,
    ATTACK_PRESETS.dhash_photo_farm.telemetry
  );
  assert.equal(legit.isBlocked, false);
  assert.equal(legit.sponsorGrantMyr, 1.0);
  assert.equal(bot.isBlocked, true);
  assert.equal(bot.sponsorGrantMyr, 0.0);
  assert.equal(dup.isBlocked, true);
  assert.equal(dup.sponsorGrantMyr, 0.0);
});

test("dHash Hamming distance and zero-cost unit economics work accurately", () => {
  assert.equal(dhashHammingDistance("0000000000000000", "000000000000000f"), 4);
  assert.equal(findNearestDhashDistance("000000000000000f", ["0000000000000000", "ffffffffffffffff"]), 4);

  const econ = computeUnitEconomics1kMau({ mau: 1000, hostingUsdPer1k: 0 });
  assert.equal(econ.hostingCostUsdPer1k, 0);
  assert.equal(econ.inferenceCostUsdPer1k, 0);
  assert.ok(econ.shelterMyr > 1200);
});
