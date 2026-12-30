/**
 * Pure JavaScript LightGBM Tree Evaluator, Platt Calibrator, Path Attributions & Counterfactual Engine.
 * Zero external dependencies — mirrors src/furlift/tree_export.py to < 1e-5 float parity.
 */

export const USD_TO_MYR = 4.45;

export const POSITIVE_WORDS = new Set([
  "friendly", "gentle", "sweet", "playful", "loving", "affectionate", "vaccinated",
  "healthy", "trained", "litter", "calm", "happy", "smart", "loyal", "adorable",
  "cuddly", "social", "good", "manja", "comel", "sihat", "jinak",
]);

export const NEGATIVE_WORDS = new Set([
  "urgent", "injured", "sick", "abandon", "abandoned", "stray", "shy", "scared",
  "blind", "limp", "mange", "parvo", "malnourished", "trauma", "euthanize", "dumped",
]);

export function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

export function lexicalSentimentScore(text) {
  if (!text) return 0.0;
  const tokens = String(text).toLowerCase().match(/[a-z]+/g);
  if (!tokens || tokens.length === 0) return 0.0;
  let pos = 0;
  let neg = 0;
  for (const t of tokens) {
    if (POSITIVE_WORDS.has(t)) pos += 1;
    if (NEGATIVE_WORDS.has(t)) neg += 1;
  }
  const val = Math.max(-1.0, Math.min(1.0, (pos - neg) / Math.sqrt(tokens.length + 4.0)));
  return Math.round(val * 10000) / 10000;
}

export function predictExportedModel(exported, featureMapOrArray) {
  const names = exported.feature_names;
  const row = Array.isArray(featureMapOrArray)
    ? featureMapOrArray
    : names.map((n) => Number(featureMapOrArray[n] ?? 0.0));

  const contributions = {};
  for (const n of names) contributions[n] = 0.0;

  let rawMargin = 0.0;
  let baseValue = 0.0;

  for (const tree of exported.trees) {
    let node = tree;
    baseValue += Number(node.v ?? 0.0);
    while (node.f !== undefined) {
      const idx = node.f;
      const val = Number(row[idx]);
      const next = val <= node.t ? node.l : node.r;
      contributions[names[idx]] += Number(next.v) - Number(node.v);
      node = next;
    }
    rawMargin += Number(node.v);
  }

  let prediction;
  if (exported.task === "binary") {
    const a = Number(exported.platt_a ?? 1.0);
    const b = Number(exported.platt_b ?? 0.0);
    prediction = sigmoid(a * rawMargin + b);
  } else {
    prediction = rawMargin;
    if (exported.clip_min !== undefined) prediction = Math.max(Number(exported.clip_min), prediction);
    if (exported.clip_max !== undefined) prediction = Math.min(Number(exported.clip_max), prediction);
  }

  const rankedFactors = Object.entries(contributions)
    .map(([feature, delta]) => ({ feature, delta }))
    .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));

  return {
    prediction,
    rawMargin,
    baseValue,
    contributions,
    rankedFactors,
  };
}

export function buildAdoptionFeatureMap(form) {
  const age = Math.max(0, Math.min(255, Number(form.Age ?? 12)));
  const fee = Math.max(0, Math.min(3000, Number(form.Fee ?? 0)));
  const desc = String(form.Description ?? "");
  const words = desc.trim() ? desc.trim().split(/\s+/).length : Number(form.DescWords ?? 0);
  const sentiment =
    form.SentimentScore !== undefined && form.SentimentScore !== null && form.SentimentScore !== ""
      ? Number(form.SentimentScore)
      : lexicalSentimentScore(desc);

  return {
    Type: Number(form.Type ?? 1),
    Age: age,
    AgeLog: Math.log1p(age),
    IsMixedBreed: Number(form.IsMixedBreed ?? 1),
    Gender: Number(form.Gender ?? 1),
    MaturitySize: Number(form.MaturitySize ?? 2),
    FurLength: Number(form.FurLength ?? 1),
    VaccinatedScore: Number(form.VaccinatedScore ?? 0),
    DewormedScore: Number(form.DewormedScore ?? 0),
    SterilizedScore: Number(form.SterilizedScore ?? 0),
    HealthSeverity: Number(form.HealthSeverity ?? 0),
    Quantity: Math.max(1, Number(form.Quantity ?? 1)),
    Fee: fee,
    FeeLog: Math.log1p(fee),
    IsKlangValley: Number(form.IsKlangValley ?? 1),
    PhotoAmt: Math.max(0, Math.min(30, Number(form.PhotoAmt ?? 1))),
    VideoAmt: Math.max(0, Math.min(8, Number(form.VideoAmt ?? 0))),
    HasName: Number(form.HasName ?? 1),
    DescWords: Math.max(0, Math.min(500, words)),
    SentimentScore: Math.max(-1, Math.min(1, sentiment)),
    IsDarkCoat: Number(form.IsDarkCoat ?? 0),
  };
}

export function estimateMonthlyCareMyr(petType, maturitySize, healthSeverity) {
  let base = Number(petType) === 2 ? 145.0 : Number(maturitySize) <= 1 ? 180.0 : Number(maturitySize) === 2 ? 240.0 : 310.0;
  if (Number(healthSeverity) >= 1) base += 120.0;
  return Math.round(base * 100) / 100;
}

export function expectedStayDays(longStayProb) {
  const p = Math.max(0, Math.min(1, Number(longStayProb)));
  return Math.round(((1 - p) * 26.5 + p * 155.0) * 10) / 10;
}

export function evaluateCounterfactualInterventions(adoptionModel, interventionsCatalog, featureMap) {
  const baseRes = predictExportedModel(adoptionModel, featureMap);
  const baseProb = baseRes.prediction;
  const baseDays = expectedStayDays(baseProb);
  const monthlyCare = estimateMonthlyCareMyr(
    featureMap.Type,
    featureMap.MaturitySize,
    featureMap.HealthSeverity
  );

  const cards = [];
  for (const [id, spec] of Object.entries(interventionsCatalog)) {
    // Only suggest interventions not already satisfied
    if (id === "vaccinate" && featureMap.VaccinatedScore >= 0.95) continue;
    if (id === "deworm" && featureMap.DewormedScore >= 0.95) continue;
    if (id === "sterilize" && featureMap.SterilizedScore >= 0.95) continue;
    if (id === "photo_upgrade" && featureMap.PhotoAmt >= 5) continue;
    if (id === "story_upgrade" && featureMap.DescWords >= 75) continue;

    const patched = { ...featureMap };
    for (const [k, v] of Object.entries(spec.feature_patch)) {
      if (k === "PhotoAmt" || k === "DescWords" || k === "SentimentScore") {
        patched[k] = Math.max(Number(patched[k]), Number(v));
      } else {
        patched[k] = Number(v);
      }
    }
    const modRes = predictExportedModel(adoptionModel, patched);
    const modProb = modRes.prediction;
    const modDays = expectedStayDays(modProb);
    const riskDropPct = Math.round((baseProb - modProb) * 1000) / 10;
    const daysSaved = Math.round((baseDays - modDays) * 10) / 10;
    const boardingSavedMyr = Math.max(0, Math.round((daysSaved / 30.0) * monthlyCare * 100) / 100);
    const roiMultiple = spec.cost_myr > 0 ? Math.round((boardingSavedMyr / spec.cost_myr) * 100) / 100 : null;

    cards.push({
      id,
      label: spec.label,
      description: spec.description,
      costMyr: spec.cost_myr,
      beforeProb: baseProb,
      afterProb: modProb,
      riskDropPct,
      daysSaved,
      boardingSavedMyr,
      roiMultiple,
    });
  }

  cards.sort((a, b) => b.riskDropPct - a.riskDropPct);
  return {
    baseProb,
    baseDays,
    monthlyCareMyr: monthlyCare,
    estimatedBoardCostMyr: Math.round((baseDays / 30.0) * monthlyCare),
    rankedFactors: baseRes.rankedFactors,
    interventions: cards,
  };
}

export function computeUnitEconomics1kMau({
  mau = 1000,
  pawcardConvPct = 3.2,
  pawcardPriceMyr = 9.0,
  microConvPct = 2.4,
  microAvgMyr = 55.0,
  pledgeActionsPer1k = 420,
  sponsorMatchMyr = 1.0,
  botLeakagePct = 2.5,
  paymentFeePct = 1.5,
  shelterSharePct = 85.0,
  hostingUsdPer1k = 0.0,
} = {}) {
  const scale = mau / 1000.0;
  const pawcardGross = 1000 * scale * (pawcardConvPct / 100) * pawcardPriceMyr;
  const microGross = 1000 * scale * (microConvPct / 100) * microAvgMyr;
  const sponsorGross = pledgeActionsPer1k * scale * (1 - botLeakagePct / 100) * sponsorMatchMyr;
  const grossMyr = pawcardGross + microGross + sponsorGross;
  const paymentFeesMyr = (pawcardGross + microGross) * (paymentFeePct / 100);
  const netMyr = grossMyr - paymentFeesMyr;
  const shelterMyr = netMyr * (shelterSharePct / 100);
  const platformOpsMyr = netMyr - shelterMyr;
  const infraUsd = hostingUsdPer1k * scale;
  const infraMyr = infraUsd * USD_TO_MYR;

  return {
    mau,
    pawcardGross: Math.round(pawcardGross),
    microGross: Math.round(microGross),
    sponsorGross: Math.round(sponsorGross),
    grossMyr: Math.round(grossMyr),
    paymentFeesMyr: Math.round(paymentFeesMyr),
    netMyr: Math.round(netMyr),
    netUsd: Math.round((netMyr / USD_TO_MYR) * 100) / 100,
    shelterMyr: Math.round(shelterMyr),
    platformOpsMyr: Math.round(platformOpsMyr),
    hostingCostUsdPer1k: Math.round(hostingUsdPer1k * 1000) / 1000,
    inferenceCostUsdPer1k: 0.0,
    totalInfraUsd: Math.round(infraUsd * 100) / 100,
    infraPctOfRaised: grossMyr > 0 ? Math.round((infraMyr / grossMyr) * 10000) / 100 : 0,
  };
}
