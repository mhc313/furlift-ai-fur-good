/**
 * FurLift Studio Interactive Controller
 * Connects exported LightGBM model_bundle.json to all 4 interactive studios.
 */

import {
  buildAdoptionFeatureMap,
  computeUnitEconomics1kMau,
  evaluateCounterfactualInterventions,
  predictExportedModel,
} from "./ml_engine.js";
import {
  analyzeCanvasOrImage,
  autoEnhancePetPhoto,
  generatePhotoCoachingTips,
  renderPawCardPoster,
} from "./cv_extractor.js";
import {
  ATTACK_PRESETS,
  evaluatePledgeTrust,
  findNearestDhashDistance,
} from "./anti_abuse.js";
import {
  SAMPLE_PHOTOS,
  SHELTER_TRIAGE_PRESETS,
  renderSamplePetToCanvas,
} from "./sample_pets.js";

const state = {
  bundle: null,
  activeSourceCanvas: null,
  enhancedCanvas: null,
  activeDhash: null,
  origScore: null,
  enhScore: null,
  isPawCardUnlocked: false,
  seenDhashes: [],
  sponsorPoolRemaining: 5000.0,
  verifiedMeals: 0,
  abuseSavedMyr: 0.0,
  sessionStartMs: Date.now(),
  pledgeTimestamps: [],
  sandboxReceiptsTotalMyr: 0.0,
};

const $ = (id) => document.getElementById(id);

function renderAttributionBars(containerEl, rankedFactors, maxItems = 6, positiveMeansRisk = false) {
  const top = rankedFactors.slice(0, maxItems);
  const maxAbs = Math.max(0.001, ...top.map((f) => Math.abs(f.delta)));
  containerEl.innerHTML = top
    .map((item) => {
      const pct = Math.min(100, (Math.abs(item.delta) / maxAbs) * 100);
      const isGood = positiveMeansRisk ? item.delta < 0 : item.delta >= 0;
      const sign = item.delta >= 0 ? "+" : "";
      return `
        <div class="attr-item">
          <div class="attr-head">
            <span><strong>${item.feature}</strong></span>
            <span>${sign}${item.delta.toFixed(3)}</span>
          </div>
          <div class="attr-bar-bg">
            <div class="attr-bar-fill ${isGood ? "attr-pos" : "attr-neg"}" style="width:${pct.toFixed(1)}%"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

function drawFitCanvas(targetCanvas, sourceEl) {
  const ctx = targetCanvas.getContext("2d");
  const W = targetCanvas.width;
  const H = targetCanvas.height;
  ctx.fillStyle = "#f4ede3";
  ctx.fillRect(0, 0, W, H);
  const sw = sourceEl.naturalWidth || sourceEl.width || W;
  const sh = sourceEl.naturalHeight || sourceEl.height || H;
  const scale = Math.min(W / sw, H / sh);
  const dw = sw * scale;
  const dh = sh * scale;
  ctx.drawImage(sourceEl, (W - dw) / 2, (H - dh) / 2, dw, dh);
}

function refreshPawCardPreview() {
  const source = state.enhancedCanvas || state.activeSourceCanvas;
  if (!source) return;
  const score = state.enhScore ?? state.origScore ?? 50.0;
  renderPawCardPoster($("pawcard-canvas"), source, {
    petName: $("card-pet-name").value.trim() || "Kopi",
    shelterName: `Designated Shelter: ${$("card-shelter-name").value.trim() || "PAWS Selangor"}`,
    subtitle: $("card-subtitle").value.trim() || "Selangor Rescue",
    careLine: $("card-care-line").value.trim() || "85% Shelter / 15% PetFinder.my Ops",
    score,
    dhash: state.activeDhash || "a5c39f128e4b7d21",
    isUnlocked: state.isPawCardUnlocked,
    pills: [
      `Pawpularity ${score.toFixed(1)}`,
      "85% Direct to Shelter",
      state.isPawCardUnlocked ? "HD Pro Unlocked" : "RM 9 = 7 Shelter Meals",
    ],
  });
}

function runPhotoAnalysis(sourceEl, autoRunEnhance = true) {
  state.activeSourceCanvas = sourceEl;
  drawFitCanvas($("orig-photo-canvas"), sourceEl);

  const origCv = analyzeCanvasOrImage(sourceEl);
  const origPred = predictExportedModel(state.bundle.models.pawpularity_cv, origCv.features);
  state.origScore = origPred.prediction;
  state.activeDhash = origCv.dhash;

  $("kpi-paw-orig").textContent = origPred.prediction.toFixed(1);
  $("orig-photo-cap").textContent = `Original (${origCv.origWidth}×${origCv.origHeight}) • Score ${origPred.prediction.toFixed(1)}`;
  $("photo-dhash-line").textContent = `Perceptual 64-bit dHash: ${origCv.dhash}  |  Luma ${(origCv.features.luma_mean * 100).toFixed(0)}%  |  Sharpness ${origCv.features.laplacian_sharpness.toFixed(2)}  |  Clutter ${origCv.features.bg_clutter_entropy.toFixed(2)}`;

  const tips = generatePhotoCoachingTips(origCv.features, origPred.prediction);
  $("photo-tips").innerHTML = tips
    .map((t) => `<div class="tip ${t.severity}"><strong>${t.title}:</strong> ${t.detail}</div>`)
    .join("");
  renderAttributionBars($("paw-attributions"), origPred.rankedFactors, 6, false);

  if (autoRunEnhance) {
    applyPhotoEnhancement(origCv.features);
  } else {
    state.enhancedCanvas = null;
    state.enhScore = null;
    drawFitCanvas($("enh-photo-canvas"), sourceEl);
    $("kpi-paw-enh").textContent = "--";
    $("kpi-paw-delta").textContent = "--";
    $("enh-photo-cap").textContent = "Click Auto-Enhance to compare";
    refreshPawCardPreview();
  }
}

function applyPhotoEnhancement(precomputedFeatures = null) {
  if (!state.activeSourceCanvas) return;
  const feats = precomputedFeatures || analyzeCanvasOrImage(state.activeSourceCanvas).features;
  const enhCanvas = autoEnhancePetPhoto(state.activeSourceCanvas, feats, 560);
  state.enhancedCanvas = enhCanvas;
  drawFitCanvas($("enh-photo-canvas"), enhCanvas);

  const enhCv = analyzeCanvasOrImage(enhCanvas);
  const enhPred = predictExportedModel(state.bundle.models.pawpularity_cv, enhCv.features);
  state.enhScore = enhPred.prediction;

  const delta = enhPred.prediction - state.origScore;
  $("kpi-paw-enh").textContent = enhPred.prediction.toFixed(1);
  $("kpi-paw-delta").textContent = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pts`;
  $("enh-photo-cap").textContent = `Auto-Enhanced (560×560) • Score ${enhPred.prediction.toFixed(1)}`;
  refreshPawCardPreview();
}

function generatePetCareIcs(petName, shelterName) {
  const now = new Date();
  const fmt = (daysAhead) => {
    const d = new Date(now.getTime() + daysAhead * 86400000);
    return d.toISOString().replace(/[-:]/g, "").slice(0, 8);
  };
  const events = [
    { offset: 7, title: `${petName}: Deworming & Tick/Flea Prevention`, desc: `Monthly preventative care tracked via FurLift (${shelterName}).` },
    { offset: 30, title: `${petName}: Core Vaccination Booster Check`, desc: "Review DHPPiL / FVRCP vet record and keep PetFinder.my badge updated." },
    { offset: 180, title: `${petName}: 6-Month Wellness & Dental Check`, desc: "Preventative vet screening keeps rescue pets healthy." },
    { offset: 365, title: `${petName}: Annual Vaccine Renewal`, desc: "Yearly core booster reminder generated by FurLift PawCard Pro." },
  ];
  const lines = [
    "BEGIN:VCALENDAR",
    "VERSION:2.0",
    "PRODID:-//FurLift//PetFinder.my AI Fur Good//EN",
  ];
  events.forEach((ev, i) => {
    lines.push(
      "BEGIN:VEVENT",
      `UID:furlift-${Date.now()}-${i}@furlift.local`,
      `DTSTART;VALUE=DATE:${fmt(ev.offset)}`,
      `SUMMARY:${ev.title}`,
      `DESCRIPTION:${ev.desc}`,
      "END:VEVENT"
    );
  });
  lines.push("END:VCALENDAR");
  return lines.join("\r\n");
}

function loadSamplePhoto(sampleId) {
  const sample = SAMPLE_PHOTOS.find((s) => s.id === sampleId) || SAMPLE_PHOTOS[0];
  document.querySelectorAll("#sample-photo-chips .sample-chip").forEach((b) => {
    b.classList.toggle("active", b.dataset.id === sample.id);
  });
  $("card-pet-name").value = sample.name;
  $("card-shelter-name").value = sample.shelter;
  $("card-subtitle").value = sample.subtitle;
  $("card-care-line").value = `${sample.careGoal} • 85% Shelter / 15% Ops`;
  const canvas = renderSamplePetToCanvas(sample);
  runPhotoAnalysis(canvas, true);
}

/* ---------------- STUDIO 2: SHELTER TRIAGE ---------------- */
function readTriageForm() {
  return {
    Name: $("f-name").value.trim() || "Rescue Pet",
    Shelter: $("f-shelter").value.trim() || "PetFinder.my Partner Shelter",
    Type: Number($("f-type").value),
    Age: Number($("f-age").value),
    IsMixedBreed: Number($("f-mixed").value),
    Gender: 1,
    MaturitySize: Number($("f-size").value),
    FurLength: Number($("f-fur").value),
    VaccinatedScore: Number($("f-vacc").value),
    DewormedScore: Number($("f-deworm").value),
    SterilizedScore: Number($("f-steril").value),
    HealthSeverity: Number($("f-health").value),
    Quantity: Number($("f-qty").value),
    Fee: Number($("f-fee").value),
    IsKlangValley: Number($("f-kv").value),
    PhotoAmt: Number($("f-photos").value),
    VideoAmt: 0,
    HasName: $("f-name").value.trim() ? 1 : 0,
    Description: $("f-desc").value,
    IsDarkCoat: Number($("f-dark").value),
  };
}

function applyTriagePreset(key) {
  const p = SHELTER_TRIAGE_PRESETS[key];
  if (!p) return;
  document.querySelectorAll("#triage-presets .sample-chip").forEach((b) => {
    b.classList.toggle("active", b.dataset.key === key);
  });
  $("f-name").value = p.Name;
  $("f-shelter").value = p.Shelter;
  $("f-type").value = String(p.Type);
  $("f-age").value = String(p.Age);
  $("f-mixed").value = String(p.IsMixedBreed);
  $("f-size").value = String(p.MaturitySize);
  $("f-fur").value = String(p.FurLength);
  $("f-dark").value = String(p.IsDarkCoat);
  $("f-kv").value = String(p.IsKlangValley);
  $("f-vacc").value = String(p.VaccinatedScore);
  $("f-deworm").value = String(p.DewormedScore);
  $("f-steril").value = String(p.SterilizedScore);
  $("f-health").value = String(p.HealthSeverity);
  $("f-photos").value = String(p.PhotoAmt);
  $("f-fee").value = String(p.Fee);
  $("f-qty").value = String(p.Quantity);
  $("f-desc").value = p.Description;
  recomputeTriage();
}

function recomputeTriage() {
  const form = readTriageForm();
  const fMap = buildAdoptionFeatureMap(form);
  const res = evaluateCounterfactualInterventions(
    state.bundle.models.adoption_long_stay,
    state.bundle.interventions,
    fMap
  );

  const riskPct = (res.baseProb * 100).toFixed(1);
  const riskEl = $("kpi-long-risk");
  riskEl.textContent = `${riskPct}%`;
  riskEl.className = `value ${res.baseProb >= 0.42 ? "danger" : res.baseProb >= 0.24 ? "accent" : "teal"}`;
  $("kpi-stay-days").textContent = `${res.baseDays.toFixed(0)} days`;
  $("kpi-board-cost").textContent = `RM ${res.estimatedBoardCostMyr}`;

  renderAttributionBars($("triage-attributions"), res.rankedFactors, 6, true);

  if (res.interventions.length === 0) {
    $("cf-cards").innerHTML = `<div class="tip"><strong>Listing Fully Optimized:</strong> Medical milestones, portraits, and bio completeness are already in place!</div>`;
    return;
  }

  const listingLevers = res.interventions.filter((c) => c.id === "photo_upgrade" || c.id === "story_upgrade");
  const vetMilestones = res.interventions.filter((c) => c.id !== "photo_upgrade" && c.id !== "story_upgrade");
  const urgencyTier = res.baseProb >= 0.42 ? "HIGH URGENCY" : res.baseProb >= 0.24 ? "MODERATE PRIORITY" : "STANDARD CARE";
  const urgencyBadgeCls = res.baseProb >= 0.42 ? "badge-danger" : res.baseProb >= 0.24 ? "badge-amber" : "badge-teal";

  const renderListingCard = (c) => {
    const impactText = c.riskDropPct > 0
      ? `Long-Stay Risk: <strong>−${c.riskDropPct.toFixed(1)}%</strong> • Est. <strong>${c.daysSaved.toFixed(1)} days</strong> saved (~RM ${c.boardingSavedMyr.toFixed(0)})`
      : `Listing quality upgrade (observational delta: ${c.riskDropPct.toFixed(1)}%)`;
    return `
      <div class="cf-card">
        <div class="cf-top">
          <strong>${c.label}</strong>
          <span class="badge badge-teal">Free Listing Uplift (RM 0)</span>
        </div>
        <p class="muted" style="margin: 5px 0 8px;">${c.description}</p>
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
          <span style="font-size:13px;">${impactText}</span>
          <button class="btn btn-sm btn-teal" data-apply-cf="${c.id}" data-cost="0" data-label="${c.label}">
            Apply Free Upgrade
          </button>
        </div>
      </div>
    `;
  };

  const renderVetCard = (c) => {
    const monthlyPct = Math.round((c.costMyr / Math.max(1, res.monthlyCareMyr)) * 100);
    return `
      <div class="cf-card">
        <div class="cf-top">
          <strong>${c.label}</strong>
          <span class="badge ${urgencyBadgeCls}">${urgencyTier} • Sponsor RM ${c.costMyr.toFixed(0)}</span>
        </div>
        <p class="muted" style="margin: 5px 0 8px;">${c.description}</p>
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
          <span style="font-size:13px;">
            Covers essential shelter care (~${monthlyPct}% of RM ${res.monthlyCareMyr.toFixed(0)}/mo board) • <strong>85% direct to shelter</strong>
          </span>
          <button class="btn btn-sm btn-primary" data-apply-cf="${c.id}" data-cost="${c.costMyr}" data-label="${c.label}">
            Fund RM ${c.costMyr.toFixed(0)} (Sandbox)
          </button>
        </div>
      </div>
    `;
  };

  $("cf-cards").innerHTML = `
    ${listingLevers.length ? `<div class="muted" style="font-weight:700; margin-bottom:6px;">A. Model-Verified Listing Uplift Levers (Unconfounded)</div>${listingLevers.map(renderListingCard).join("")}` : ""}
    ${vetMilestones.length ? `<div class="muted" style="font-weight:700; margin:12px 0 6px;">B. Urgency-Allocated Shelter &amp; Vet Micro-Sponsorships</div>${vetMilestones.map(renderVetCard).join("")}` : ""}
    <div class="tip medium" style="margin-top:10px;">
      <strong>Confounding Guardrail (Real 14,993-Row PetFinder.my Finding):</strong>
      In historical PetFinder.my data, <code>Sterilized=Yes</code> correlates with longer stays (+10.6%) due to age/shelter-tenure selection bias (young puppies/kittens adopt fast before spay age, while long-stay adults are sterilized in care). FurLift therefore applies counterfactual risk drops only to unconfounded listing levers (<code>PhotoAmt</code>, <code>DescWords</code>) and uses calibrated Long-Stay Urgency to route veterinary micro-sponsorships honestly.
    </div>
  `;

  document.querySelectorAll("[data-apply-cf]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.applyCf;
      const cost = Number(btn.dataset.cost);
      const label = btn.dataset.label;
      if (id === "vaccinate") $("f-vacc").value = "1";
      if (id === "deworm") $("f-deworm").value = "1";
      if (id === "sterilize") $("f-steril").value = "1";
      if (id === "photo_upgrade") $("f-photos").value = String(Math.max(5, Number($("f-photos").value)));
      if (id === "story_upgrade") {
        $("f-desc").value = `${$("f-desc").value.trim()} Friendly, gentle, litter/leash progressing well, healthy appetite, ready for a loving Malaysian home with full care records.`;
      }
      if (cost > 0) {
        const fee = cost * 0.015;
        const net = cost - fee;
        const shelterAmt = net * 0.85;
        const opsAmt = net * 0.15;
        state.sandboxReceiptsTotalMyr += cost;
        const box = $("sponsorship-receipt");
        box.style.display = "block";
        box.innerHTML = `
          <strong>[SANDBOX DUITNOW QR / FPX RECEIPT]</strong> Funded <strong>${label}</strong> for <strong>${$("f-name").value}</strong><br/>
          Gross: <strong>RM ${cost.toFixed(2)}</strong> • Gateway Fee (1.5%): RM ${fee.toFixed(2)} •
          Direct to <strong>${$("f-shelter").value}</strong> (85%): <strong>RM ${shelterAmt.toFixed(2)}</strong> • PetFinder.my Ops (15%): RM ${opsAmt.toFixed(2)}<br/>
          <em>Profile updated live — observe the newly calibrated Long-Stay Risk above.</em>
        `;
      }
      recomputeTriage();
    });
  });
}

/* ---------------- STUDIO 3: COMMUNITY PLEDGE & ANTI-BOT GUARD ---------------- */
function setGuardInputs(telemetry) {
  $("g-click-ms").value = telemetry.min_inter_click_ms;
  $("g-cadence").value = telemetry.cadence_cv;
  $("g-entropy").value = telemetry.pointer_entropy;
  $("g-hamming").value = telemetry.dhash_min_hamming;
  $("g-act5m").value = telemetry.actions_last_5m;
  $("g-act24h").value = telemetry.actions_last_24h;
  $("g-unique").value = telemetry.unique_pet_ratio;
  $("g-dwell").value = telemetry.dwell_seconds;
  $("g-reuse").value = telemetry.device_reuse_accounts;
  $("g-scroll").value = telemetry.scroll_interaction_ratio;
}

function readGuardInputs() {
  return {
    min_inter_click_ms: Number($("g-click-ms").value),
    cadence_cv: Number($("g-cadence").value),
    pointer_entropy: Number($("g-entropy").value),
    dhash_min_hamming: Number($("g-hamming").value),
    actions_last_5m: Number($("g-act5m").value),
    actions_last_24h: Number($("g-act24h").value),
    unique_pet_ratio: Number($("g-unique").value),
    dwell_seconds: Number($("g-dwell").value),
    device_reuse_accounts: Number($("g-reuse").value),
    scroll_interaction_ratio: Number($("g-scroll").value),
  };
}

function runGuardEvaluation(label, telemetry, recordHashHex = null) {
  const res = evaluatePledgeTrust(state.bundle.models.anti_abuse_guard, telemetry);

  if (!res.isBlocked) {
    state.verifiedMeals += 1;
    state.sponsorPoolRemaining = Math.max(0, state.sponsorPoolRemaining - res.sponsorGrantMyr);
    if (recordHashHex) state.seenDhashes.push(recordHashHex);
  } else {
    state.abuseSavedMyr += 1.0;
  }

  $("kpi-pool-rem").textContent = `RM ${state.sponsorPoolRemaining.toLocaleString("en-MY", { minimumFractionDigits: 2 })}`;
  $("kpi-meals-funded").textContent = String(state.verifiedMeals);
  $("kpi-abuse-saved").textContent = `RM ${state.abuseSavedMyr.toFixed(2)}`;

  const vBox = $("guard-verdict-box");
  vBox.style.background = res.isBlocked ? "#fee2e2" : "#e6f3f1";
  vBox.style.borderColor = res.isBlocked ? "#fca5a5" : "#99d5cc";
  vBox.innerHTML = `
    <strong>${res.verdict}</strong> — Trust Score: <strong>${res.trustScore.toFixed(1)} / 100</strong>
    (Abuse Prob: ${(res.abuseProb * 100).toFixed(1)}%, Gate: ${(res.threshold * 100).toFixed(1)}%)<br/>
    ${res.reason}
  `;

  renderAttributionBars($("guard-attributions"), res.rankedFactors, 6, true);

  const entry = document.createElement("div");
  entry.className = `audit-entry ${res.isBlocked ? "blocked" : "ok"}`;
  entry.innerHTML = `
    <strong>[${new Date().toLocaleTimeString()}] ${label}</strong> — <strong>${res.verdict}</strong>
    (Trust ${res.trustScore.toFixed(1)}%, dHash dist=${telemetry.dhash_min_hamming})<br/>
    ${res.isBlocked ? "Blocked RM 1.00 sponsor drain" : "Unlocked RM 1.00 sponsor meal grant"}
  `;
  $("guard-audit-log").prepend(entry);
}

/* ---------------- STUDIO 4: BENCHMARKS & ECONOMICS ---------------- */
function renderBenchmarksTables() {
  const v = state.bundle.validation;

  const m1Rows = Object.entries(v.adoption_long_stay.baselines)
    .map(([k, m]) => `<tr><td><strong>${k}</strong></td><td>${m.roc_auc.toFixed(4)}</td><td>${m.pr_auc.toFixed(4)}</td><td>${m.brier.toFixed(4)}</td><td>${m.ece !== undefined ? m.ece.toFixed(4) : "--"}</td></tr>`)
    .join("");
  $("tbl-m1-baselines").innerHTML = `<table><thead><tr><th>Model (5-Fold GroupKFold)</th><th>ROC-AUC</th><th>PR-AUC</th><th>Brier</th><th>ECE</th></tr></thead><tbody>${m1Rows}</tbody></table>`;

  const subRows = v.adoption_long_stay.subgroups
    .map((s) => `<tr><td>${s.group}</td><td>${s.count}</td><td>${(s.long_stay_rate * 100).toFixed(1)}%</td><td>${s.roc_auc.toFixed(3)}</td><td>${s.ece.toFixed(4)}</td></tr>`)
    .join("");
  $("tbl-m1-subgroups").innerHTML = `<table><thead><tr><th>Subgroup</th><th>N</th><th>Long-Stay %</th><th>AUC</th><th>ECE</th></tr></thead><tbody>${subRows}</tbody></table>`;

  const m2Rows = Object.entries(v.pawpularity_cv.ablation)
    .map(([k, m]) => `<tr><td><strong>${k}</strong></td><td>${m.rmse.toFixed(3)}</td><td>${m.mae.toFixed(3)}</td><td>${m.r2.toFixed(3)}</td><td>${m.spearman_rho.toFixed(3)}</td></tr>`)
    .join("");
  $("tbl-m2-ablation").innerHTML = `<table><thead><tr><th>Model Variant (5-Fold)</th><th>RMSE ↓</th><th>MAE ↓</th><th>R² ↑</th><th>Spearman ρ ↑</th></tr></thead><tbody>${m2Rows}</tbody></table>`;

  const m3Rows = Object.entries(v.anti_abuse_guard.baselines)
    .map(([k, m]) => `<tr><td><strong>${k}</strong></td><td>${m.roc_auc.toFixed(4)}</td><td>${m.pr_auc.toFixed(4)}</td><td>${m.recall_at_1pct_fpr !== undefined ? (m.recall_at_1pct_fpr * 100).toFixed(1) + "%" : "--"}</td></tr>`)
    .join("");
  $("tbl-m3-baselines").innerHTML = `<table><thead><tr><th>Anti-Abuse Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>Recall @ &le;1% FPR</th></tr></thead><tbody>${m3Rows}</tbody></table>`;

  const sim = v.anti_abuse_guard.sponsor_pool_simulation;
  $("m3-sim-note").textContent = `Sponsor Pool Stress Test (RM ${sim.pool_budget_myr.toFixed(0)} pool, 30% adversarial traffic): Unguarded leakage ${sim.unguarded_leakage_pct}% -> Guarded leakage ${sim.guarded_leakage_pct}%, saving RM ${sim.sponsor_budget_saved_myr.toFixed(2)} for genuine rescues.`;
}

function recomputeEconomics() {
  const res = computeUnitEconomics1kMau({
    mau: Number($("ec-mau").value),
    pawcardConvPct: Number($("ec-paw-conv").value),
    microConvPct: Number($("ec-micro-conv").value),
    microAvgMyr: Number($("ec-micro-avg").value),
    hostingUsdPer1k: Number($("ec-hosting").value),
    paymentFeePct: Number($("ec-pay-fee").value),
    botLeakagePct: state.bundle.validation.anti_abuse_guard.sponsor_pool_simulation.guarded_leakage_pct,
  });

  $("econ-kpis").innerHTML = `
    <div class="kpi"><div class="label">Hosting + AI / 1k MAU</div><div class="value teal">$${res.hostingCostUsdPer1k.toFixed(2)}</div></div>
    <div class="kpi"><div class="label">Gross Raised / Mo</div><div class="value">RM ${res.grossMyr.toLocaleString()}</div></div>
    <div class="kpi"><div class="label">Direct to Shelters (85%)</div><div class="value teal">RM ${res.shelterMyr.toLocaleString()}</div></div>
    <div class="kpi"><div class="label">PetFinder.my Ops (15%)</div><div class="value accent">RM ${res.platformOpsMyr.toLocaleString()}</div></div>
    <div class="kpi"><div class="label">Net Funds (USD)</div><div class="value">$${res.netUsd.toLocaleString()}</div></div>
  `;
  $("econ-breakdown").textContent =
    `Breakdown for ${res.mau.toLocaleString()} MAU: PawCard Pro RM ${res.pawcardGross.toLocaleString()} + Micro-Sponsorships RM ${res.microGross.toLocaleString()} + Bot-Protected Sponsor Pool RM ${res.sponsorGross.toLocaleString()} − Payment Fees RM ${res.paymentFeesMyr.toLocaleString()}. Total Hosting + ML Inference = $${res.totalInfraUsd.toFixed(2)}/mo (${res.infraPctOfRaised.toFixed(3)}% of raised funds).`;
}

/* ---------------- BOOTSTRAP ---------------- */
async function init() {
  const resp = await fetch("./assets/model_bundle.json");
  const rawText = await resp.text();
  state.bundle = JSON.parse(rawText);

  const kb = (rawText.length / 1024).toFixed(1);
  $("pill-bundle").innerHTML = `Bundle: <strong>${kb} KB (3 LightGBM Models)</strong>`;
  const isOfficial = state.bundle.data_source === "petfinder_official_kaggle_data";
  $("pill-provenance").className = `pill ${isOfficial ? "" : "warn"}`;
  $("pill-provenance").innerHTML = `Data Source: <strong>${isOfficial ? "PetFinder.my Official Kaggle Data" : "Calibrated Benchmark (1-Click Kaggle Refit Ready)"}</strong>`;

  // Tab navigation
  const switchTab = (tabId) => {
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const active = b.dataset.tab === tabId;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === tabId);
    });
  };
  document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $("jump-benchmarks").addEventListener("click", (e) => {
    e.preventDefault();
    switchTab("tab-benchmarks");
  });

  // Studio 1: Sample chips & upload
  $("sample-photo-chips").innerHTML = SAMPLE_PHOTOS.map(
    (s) => `<button class="sample-chip" data-id="${s.id}">${s.name}</button>`
  ).join("");
  document.querySelectorAll("#sample-photo-chips .sample-chip").forEach((b) => {
    b.addEventListener("click", () => loadSamplePhoto(b.dataset.id));
  });

  $("photo-upload").addEventListener("change", (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      $("card-pet-name").value = file.name.replace(/\.[^.]+$/, "").slice(0, 18) || "My Pet";
      $("card-subtitle").value = "Custom Uploaded Photo • Analyzed Locally in Browser";
      runPhotoAnalysis(img, true);
      URL.revokeObjectURL(url);
    };
    img.src = url;
  });

  $("btn-enhance-photo").addEventListener("click", () => applyPhotoEnhancement());
  $("btn-reset-photo").addEventListener("click", () => {
    if (state.activeSourceCanvas) runPhotoAnalysis(state.activeSourceCanvas, false);
  });
  ["card-pet-name", "card-shelter-name", "card-subtitle", "card-care-line"].forEach((id) => {
    $(id).addEventListener("input", refreshPawCardPreview);
  });

  $("btn-unlock-pawcard").addEventListener("click", () => {
    state.isPawCardUnlocked = true;
    refreshPawCardPreview();
    const box = $("pawcard-receipt");
    box.style.display = "block";
    box.innerHTML = `
      <strong>[SANDBOX DUITNOW QR / FPX RECEIPT] PawCard Pro HD Unlocked!</strong><br/>
      Amount: <strong>RM 9.00</strong> (~US$2.02) • Gateway Fee (1.5%): RM 0.14 •
      Direct to <strong>${$("card-shelter-name").value}</strong> (85%): <strong>RM 7.53</strong> •
      PetFinder.my Ops (15%): RM 1.33.<br/>
      <em>Watermark removed — click "Download Poster PNG" or export the 12-month Care Calendar (.ics).</em>
    `;
  });

  $("btn-download-pawcard").addEventListener("click", () => {
    const a = document.createElement("a");
    const slug = ($("card-pet-name").value.trim() || "pawcard").toLowerCase().replace(/[^a-z0-9]+/g, "-");
    a.download = `furlift-${slug}-pawcard.png`;
    a.href = $("pawcard-canvas").toDataURL("image/png");
    a.click();
  });

  $("btn-download-ics").addEventListener("click", () => {
    const ics = generatePetCareIcs($("card-pet-name").value.trim() || "Pet", $("card-shelter-name").value.trim() || "PetFinder.my");
    const blob = new Blob([ics], { type: "text/calendar;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.download = "furlift-pet-care-calendar.ics";
    a.href = url;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  // Studio 2: Triage presets & form bindings
  $("triage-presets").innerHTML = Object.entries(SHELTER_TRIAGE_PRESETS)
    .map(([k, p]) => `<button class="sample-chip" data-key="${k}">${p.label}</button>`)
    .join("");
  document.querySelectorAll("#triage-presets .sample-chip").forEach((b) => {
    b.addEventListener("click", () => applyTriagePreset(b.dataset.key));
  });
  ["f-name", "f-shelter", "f-type", "f-age", "f-mixed", "f-size", "f-fur", "f-dark", "f-kv", "f-vacc", "f-deworm", "f-steril", "f-health", "f-photos", "f-fee", "f-qty", "f-desc"].forEach((id) => {
    $(id).addEventListener("input", recomputeTriage);
    $(id).addEventListener("change", recomputeTriage);
  });

  // Studio 3: Anti-abuse presets & live photo pledge
  $("attack-preset-btns").innerHTML = Object.entries(ATTACK_PRESETS)
    .map(([k, p]) => `<button class="sample-chip" data-attack="${k}">${p.label}</button>`)
    .join("");
  document.querySelectorAll("#attack-preset-btns .sample-chip").forEach((b) => {
    b.addEventListener("click", () => {
      const p = ATTACK_PRESETS[b.dataset.attack];
      setGuardInputs(p.telemetry);
      runGuardEvaluation(p.label, p.telemetry, null);
    });
  });

  $("btn-eval-guard").addEventListener("click", () => {
    runGuardEvaluation("Custom Telemetry Event", readGuardInputs(), null);
  });

  $("btn-live-pledge").addEventListener("click", () => {
    const now = Date.now();
    state.pledgeTimestamps.push(now);
    const intervals = [];
    for (let i = 1; i < state.pledgeTimestamps.length; i++) {
      intervals.push(state.pledgeTimestamps[i] - state.pledgeTimestamps[i - 1]);
    }
    const minMs = intervals.length ? Math.min(...intervals) : Math.max(1800, now - state.sessionStartMs);
    const dist = findNearestDhashDistance(state.activeDhash || "a5c39f128e4b7d21", state.seenDhashes);
    const liveTel = {
      min_inter_click_ms: Math.round(minMs),
      cadence_cv: 0.44,
      pointer_entropy: 2.35,
      dhash_min_hamming: dist,
      actions_last_5m: state.pledgeTimestamps.length,
      actions_last_24h: state.pledgeTimestamps.length,
      unique_pet_ratio: dist <= 6 ? 0.25 : 0.95,
      dwell_seconds: Math.max(6.0, Math.round((now - state.sessionStartMs) / 1000)),
      device_reuse_accounts: 1,
      scroll_interaction_ratio: 0.85,
    };
    setGuardInputs(liveTel);
    runGuardEvaluation(`Live Photo Pledge (${$("card-pet-name").value || "Pet"})`, liveTel, state.activeDhash);
  });

  $("btn-clear-hashes").addEventListener("click", () => {
    state.seenDhashes = [];
    state.pledgeTimestamps = [];
    $("guard-verdict-box").innerHTML = "Seen perceptual dHash registry cleared. Submit a fresh photo pledge to test.";
  });

  // Studio 4: Benchmarks & Economics
  renderBenchmarksTables();
  ["ec-mau", "ec-paw-conv", "ec-micro-conv", "ec-micro-avg", "ec-hosting", "ec-pay-fee"].forEach((id) => {
    $(id).addEventListener("input", recomputeEconomics);
    $(id).addEventListener("change", recomputeEconomics);
  });
  recomputeEconomics();

  // Initialize default views
  loadSamplePhoto("kopi_cage");
  applyTriagePreset("urgent_kampung");
}

init().catch((err) => {
  console.error("FurLift initialization failed:", err);
  document.body.insertAdjacentHTML(
    "afterbegin",
    `<div style="background:#fee2e2;color:#991b1b;padding:12px 20px;font-weight:700;">Failed to load model_bundle.json: ${err.message}</div>`
  );
});
