/**
 * Deterministic 128x128 Pixel-Math Computer Vision Extractor, 64-bit Perceptual dHash,
 * Data-Guided Client-Side Auto-Enhancer, and PawCard Pro Poster Renderer.
 *
 * Mirrors src/furlift/cv_features.py to < 1e-5 float parity and 0-bit dHash parity.
 */

export const CV_GRID_SIZE = 128;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function round6(v) {
  return Math.round(v * 1e6) / 1e6;
}

function extractCoreFromLuminanceAndRgb(rArr, gArr, bArr, yArr, origWidth, origHeight) {
  const N = CV_GRID_SIZE;
  const total = N * N;

  let sumY = 0;
  let sumR = 0;
  let sumB = 0;
  let shadowClip = 0;
  let highlightClip = 0;
  let sumSat = 0;
  const satArr = new Float64Array(total);

  for (let i = 0; i < total; i++) {
    const r = rArr[i];
    const g = gArr[i];
    const b = bArr[i];
    const y = yArr[i];
    sumY += y;
    sumR += r;
    sumB += b;
    if (y < 0.08) shadowClip += 1;
    if (y > 0.94) highlightClip += 1;
    const cmax = Math.max(r, g, b);
    const cmin = Math.min(r, g, b);
    const sat = (cmax - cmin) / (cmax + 1e-6);
    satArr[i] = sat;
    sumSat += sat;
  }

  const lumaMean = sumY / total;
  const satMean = sumSat / total;

  let varY = 0;
  let varSat = 0;
  for (let i = 0; i < total; i++) {
    const dy = yArr[i] - lumaMean;
    varY += dy * dy;
    const ds = satArr[i] - satMean;
    varSat += ds * ds;
  }
  const lumaStd = Math.sqrt(varY / total);
  const satStd = Math.sqrt(varSat / total);
  const shadowClipRatio = shadowClip / total;
  const highlightClipRatio = highlightClip / total;
  const warmthRbRatio = clamp((sumR / total + 0.05) / (sumB / total + 0.05), 0.4, 2.5);

  // 4-neighbor Laplacian and simple gradient on interior [1..126]
  const nInt = N - 2;
  const lapAll = new Float64Array(nInt * nInt);
  let sumLap = 0;
  let sumLapCenter = 0;
  let countLapCenter = 0;
  let sumLapBorder = 0;
  let countLapBorder = 0;
  let edgeCount = 0;
  let borderEdgeCount = 0;

  let idx = 0;
  for (let y = 1; y < N - 1; y++) {
    const rowOff = y * N;
    const inCenterY = y >= 32 && y < 96;
    for (let x = 1; x < N - 1; x++) {
      const c = rowOff + x;
      const lap = 4.0 * yArr[c] - yArr[c - N] - yArr[c + N] - yArr[c - 1] - yArr[c + 1];
      lapAll[idx] = lap;
      sumLap += lap;

      const isCenter = inCenterY && x >= 32 && x < 96;
      if (isCenter) {
        sumLapCenter += lap;
        countLapCenter += 1;
      } else {
        sumLapBorder += lap;
        countLapBorder += 1;
      }

      const grad = Math.abs(yArr[c + 1] - yArr[c - 1]) + Math.abs(yArr[c + N] - yArr[c - N]);
      if (grad > 0.16) {
        edgeCount += 1;
        if (!isCenter) borderEdgeCount += 1;
      }
      idx += 1;
    }
  }

  const meanLap = sumLap / lapAll.length;
  const meanLapCenter = sumLapCenter / countLapCenter;
  const meanLapBorder = sumLapBorder / countLapBorder;

  let lapVarSum = 0;
  let lapVarCenterSum = 0;
  let lapVarBorderSum = 0;
  idx = 0;
  for (let y = 1; y < N - 1; y++) {
    const inCenterY = y >= 32 && y < 96;
    for (let x = 1; x < N - 1; x++) {
      const lap = lapAll[idx];
      const dl = lap - meanLap;
      lapVarSum += dl * dl;
      if (inCenterY && x >= 32 && x < 96) {
        const dc = lap - meanLapCenter;
        lapVarCenterSum += dc * dc;
      } else {
        const db = lap - meanLapBorder;
        lapVarBorderSum += db * db;
      }
      idx += 1;
    }
  }

  const lapVar = lapVarSum / lapAll.length;
  const laplacianSharpness = Math.log1p(1000.0 * lapVar);
  const centerLapVar = lapVarCenterSum / countLapCenter;
  const borderLapVar = lapVarBorderSum / countLapBorder;
  const centerSharpnessRatio = clamp((centerLapVar + 1e-5) / (borderLapVar + 1e-5), 0.1, 6.0);

  const edgeDensity = edgeCount / lapAll.length;
  const borderEdgeDensity = borderEdgeCount / countLapBorder;

  // Center vs border luminance saliency & 16-bin border histogram
  let sumYC = 0;
  let cntYC = 0;
  let sumYB = 0;
  let cntYB = 0;
  const hist = new Float64Array(16);
  let frameCount = 0;
  let frameExtreme = 0;

  for (let y = 0; y < N; y++) {
    const rowOff = y * N;
    const isFrameY = y < 6 || y >= N - 6;
    const isCenterY = y >= 32 && y < 96;
    for (let x = 0; x < N; x++) {
      const val = yArr[rowOff + x];
      if (isCenterY && x >= 32 && x < 96) {
        sumYC += val;
        cntYC += 1;
      } else {
        sumYB += val;
        cntYB += 1;
        const bin = Math.min(15, Math.max(0, Math.floor(val * 16.0)));
        hist[bin] += 1;
      }
      if (isFrameY || x < 6 || x >= N - 6) {
        frameCount += 1;
        if (val > 0.95 || val < 0.05) frameExtreme += 1;
      }
    }
  }

  const meanYC = sumYC / cntYC;
  const meanYB = sumYB / cntYB;
  let varYC = 0;
  let varYB = 0;
  for (let y = 0; y < N; y++) {
    const rowOff = y * N;
    const isCenterY = y >= 32 && y < 96;
    for (let x = 0; x < N; x++) {
      const val = yArr[rowOff + x];
      if (isCenterY && x >= 32 && x < 96) {
        const d = val - meanYC;
        varYC += d * d;
      } else {
        const d = val - meanYB;
        varYB += d * d;
      }
    }
  }
  const stdYC = Math.sqrt(varYC / cntYC);
  const stdYB = Math.sqrt(varYB / cntYB);
  const centerContrastSaliency = Math.abs(meanYC - meanYB) + 0.5 * Math.max(0.0, stdYC - stdYB);

  let borderEntropy = 0;
  for (let b = 0; b < 16; b++) {
    if (hist[b] > 0) {
      const p = hist[b] / cntYB;
      borderEntropy -= p * Math.log2(p);
    }
  }
  const bgClutterEntropy = borderEntropy * borderEdgeDensity;

  // Frame & center split seam detector
  const extremeFrame = frameExtreme / frameCount;
  let vSeamSum = 0;
  let hSeamSum = 0;
  for (let i = 0; i < N; i++) {
    vSeamSum += Math.abs(yArr[i * N + 64] - yArr[i * N + 63]);
    hSeamSum += Math.abs(yArr[64 * N + i] - yArr[63 * N + i]);
  }
  let neighborDiffSum = 0;
  for (let y = 0; y < N; y++) {
    const rowOff = y * N;
    for (let x = 1; x < N; x++) {
      neighborDiffSum += Math.abs(yArr[rowOff + x] - yArr[rowOff + x - 1]);
    }
  }
  const neighborAvg = neighborDiffSum / (N * (N - 1)) + 1e-4;
  const seamRatio = clamp((Math.max(vSeamSum / N, hSeamSum / N) / neighborAvg - 1.5) / 6.0, 0.0, 1.0);
  const borderUniformityCollage = clamp(0.65 * extremeFrame + 0.35 * seamRatio, 0.0, 1.0);

  const aspectDeviation = Math.abs(Math.log(Math.max(1.0, origWidth) / Math.max(1.0, origHeight)));

  return {
    luma_mean: round6(lumaMean),
    luma_std: round6(lumaStd),
    shadow_clip_ratio: round6(shadowClipRatio),
    highlight_clip_ratio: round6(highlightClipRatio),
    sat_mean: round6(satMean),
    sat_std: round6(satStd),
    warmth_rb_ratio: round6(warmthRbRatio),
    laplacian_sharpness: round6(laplacianSharpness),
    center_sharpness_ratio: round6(centerSharpnessRatio),
    center_contrast_saliency: round6(centerContrastSaliency),
    edge_density: round6(edgeDensity),
    bg_clutter_entropy: round6(bgClutterEntropy),
    border_uniformity_collage: round6(borderUniformityCollage),
    aspect_deviation: round6(aspectDeviation),
  };
}

function computeDhashFromLuminance(yArr) {
  const N = CV_GRID_SIZE;
  const grid = new Float64Array(8 * 9);
  for (let row = 0; row < 8; row++) {
    const r0 = Math.floor((row * N) / 8);
    const r1 = Math.floor(((row + 1) * N) / 8);
    for (let col = 0; col < 9; col++) {
      const c0 = Math.floor((col * N) / 9);
      const c1 = Math.floor(((col + 1) * N) / 9);
      let s = 0;
      let cnt = 0;
      for (let y = r0; y < r1; y++) {
        const off = y * N;
        for (let x = c0; x < c1; x++) {
          s += yArr[off + x];
          cnt += 1;
        }
      }
      grid[row * 9 + col] = s / cnt;
    }
  }
  let bits = 0n;
  for (let row = 0; row < 8; row++) {
    for (let col = 0; col < 8; col++) {
      const bit = grid[row * 9 + col] > grid[row * 9 + col + 1] ? 1n : 0n;
      bits = (bits << 1n) | bit;
    }
  }
  return bits.toString(16).padStart(16, "0");
}

export function extractFromRgb128(rgbBytes, origWidth = 128, origHeight = 128) {
  const total = CV_GRID_SIZE * CV_GRID_SIZE;
  const rArr = new Float64Array(total);
  const gArr = new Float64Array(total);
  const bArr = new Float64Array(total);
  const yArr = new Float64Array(total);
  for (let i = 0; i < total; i++) {
    const r = rgbBytes[i * 3] / 255.0;
    const g = rgbBytes[i * 3 + 1] / 255.0;
    const b = rgbBytes[i * 3 + 2] / 255.0;
    rArr[i] = r;
    gArr[i] = g;
    bArr[i] = b;
    yArr[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }
  return {
    features: extractCoreFromLuminanceAndRgb(rArr, gArr, bArr, yArr, origWidth, origHeight),
    dhash: computeDhashFromLuminance(yArr),
  };
}

export function extractFromRgba128(rgbaBytes, origWidth = 128, origHeight = 128) {
  const total = CV_GRID_SIZE * CV_GRID_SIZE;
  const rArr = new Float64Array(total);
  const gArr = new Float64Array(total);
  const bArr = new Float64Array(total);
  const yArr = new Float64Array(total);
  for (let i = 0; i < total; i++) {
    const r = rgbaBytes[i * 4] / 255.0;
    const g = rgbaBytes[i * 4 + 1] / 255.0;
    const b = rgbaBytes[i * 4 + 2] / 255.0;
    rArr[i] = r;
    gArr[i] = g;
    bArr[i] = b;
    yArr[i] = 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }
  return {
    features: extractCoreFromLuminanceAndRgb(rArr, gArr, bArr, yArr, origWidth, origHeight),
    dhash: computeDhashFromLuminance(yArr),
  };
}

export function dhashHammingDistance(hexA, hexB) {
  let xor = BigInt("0x" + hexA) ^ BigInt("0x" + hexB);
  let count = 0;
  while (xor > 0n) {
    xor &= xor - 1n;
    count += 1;
  }
  return count;
}

export function analyzeCanvasOrImage(sourceEl) {
  const origW = sourceEl.naturalWidth || sourceEl.width || 128;
  const origH = sourceEl.naturalHeight || sourceEl.height || 128;
  const c = document.createElement("canvas");
  c.width = CV_GRID_SIZE;
  c.height = CV_GRID_SIZE;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(sourceEl, 0, 0, CV_GRID_SIZE, CV_GRID_SIZE);
  const imgData = ctx.getImageData(0, 0, CV_GRID_SIZE, CV_GRID_SIZE);
  const res = extractFromRgba128(imgData.data, origW, origH);
  return { ...res, origWidth: origW, origHeight: origH };
}

export function generatePhotoCoachingTips(features, pawpularityScore) {
  const tips = [];
  if (features.luma_mean < 0.38 || features.shadow_clip_ratio > 0.18) {
    tips.push({
      severity: "high",
      title: "Underexposed / dark shadows",
      detail: `Mean brightness is ${(features.luma_mean * 100).toFixed(0)}% (ideal 48–64%). Lift exposure & midtones so eyes pop.`,
    });
  } else if (features.luma_mean > 0.78 || features.highlight_clip_ratio > 0.16) {
    tips.push({
      severity: "medium",
      title: "Washed-out highlights",
      detail: "Slightly pull highlights down and deepen contrast so fur texture remains crisp.",
    });
  }
  if (features.laplacian_sharpness < 1.85) {
    tips.push({
      severity: "high",
      title: "Soft focus / motion blur",
      detail: `Sharpness index ${features.laplacian_sharpness.toFixed(2)} is below top-quartile portraits. Apply mild clarity sharpening or reshoot in daylight.`,
    });
  }
  if (features.bg_clutter_entropy > 0.42 || features.center_sharpness_ratio < 0.95) {
    tips.push({
      severity: "high",
      title: "Distracting background clutter",
      detail: "Cage bars or busy edges pull attention away from the pet. Smart center crop + gentle peripheral softening improves focus.",
    });
  }
  if (features.border_uniformity_collage > 0.22) {
    tips.push({
      severity: "medium",
      title: "Collage / screenshot borders detected",
      detail: "Trim white/black letterbox frames and text overlays — clean single-pet portraits outperform collages.",
    });
  }
  if (features.warmth_rb_ratio < 0.94) {
    tips.push({
      severity: "low",
      title: "Cool fluorescent lighting cast",
      detail: "Warm the color temperature slightly (+8% red/amber) for a welcoming home-ready feel.",
    });
  }
  if (tips.length === 0) {
    tips.push({
      severity: "good",
      title: "Strong portrait fundamentals",
      detail: `Balanced exposure, crisp subject focus, and clean framing (score ${pawpularityScore.toFixed(1)}/100). Ready for PawCard Pro export!`,
    });
  }
  return tips;
}

/**
 * Data-guided 1-click pixel enhancer running 100% locally in HTML5 Canvas.
 * Returns an enhanced canvas so the app re-runs real CV + LightGBM inference on the result.
 */
export function autoEnhancePetPhoto(sourceEl, features, targetSize = 640) {
  const srcW = sourceEl.naturalWidth || sourceEl.width || 512;
  const srcH = sourceEl.naturalHeight || sourceEl.height || 512;

  // Smart crop: trim collage borders & square-center awkward aspect ratios
  const trimFrac = features.border_uniformity_collage > 0.20 ? 0.08 : 0.0;
  const cropSide = Math.min(srcW, srcH) * (1.0 - 2.0 * trimFrac);
  const sx = Math.max(0, (srcW - cropSide) / 2);
  const sy = Math.max(0, (srcH - cropSide) / 2);

  const canvas = document.createElement("canvas");
  canvas.width = targetSize;
  canvas.height = targetSize;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(sourceEl, sx, sy, cropSide, cropSide, 0, 0, targetSize, targetSize);

  const img = ctx.getImageData(0, 0, targetSize, targetSize);
  const data = img.data;

  // Compute adaptive tone & color parameters directly from measured CV features
  const gamma = features.luma_mean < 0.48 ? clamp(0.62 + features.luma_mean * 0.72, 0.58, 0.94)
    : features.luma_mean > 0.72 ? 1.15 : 0.96;
  const contrast = features.luma_std < 0.19 ? 1.18 : 1.06;
  const warmGainR = features.warmth_rb_ratio < 1.08 ? 1.07 : 1.01;
  const warmGainB = features.warmth_rb_ratio < 1.08 ? 0.94 : 1.0;
  const satBoost = features.sat_mean < 0.26 ? 1.18 : 1.06;

  // Step 1: Gamma + contrast + warmth + gentle radial vignette to boost center saliency
  const half = targetSize / 2;
  const maxR2 = half * half * 2;
  for (let y = 0; y < targetSize; y++) {
    const dy = y - half;
    for (let x = 0; x < targetSize; x++) {
      const dx = x - half;
      const distNorm = (dx * dx + dy * dy) / maxR2;
      // Softly darken cluttered outer edges while lifting center subject
      const radialGain = distNorm < 0.24 ? 1.05 : 1.05 - (distNorm - 0.24) * 0.28;

      const p = (y * targetSize + x) * 4;
      let r = Math.pow(data[p] / 255.0, gamma) * warmGainR;
      let g = Math.pow(data[p + 1] / 255.0, gamma);
      let b = Math.pow(data[p + 2] / 255.0, gamma) * warmGainB;

      r = (r - 0.5) * contrast + 0.5;
      g = (g - 0.5) * contrast + 0.5;
      b = (b - 0.5) * contrast + 0.5;

      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      r = (lum + (r - lum) * satBoost) * radialGain;
      g = (lum + (g - lum) * satBoost) * radialGain;
      b = (lum + (b - lum) * satBoost) * radialGain;

      data[p] = clamp(Math.round(r * 255), 0, 255);
      data[p + 1] = clamp(Math.round(g * 255), 0, 255);
      data[p + 2] = clamp(Math.round(b * 255), 0, 255);
    }
  }

  // Step 2: Center-selective unsharp mask + soft peripheral bokeh (raises center_sharpness_ratio!)
  const copy = new Uint8ClampedArray(data);
  const w = targetSize;
  const sharpAmt = features.laplacian_sharpness < 2.2 ? 0.65 : 0.35;
  for (let y = 1; y < w - 1; y++) {
    const inCenterY = y >= w * 0.20 && y <= w * 0.80;
    for (let x = 1; x < w - 1; x++) {
      const inCenter = inCenterY && x >= w * 0.20 && x <= w * 0.80;
      const p = (y * w + x) * 4;
      for (let c = 0; c < 3; c++) {
        const avg = (
          copy[p - 4 + c] + copy[p + 4 + c] + copy[p - w * 4 + c] + copy[p + w * 4 + c]
        ) * 0.25;
        if (inCenter) {
          const val = copy[p + c] + sharpAmt * (copy[p + c] - avg);
          data[p + c] = clamp(Math.round(val), 0, 255);
        } else {
          // Subtle peripheral softening reduces background cage/tile clutter
          const val = copy[p + c] * 0.45 + avg * 0.55;
          data[p + c] = clamp(Math.round(val), 0, 255);
        }
      }
    }
  }

  ctx.putImageData(img, 0, 0);
  return canvas;
}

/**
 * Render an Instagram/WhatsApp-ready 900x1125 PawCard Pro adoption/pet-parent poster PNG.
 */
export function renderPawCardPoster(targetCanvas, photoCanvas, meta) {
  const W = 900;
  const H = 1125;
  targetCanvas.width = W;
  targetCanvas.height = H;
  const ctx = targetCanvas.getContext("2d");

  // Warm archival cream card base
  ctx.fillStyle = "#fbf7f0";
  ctx.fillRect(0, 0, W, H);

  // Subtle decorative top terracotta accent band
  ctx.fillStyle = "#c95b3c";
  ctx.fillRect(0, 0, W, 16);

  // Header brand bar
  ctx.fillStyle = "#1f2937";
  ctx.font = "700 28px Georgia, serif";
  ctx.fillText("FurLift × PetFinder.my", 48, 72);

  ctx.fillStyle = "#246a64";
  ctx.font = "600 18px system-ui, sans-serif";
  ctx.fillText(meta.isUnlocked ? "PAWCARD PRO • SHELTER CARE EDITION" : "FREE PREVIEW • UNLOCK HD FOR RM 9", 48, 102);

  // Score pill top-right
  ctx.fillStyle = "#246a64";
  ctx.beginPath();
  ctx.roundRect(W - 248, 40, 200, 68, 14);
  ctx.fill();
  ctx.fillStyle = "#ffffff";
  ctx.font = "700 30px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(`${Number(meta.score).toFixed(1)} / 100`, W - 148, 76);
  ctx.font = "500 13px system-ui, sans-serif";
  ctx.fillText("AI PAWPULARITY SCORE", W - 148, 97);
  ctx.textAlign = "left";

  // Framed pet portrait
  const px = 48;
  const py = 132;
  const pw = 804;
  const ph = 640;
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(px, py, pw, ph, 22);
  ctx.clip();
  const srcW = photoCanvas.naturalWidth || photoCanvas.width;
  const srcH = photoCanvas.naturalHeight || photoCanvas.height;
  const scale = Math.max(pw / srcW, ph / srcH);
  const dw = srcW * scale;
  const dh = srcH * scale;
  ctx.drawImage(photoCanvas, px + (pw - dw) / 2, py + (ph - dh) / 2, dw, dh);

  // Subtle bottom gradient caption overlay
  const grad = ctx.createLinearGradient(0, py + ph - 140, 0, py + ph);
  grad.addColorStop(0, "rgba(15, 23, 42, 0)");
  grad.addColorStop(1, "rgba(15, 23, 42, 0.72)");
  ctx.fillStyle = grad;
  ctx.fillRect(px, py + ph - 140, pw, 140);

  ctx.fillStyle = "#ffffff";
  ctx.font = "700 44px Georgia, serif";
  ctx.fillText(meta.petName || "Kopi", px + 30, py + ph - 52);
  ctx.font = "500 20px system-ui, sans-serif";
  ctx.fillStyle = "#f1f5f9";
  ctx.fillText(meta.subtitle || "Selangor Rescue • Ready for a Loving Home", px + 30, py + ph - 22);

  // Watermark only when NOT unlocked
  if (!meta.isUnlocked) {
    ctx.save();
    ctx.translate(W / 2, py + ph / 2);
    ctx.rotate(-0.32);
    ctx.fillStyle = "rgba(255,255,255,0.42)";
    ctx.font = "800 54px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("PREVIEW • RM 9 FUNDS 7 MEALS", 0, 0);
    ctx.restore();
  }
  ctx.restore();

  // Care & fundraising badges section
  const by = 804;
  ctx.fillStyle = "#ffffff";
  ctx.strokeStyle = "#e6dccf";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(48, by, 804, 174, 18);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = "#1f2937";
  ctx.font = "700 22px system-ui, sans-serif";
  ctx.fillText(meta.shelterName || "Designated Shelter: PAWS Selangor / PetFinder.my Rescue Fund", 74, by + 44);

  ctx.fillStyle = "#475569";
  ctx.font = "500 18px system-ui, sans-serif";
  ctx.fillText(meta.careLine || "Vaccination & Care Goal: RM 45 • Transparent Split: 85% Shelter / 15% Platform Ops", 74, by + 82);

  const pills = meta.pills || ["Zero-Cost Client AI", "85% Direct to Shelter", "DuitNow QR Ready"];
  let pillX = 74;
  for (const p of pills) {
    ctx.font = "600 16px system-ui, sans-serif";
    const tw = ctx.measureText(p).width + 32;
    ctx.fillStyle = "#f2ebe1";
    ctx.beginPath();
    ctx.roundRect(pillX, by + 106, tw, 38, 19);
    ctx.fill();
    ctx.fillStyle = "#9a3412";
    ctx.fillText(p, pillX + 16, by + 131);
    pillX += tw + 12;
  }

  // Footer with deterministic visual QR badge
  ctx.fillStyle = "#1e293b";
  ctx.font = "600 18px system-ui, sans-serif";
  ctx.fillText("Scan or share to support verified Malaysian animal rescues", 48, 1034);
  ctx.fillStyle = "#64748b";
  ctx.font = "400 16px system-ui, sans-serif";
  ctx.fillText("Generated 100% locally in-browser • $0.00 AI server cost • MIT Open Source", 48, 1066);

  // Decorative deterministic QR-like campaign matrix from dHash
  const qx = W - 148;
  const qy = 994;
  const cell = 10;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(qx - 6, qy - 6, cell * 8 + 12, cell * 8 + 12);
  ctx.strokeStyle = "#cbd5e1";
  ctx.strokeRect(qx - 6, qy - 6, cell * 8 + 12, cell * 8 + 12);
  const hashBig = BigInt("0x" + (meta.dhash || "a5c39f128e4b7d21"));
  ctx.fillStyle = "#1e293b";
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const bit = (hashBig >> BigInt(63 - (r * 8 + c))) & 1n;
      if (bit === 1n || (r < 2 && c < 2) || (r < 2 && c > 5) || (r > 5 && c < 2)) {
        ctx.fillRect(qx + c * cell, qy + r * cell, cell - 1, cell - 1);
      }
    }
  }
}
