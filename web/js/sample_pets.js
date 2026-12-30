/**
 * Realistic Malaysian shelter rescue presets and procedural HTML5 Canvas pet portrait generator
 * so judges can test all CV, Pawpularity, Counterfactual, and dHash flows in 1 click without
 * scraping live PetFinder.my listings.
 */

export const SAMPLE_PHOTOS = [
  {
    id: "kopi_cage",
    name: "Kopi",
    subtitle: "3yo Kampung Dog • Dim Shelter Kennel (Needs Lift)",
    shelter: "PAWS Animal Welfare Society, Subang",
    careGoal: "Core Vaccination (RM 45) + Spay/Neuter (RM 120)",
    pills: ["Unvaccinated", "Long-Stay Risk", "85% Direct to PAWS"],
    renderSpec: {
      species: "dog",
      coat: ["#3b2c23", "#5a4233", "#261b15"],
      bgTop: "#272d34",
      bgBottom: "#1d2228",
      exposure: 0.62,
      cageBars: true,
      blurPx: 1.8,
      collageBorder: false,
      warmTint: -14,
      eyeOpen: true,
    },
  },
  {
    id: "mochi_blur",
    name: "Mochi",
    subtitle: "8mo Calico Cat • Soft Motion Focus",
    shelter: "SPCA Selangor, Ampang Jaya",
    careGoal: "Deworming Shield (RM 25) + 30-Day Litter Fund",
    pills: ["Needs Deworming", "Soft Focus Photo", "Zero-Cost AI Coach"],
    renderSpec: {
      species: "cat",
      coat: ["#efe7dc", "#d9823b", "#3d3531"],
      bgTop: "#7f8f8b",
      bgBottom: "#5d6c68",
      exposure: 0.92,
      cageBars: false,
      blurPx: 3.4,
      collageBorder: false,
      warmTint: -4,
      eyeOpen: true,
    },
  },
  {
    id: "boba_collage",
    name: "Boba",
    subtitle: "2yo Mixed Terrier • Screenshot Collage Frame",
    shelter: "FurryKids Safehaven, Seremban",
    careGoal: "Subsidized Neuter (RM 120)",
    pills: ["Collage Frame Detected", "Needs Crop", "DuitNow Ready"],
    renderSpec: {
      species: "dog",
      coat: ["#c79b63", "#dfb985", "#7a5933"],
      bgTop: "#6d7480",
      bgBottom: "#545b66",
      exposure: 0.88,
      cageBars: false,
      blurPx: 0.8,
      collageBorder: true,
      warmTint: -8,
      eyeOpen: true,
    },
  },
  {
    id: "oyen_clinic",
    name: "Oyen",
    subtitle: "1.5yo Ginger Tabby • Cool Clinic Lighting",
    shelter: "Independent Rescuer • Petaling Jaya",
    careGoal: "Core FVRCP Vaccine (RM 45)",
    pills: ["Solo Rescuer", "Cool Tint", "PawCard Ready"],
    renderSpec: {
      species: "cat",
      coat: ["#d9863b", "#f0a960", "#9c551c"],
      bgTop: "#89a3b5",
      bgBottom: "#6d8596",
      exposure: 0.86,
      cageBars: false,
      blurPx: 0.4,
      collageBorder: false,
      warmTint: -22,
      eyeOpen: true,
    },
  },
  {
    id: "luna_studio",
    name: "Luna",
    subtitle: "10mo Golden Pup • Bright Warm Daylight Portrait",
    shelter: "KL Community Foster Network",
    careGoal: "PawCard Pro Poster -> Funds 7 Shelter Meals",
    pills: ["Top-Quartile Photo", "Vaccinated", "Pet Parent Favorite"],
    renderSpec: {
      species: "dog",
      coat: ["#d9a45b", "#f2cb8a", "#9c6d2c"],
      bgTop: "#d9c9b2",
      bgBottom: "#bfa98e",
      exposure: 1.06,
      cageBars: false,
      blurPx: 0.0,
      collageBorder: false,
      warmTint: 16,
      eyeOpen: true,
    },
  },
];

export const SHELTER_TRIAGE_PRESETS = {
  urgent_kampung: {
    label: "Kopi — Urgent Adult Dark Kampung Dog (Outside KV)",
    Name: "Kopi",
    Shelter: "FurryKids Safehaven, Negeri Sembilan",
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
    IsDarkCoat: 1,
    Description: "Rescued stray kampung dog with minor paw limp. Urgent shelter foster or medical sponsor needed.",
  },
  unvacc_kitten: {
    label: "Mochi — Unvaccinated Street Kitten (Selangor)",
    Name: "Mochi",
    Shelter: "SPCA Selangor",
    Type: 2,
    Age: 6,
    IsMixedBreed: 1,
    Gender: 2,
    MaturitySize: 1,
    FurLength: 1,
    VaccinatedScore: 0,
    DewormedScore: 0,
    SterilizedScore: 0,
    HealthSeverity: 0,
    Quantity: 2,
    Fee: 50,
    IsKlangValley: 1,
    PhotoAmt: 2,
    VideoAmt: 0,
    HasName: 1,
    IsDarkCoat: 0,
    Description: "Two shy kittens rescued near market. Need basic deworming and first vaccination before adoption.",
  },
  ready_fluffy: {
    label: "Luna — Vaccinated Young Fluffy Cat (KL)",
    Name: "Luna",
    Shelter: "KL Foster Network",
    Type: 2,
    Age: 4,
    IsMixedBreed: 0,
    Gender: 2,
    MaturitySize: 1,
    FurLength: 3,
    VaccinatedScore: 1,
    DewormedScore: 1,
    SterilizedScore: 1,
    HealthSeverity: 0,
    Quantity: 1,
    Fee: 0,
    IsKlangValley: 1,
    PhotoAmt: 6,
    VideoAmt: 1,
    HasName: 1,
    IsDarkCoat: 0,
    Description: "Friendly, playful, litter trained and vaccinated fluffy kitten. Very sweet, gentle, healthy and loving with kids and other cats in Klang Valley.",
  },
};

/**
 * Draw a crisp, visually charming sample pet portrait onto a Canvas so judges can test
 * pixel-level CV analysis & auto-enhancement immediately without external image CORS issues.
 */
export function renderSamplePetToCanvas(sample) {
  const spec = sample.renderSpec;
  const W = 560;
  const H = spec.collageBorder ? 660 : 560;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  // Background gradient
  const grad = ctx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0, spec.bgTop);
  grad.addColorStop(1, spec.bgBottom);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  // Background bokeh circles or shelter tile texture
  if (spec.cageBars) {
    ctx.strokeStyle = "rgba(18, 22, 27, 0.55)";
    ctx.lineWidth = 5;
    for (let x = 28; x < W; x += 52) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
      ctx.stroke();
    }
    ctx.strokeStyle = "rgba(220, 230, 240, 0.14)";
    ctx.lineWidth = 2;
    for (let y = 40; y < H; y += 68) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }
  } else {
    for (let i = 0; i < 12; i++) {
      ctx.fillStyle = "rgba(255, 250, 240, 0.10)";
      ctx.beginPath();
      ctx.arc(((i * 97) % W), ((i * 73) % H), 26 + (i % 4) * 18, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  ctx.save();
  if (spec.blurPx > 0) {
    ctx.filter = `blur(${spec.blurPx}px)`;
  }

  const cx = W / 2;
  const cy = H * 0.52;
  const [cMain, cLight, cDark] = spec.coat;

  // Shoulders / body
  ctx.fillStyle = cMain;
  ctx.beginPath();
  ctx.ellipse(cx, cy + 148, 138, 112, 0, 0, Math.PI * 2);
  ctx.fill();

  // Chest patch
  ctx.fillStyle = cLight;
  ctx.beginPath();
  ctx.ellipse(cx, cy + 142, 62, 74, 0, 0, Math.PI * 2);
  ctx.fill();

  // Ears
  ctx.fillStyle = cDark;
  if (spec.species === "cat") {
    // Pointed cat ears
    for (const s of [-1, 1]) {
      ctx.beginPath();
      ctx.moveTo(cx + s * 96, cy - 68);
      ctx.lineTo(cx + s * 112, cy - 178);
      ctx.lineTo(cx + s * 22, cy - 110);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = "#e8a598";
      ctx.beginPath();
      ctx.moveTo(cx + s * 86, cy - 78);
      ctx.lineTo(cx + s * 98, cy - 150);
      ctx.lineTo(cx + s * 38, cy - 104);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = cDark;
    }
  } else {
    // Expressive folded dog ears
    for (const s of [-1, 1]) {
      ctx.save();
      ctx.translate(cx + s * 102, cy - 76);
      ctx.rotate(s * 0.34);
      ctx.beginPath();
      ctx.ellipse(0, 42, 42, 82, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }
  }

  // Head
  ctx.fillStyle = cMain;
  ctx.beginPath();
  ctx.ellipse(cx, cy - 16, 122, 114, 0, 0, Math.PI * 2);
  ctx.fill();

  // Forehead fur texture strokes (realistic high-frequency Laplacian detail!)
  ctx.strokeStyle = cLight;
  ctx.lineWidth = 2.4;
  for (let i = -9; i <= 9; i++) {
    ctx.beginPath();
    ctx.moveTo(cx + i * 9, cy - 104 + Math.abs(i) * 2.5);
    ctx.lineTo(cx + i * 10.5, cy - 78 + Math.abs(i) * 2.8);
    ctx.stroke();
  }

  // Muzzle
  ctx.fillStyle = cLight;
  ctx.beginPath();
  ctx.ellipse(cx, cy + 28, 58, 44, 0, 0, Math.PI * 2);
  ctx.fill();

  // Expressive eyes + bright specular catchlights
  for (const s of [-1, 1]) {
    const ex = cx + s * 46;
    const ey = cy - 28;
    ctx.fillStyle = "#181412";
    ctx.beginPath();
    ctx.arc(ex, ey, 18, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = spec.species === "cat" ? "#6d9c6b" : "#6b4423";
    ctx.beginPath();
    ctx.arc(ex, ey, 14, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#111010";
    ctx.beginPath();
    ctx.arc(ex, ey, 9, 0, Math.PI * 2);
    ctx.fill();
    // Catchlight
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(ex - 5, ey - 5, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(ex + 4, ey + 5, 2.2, 0, Math.PI * 2);
    ctx.fill();
  }

  // Nose & gentle smile
  ctx.fillStyle = spec.species === "cat" ? "#c97474" : "#221b18";
  ctx.beginPath();
  ctx.ellipse(cx, cy + 16, 17, 12, 0, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = "#2b211c";
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.arc(cx - 14, cy + 32, 14, 0.15 * Math.PI, 0.88 * Math.PI);
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx + 14, cy + 32, 14, 0.12 * Math.PI, 0.85 * Math.PI);
  ctx.stroke();

  // Whiskers for cat or collar tag for dog
  if (spec.species === "cat") {
    ctx.strokeStyle = "rgba(255,255,255,0.75)";
    ctx.lineWidth = 2;
    for (const s of [-1, 1]) {
      for (const dy of [-8, 2, 12]) {
        ctx.beginPath();
        ctx.moveTo(cx + s * 44, cy + 22 + dy);
        ctx.lineTo(cx + s * 118, cy + 16 + dy * 1.4);
        ctx.stroke();
      }
    }
  } else {
    ctx.strokeStyle = "#c95b3c";
    ctx.lineWidth = 14;
    ctx.beginPath();
    ctx.arc(cx, cy + 72, 74, 0.22 * Math.PI, 0.78 * Math.PI);
    ctx.stroke();
    ctx.fillStyle = "#f2c94c";
    ctx.beginPath();
    ctx.arc(cx, cy + 148, 13, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // Foreground cage bars (occlusion)
  if (spec.cageBars) {
    ctx.fillStyle = "rgba(15, 20, 25, 0.42)";
    for (let x = 78; x < W; x += 126) {
      ctx.fillRect(x, 0, 10, H);
    }
  }

  // Exposure & temperature shift
  const imgData = ctx.getImageData(0, 0, W, H);
  const d = imgData.data;
  for (let i = 0; i < d.length; i += 4) {
    d[i] = Math.max(0, Math.min(255, Math.round(d[i] * spec.exposure + spec.warmTint)));
    d[i + 1] = Math.max(0, Math.min(255, Math.round(d[i + 1] * spec.exposure)));
    d[i + 2] = Math.max(0, Math.min(255, Math.round(d[i + 2] * spec.exposure - spec.warmTint)));
  }
  ctx.putImageData(imgData, 0, 0);

  // Collage border & info text strip if specified
  if (spec.collageBorder) {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, W, 38);
    ctx.fillRect(0, H - 52, W, 52);
    ctx.fillRect(0, 0, 24, H);
    ctx.fillRect(W - 24, 0, 24, H);
    ctx.fillRect(W / 2 - 4, 0, 8, H);
    ctx.fillStyle = "#1e293b";
    ctx.font = "700 20px system-ui, sans-serif";
    ctx.fillText("SCREENSHOT COLLAGE • ADOPT NOW", 92, H - 18);
  }

  return canvas;
}
