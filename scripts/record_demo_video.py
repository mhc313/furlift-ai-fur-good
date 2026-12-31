"""Generates a crisp, narrated ~2:30 YouTube-ready 1280x720 H.264 MP4 walkthrough demo of FurLift Studio
plus a complete turnkey Kaggle submission kit (cover image, 4 screenshots, validation dashboard,
ready-to-paste Writeup, and YouTube upload copy).

Captures live interactive Playwright Edge frames synchronized to Windows SAPI English TTS narration
and encodes via bundled imageio-ffmpeg (zero Playwright ffmpeg dependency, razor-sharp UI text).
"""

from __future__ import annotations

import functools
import http.server
import json
import socketserver
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import List, Tuple

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
SUB_DIR = REPO_ROOT.parent / "furlift-ai-fur-good-submission"

SCENES: List[Tuple[str, str, str]] = [
    (
        "01_intro",
        "1 / 6 • Zero-Cost Client-Side AI Architecture ($0.00 / 1,000 MAU)",
        "Malaysian animal shelters face a costly long-stay trap: 28 percent of PetFinder dot my pets stay unadopted past 100 days, costing up to 430 Ringgit per month, while rescues cannot afford GPU servers or LLM APIs. FurLift Studio solves both by compiling three LightGBM models trained on official PetFinder data into a 116-kilobyte JSON bundle running 100 percent locally in the browser at zero dollars per thousand active users.",
    ),
    (
        "02_pawcard",
        "2 / 6 • PawCard Pro & Real-Time Browser Pixel-CV Photo Coach (RM 9)",
        "First, PawCard Pro turns everyday pet parents into recurring donors. Dropping any fresh photo computes 14 deterministic pixel-CV features and a 64-bit perceptual dHash on HTML5 Canvas in under 30 milliseconds, with exact LightGBM tree-path explanations and one-click local enhancement. Unlocking HD PawCard Pro for 9 Ringgit—about two US dollars—removes the watermark, exports a 12-month vaccine calendar, and transparently routes 85 percent directly to the shelter.",
    ),
    (
        "03_triage",
        "3 / 6 • Confounding-Aware Shelter Triage & Micro-Sponsorship (14,993 Real Profiles)",
        "Second, Shelter Triage uses our 5-fold Rescuer-ID grouped LightGBM model trained on all 14,993 official PetFinder listings, reaching 0.732 ROC-AUC and 0.005 calibration error. Upgrading Kopi's portraits immediately drops predicted long-stay risk from 60.4 percent to 53.1 percent. Critically, our notebook caught selection bias in historical sterilization data, so FurLift routes veterinary micro-sponsorships like Kopi's 45-Ringgit vaccine via calibrated urgency rather than naive causal claims.",
    ),
    (
        "04_guard",
        "4 / 6 • Community Meal Pool & Perceptual dHash Anti-Bot Guard",
        "Third, brand-funded meal campaigns collapse if click-farms drain the pool. Submitting a fresh photo unlocks a 1-Ringgit sponsor meal. Re-submitting the same photo is instantly quarantined by 64-bit perceptual dHash with zero Hamming distance, and rapid click-bots are blocked at 99.9 percent recall with a 1 percent false-positive cap that protects genuine shelter volunteers.",
    ),
    (
        "05_econ",
        "5 / 6 • Official PetFinder Benchmarks & $0.00 / 1,000 MAU Unit Economics",
        "In the Benchmarks tab, judges can inspect every official 5-fold validation table across all 14,993 adoption profiles and 9,912 Pawpularity photos, plus test scale interactively. Even at 10,000 monthly active users, hosting and ML inference remain zero dollars on static pages while raising over 17,000 Ringgit directly for Malaysian shelters.",
    ),
    (
        "06_outro",
        "6 / 6 • Reproducible Public Kaggle Notebook & MIT Open Source",
        "Everything is fully reproducible in our public Kaggle Notebook, verified to under 1e-5 parity between Python and JavaScript, zero live scraping, and released under the MIT license for PetFinder dot my and rescuers everywhere.",
    ),
]


def start_server(directory: Path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))

    class QuietServer(socketserver.TCPServer):
        allow_reuse_address = True

    httpd = QuietServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def synth_wav_windows(text: str, out_wav: Path, rate: int = 1) -> float:
    safe_text = text.replace("'", "''")
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.SelectVoice('Microsoft Zira Desktop'); "
        f"$s.Rate = {rate}; "
        f"$s.SetOutputToWaveFile('{str(out_wav)}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose();"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    with wave.open(str(out_wav), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def make_fresh_test_pet_png(path: Path) -> None:
    im = Image.new("RGB", (512, 512), (225, 212, 194))
    dr = ImageDraw.Draw(im)
    for y in range(512):
        shade = int(218 - y * 0.08)
        dr.line([(0, y), (512, y)], fill=(shade + 12, shade, max(0, shade - 18)))
    dr.ellipse((120, 260, 392, 500), fill=(208, 152, 86))
    dr.ellipse((136, 108, 376, 336), fill=(216, 162, 92))
    dr.ellipse((104, 130, 178, 286), fill=(150, 96, 44))
    dr.ellipse((334, 130, 408, 286), fill=(150, 96, 44))
    dr.ellipse((196, 218, 316, 306), fill=(244, 214, 164))
    for ex in (212, 300):
        dr.ellipse((ex - 16, 186, ex + 16, 218), fill=(32, 24, 20))
        dr.ellipse((ex - 9, 191, ex - 2, 198), fill=(255, 255, 255))
    dr.ellipse((238, 232, 274, 256), fill=(36, 28, 24))
    dr.arc((226, 250, 258, 278), 15, 165, fill=(45, 32, 24), width=4)
    dr.arc((254, 250, 286, 278), 15, 165, fill=(45, 32, 24), width=4)
    im.save(path, "PNG")


def create_cover_image(out_path: Path) -> None:
    W, H = 1600, 900
    bg = Image.new("RGB", (W, H), (250, 246, 240))
    dr = ImageDraw.Draw(bg)
    dr.rectangle((0, 0, W, 18), fill=(201, 91, 60))
    dr.rectangle((0, H - 14, W, H), fill=(31, 106, 98))

    try:
        f_title = ImageFont.truetype("C:/Windows/Fonts/georgiab.ttf", 56)
        f_sub = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 25)
        f_kpi = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 32)
        f_lbl = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 19)
    except Exception:
        f_title = f_sub = f_kpi = f_lbl = ImageFont.load_default()

    dr.text((64, 46), "FurLift Studio — PetFinder.my AI Fur Good", fill=(30, 41, 59), font=f_title)
    dr.text(
        (64, 118),
        "Zero-Cost Client-Side LightGBM + HTML5 Canvas CV Fundraising & Anti-Bot Platform",
        fill=(82, 96, 113),
        font=f_sub,
    )

    kpis = [
        ("$0.00 / 1k MAU", "Hosting & ML Inference", (31, 106, 98)),
        ("116.3 KB Bundle", "3 Official LightGBM Models", (201, 91, 60)),
        ("0.7324 AUC / 0.005 ECE", "14,993 Real PetFinder Rows", (30, 41, 59)),
        ("99.9% Fraud Recall", "64-bit dHash @ <=1% FPR", (31, 106, 98)),
    ]
    for i, (val, lbl, col) in enumerate(kpis):
        x0 = 64 + i * 376
        dr.rounded_rectangle((x0, 174, x0 + 356, 272), radius=14, fill=(255, 255, 255), outline=(230, 218, 203), width=2)
        dr.text((x0 + 20, 190), val, fill=col, font=f_kpi)
        dr.text((x0 + 20, 236), lbl, fill=(82, 96, 113), font=f_lbl)

    dash_path = REPO_ROOT / "docs" / "validation_charts" / "furlift_validation_dashboard.png"
    if dash_path.exists():
        dash = Image.open(dash_path).convert("RGB")
        dash.thumbnail((840, 560))
        bg.paste(dash, (64, 302))

    shot1_path = REPO_ROOT / "docs" / "screenshots" / "01_pawcard_photo_coach.png"
    if shot1_path.exists():
        s1 = Image.open(shot1_path).convert("RGB")
        s1 = s1.crop((0, 0, s1.width, min(s1.height, int(s1.width * 0.85))))
        s1.thumbnail((600, 560))
        bg.paste(s1, (936, 302))

    bg.save(out_path, optimize=True)


def set_caption(page, text: str) -> None:
    page.evaluate(
        """(txt) => {
          let bar = document.getElementById('furlift-demo-caption');
          if (!bar) {
            bar = document.createElement('div');
            bar.id = 'furlift-demo-caption';
            Object.assign(bar.style, {
              position: 'fixed', left: '24px', right: '24px', bottom: '16px', zIndex: '99999',
              background: 'rgba(15, 23, 42, 0.90)', color: '#fff', padding: '12px 20px',
              borderRadius: '12px', fontFamily: 'system-ui, sans-serif', fontSize: '18px',
              fontWeight: '700', letterSpacing: '0.01em', boxShadow: '0 8px 24px rgba(0,0,0,0.28)',
              borderLeft: '6px solid #c95b3c'
            });
            document.body.appendChild(bar);
          }
          bar.textContent = txt;
        }""",
        text,
    )


def main() -> None:
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        wav_paths: List[Path] = []
        durations: List[float] = []
        for sid, _cap, narration in SCENES:
            wp = td_path / f"{sid}.wav"
            dur = synth_wav_windows(narration, wp, rate=1)
            wav_paths.append(wp)
            durations.append(dur)

        total_audio_sec = sum(durations)
        print(f"Synthesized {len(SCENES)} narration clips, total narration duration = {total_audio_sec:.1f}s")
        assert total_audio_sec < 175.0, f"Narration too long: {total_audio_sec:.1f}s (limit 180s)"

        wav_concat = td_path / "wav_list.txt"
        wav_concat.write_text(
            "\n".join(f"file '{str(wp).replace(chr(92), '/')}'" for wp in wav_paths),
            encoding="utf-8",
        )
        full_wav = td_path / "narration_full.wav"
        subprocess.run(
            [ffmpeg_exe, "-y", "-f", "concat", "-safe", "0", "-i", str(wav_concat), "-c", "copy", str(full_wav)],
            check=True,
            capture_output=True,
        )

        fresh_pet_png = td_path / "fresh_rescue_pup.png"
        make_fresh_test_pet_png(fresh_pet_png)

        httpd, port = start_server(REPO_ROOT)
        app_url = f"http://127.0.0.1:{port}/web/index.html"
        dash_url = f"http://127.0.0.1:{port}/docs/validation_charts/furlift_validation_dashboard.png"
        slides: List[Tuple[Path, float]] = []

        def snap(page, name: str, dur: float) -> None:
            out = td_path / f"{name}.png"
            page.screenshot(path=str(out), full_page=False)
            slides.append((out, dur))

        try:
            with sync_playwright() as p:
                browser = None
                for ch in ("msedge", "chrome", None):
                    try:
                        browser = p.chromium.launch(headless=True, channel=ch) if ch else p.chromium.launch(headless=True)
                        break
                    except Exception:
                        continue
                page = browser.new_page(viewport={"width": 1280, "height": 720})
                page.goto(app_url, wait_until="networkidle")
                page.wait_for_function("() => document.getElementById('kpi-paw-orig').textContent !== '--'")

                # Scene 1: Intro + Green Official Data Provenance Pill (2 beats)
                set_caption(page, SCENES[0][1])
                snap(page, "s01_a", durations[0] * 0.55)
                page.evaluate("window.scrollTo(0, 175)")
                snap(page, "s01_b", durations[0] * 0.45)

                # Scene 2: Studio 1 — Fresh photo upload, Enhance & Attribution, RM 9 PawCard Unlock (3 beats)
                set_caption(page, SCENES[1][1])
                page.evaluate("window.scrollTo(0, 260)")
                page.set_input_files("#photo-upload", str(fresh_pet_png))
                page.wait_for_timeout(400)
                snap(page, "s02_a", durations[1] * 0.34)
                page.evaluate("window.scrollTo(0, 620)")
                snap(page, "s02_b", durations[1] * 0.30)
                page.click("#btn-unlock-pawcard")
                page.wait_for_timeout(200)
                page.evaluate("window.scrollTo(0, 560)")
                snap(page, "s02_c", durations[1] * 0.36)

                # Scene 3: Studio 2 — Shelter Triage, Photo Upgrade live drop, Confounding Guardrail, RM 45 Vaccine (3 beats)
                set_caption(page, SCENES[2][1])
                page.evaluate("window.scrollTo(0, 0)")
                page.click('[data-tab="tab-triage"]')
                page.wait_for_timeout(200)
                page.evaluate("window.scrollTo(0, 170)")
                snap(page, "s03_a", durations[2] * 0.32)
                page.locator('[data-apply-cf="photo_upgrade"]').click()
                page.wait_for_timeout(200)
                page.evaluate("window.scrollTo(0, 240)")
                snap(page, "s03_b", durations[2] * 0.34)
                page.locator('[data-apply-cf="vaccinate"]').click()
                page.wait_for_timeout(200)
                page.evaluate("window.scrollTo(0, 560)")
                snap(page, "s03_c", durations[2] * 0.34)

                # Scene 4: Studio 3 — Live Photo Pledge, dHash Duplicate Quarantine, Rapid Click-Bot Block (3 beats)
                set_caption(page, SCENES[3][1])
                page.evaluate("window.scrollTo(0, 0)")
                page.click('[data-tab="tab-guard"]')
                page.wait_for_timeout(200)
                page.click("#btn-live-pledge")
                page.evaluate("window.scrollTo(0, 180)")
                snap(page, "s04_a", durations[3] * 0.32)
                page.click("#btn-live-pledge")  # Duplicate dHash triggers instant quarantine!
                page.evaluate("window.scrollTo(0, 220)")
                snap(page, "s04_b", durations[3] * 0.34)
                page.locator('[data-attack="rapid_click_bot"]').click()
                page.evaluate("window.scrollTo(0, 260)")
                snap(page, "s04_c", durations[3] * 0.34)

                # Scene 5: Studio 4 — Benchmarks & $0.00 / 1,000 MAU Economics (scale to 10,000 MAU) (2 beats)
                set_caption(page, SCENES[4][1])
                page.evaluate("window.scrollTo(0, 0)")
                page.click('[data-tab="tab-benchmarks"]')
                page.fill("#ec-mau", "10000")
                page.dispatch_event("#ec-mau", "input")
                page.wait_for_timeout(200)
                page.evaluate("window.scrollTo(0, 150)")
                snap(page, "s05_a", durations[4] * 0.50)
                page.evaluate("window.scrollTo(0, 620)")
                snap(page, "s05_b", durations[4] * 0.50)

                # Scene 6: Official 4-Panel Validation Dashboard + Closing Links Overlay (1 beat)
                set_caption(page, SCENES[5][1])
                page.evaluate(
                    """(imgUrl) => {
                      const ov = document.createElement('div');
                      Object.assign(ov.style, {
                        position: 'fixed', inset: '0', zIndex: '99990', background: '#faf6f0',
                        display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                        padding: '18px 28px 74px', fontFamily: 'system-ui, sans-serif'
                      });
                      ov.innerHTML = `
                        <img src="${imgUrl}" style="max-height:550px; max-width:1180px; border-radius:14px; box-shadow:0 12px 30px rgba(0,0,0,0.12); border:1px solid #e6dacb;" />
                        <div style="margin-top:12px; font-size:17px; font-weight:700; color:#1e293b;">
                          Live Demo: mhc313.github.io/furlift-ai-fur-good &nbsp;•&nbsp; MIT Repo: github.com/mhc313/furlift-ai-fur-good &nbsp;•&nbsp; Kaggle Public Notebook Verified
                        </div>
                      `;
                      document.body.appendChild(ov);
                    }""",
                    dash_url,
                )
                page.wait_for_timeout(400)
                snap(page, "s06_outro", durations[5] + 1.0)

                browser.close()
        finally:
            httpd.shutdown()

        # Build ffmpeg concat file for exact frame durations
        img_concat = td_path / "slides.txt"
        lines: List[str] = []
        for path_i, dur_i in slides:
            posix = str(path_i).replace("\\", "/")
            lines.append(f"file '{posix}'")
            lines.append(f"duration {dur_i:.3f}")
        # Repeat last frame per ffmpeg concat spec
        lines.append(f"file '{str(slides[-1][0]).replace(chr(92), '/')}'")
        img_concat.write_text("\n".join(lines), encoding="utf-8")

        out_mp4 = SUB_DIR / "FurLift-PetFinder-AI-Fur-Good-Demo.mp4"
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(img_concat),
                "-i", str(full_wav),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-r", "30",
                "-crf", "20",
                "-preset", "medium",
                "-c:a", "aac",
                "-b:a", "128k",
                "-movflags", "+faststart",
                "-shortest",
                str(out_mp4),
            ],
            check=True,
            capture_output=True,
        )

    # Save turnkey Kaggle Media Gallery & YouTube upload pack
    create_cover_image(SUB_DIR / "00_cover_16x9.png")
    for p in (REPO_ROOT / "docs" / "screenshots").glob("*.png"):
        (SUB_DIR / p.name).write_bytes(p.read_bytes())
    (SUB_DIR / "05_validation_dashboard.png").write_bytes(
        (REPO_ROOT / "docs" / "validation_charts" / "furlift_validation_dashboard.png").read_bytes()
    )
    (SUB_DIR / "KAGGLE_WRITEUP_READY.md").write_text(
        (REPO_ROOT / "docs" / "KAGGLE_WRITEUP.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (SUB_DIR / "YOUTUBE_UPLOAD_COPY.txt").write_text(
        """Title:
FurLift Studio — Zero-Cost Client-Side AI Fundraising Engine for PetFinder.my (AI Fur Good)

Description:
FurLift Studio is a 100% client-side, zero-server machine learning fundraising platform built for the Kaggle PetFinder.my - AI Fur Good research hackathon.

• Live Zero-Cost Web App: https://mhc313.github.io/furlift-ai-fur-good/
• Public Kaggle Notebook (Official 14,993 + 9,912 Data Run): https://www.kaggle.com/code/mhc123123/furlift-studio-zero-cost-ml-fundraising-pipeline
• Open-Source GitHub Repo (MIT License): https://github.com/mhc313/furlift-ai-fur-good

Highlights:
- US$0.00 hosting & US$0.00 ML inference per 1,000 MAU (116.3 KB 3-model LightGBM JSON bundle + HTML5 Canvas CV)
- Model 1: 5-Fold GroupKFold(RescuerID) Long-Stay Risk on 14,993 official PetFinder.my profiles (0.7324 ROC-AUC, 0.5028 PR-AUC, 0.00515 Platt ECE) with explicit selection-bias confounding guardrail
- Model 2: Zero-GPU 14-feature Pixel-CV Pawpularity Photo Coach & RM 9 PawCard Pro Studio (9,912 official photos)
- Model 3: 64-bit Perceptual dHash + LightGBM Anti-Bot Guard (99.9% fraud recall @ 1.02% FPR) protecting RM 5,000 brand-matched shelter meal pools

Tags:
PetFinder, Kaggle, AI Fur Good, Machine Learning, LightGBM, Client-Side AI, Nonprofit Fundraising, Computer Vision, Open Source
""",
        encoding="utf-8",
    )

    probe = subprocess.run([ffmpeg_exe, "-i", str(out_mp4)], capture_output=True, text=True)
    dur_line = next((ln.strip() for ln in probe.stderr.splitlines() if "Duration:" in ln), "unknown")
    vid_line = next((ln.strip() for ln in probe.stderr.splitlines() if "Video:" in ln), "unknown")
    aud_line = next((ln.strip() for ln in probe.stderr.splitlines() if "Audio:" in ln), "unknown")
    print(json.dumps({
        "mp4_path": str(out_mp4),
        "mp4_size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
        "slides_captured": len(slides),
        "duration": dur_line,
        "video": vid_line,
        "audio": aud_line,
        "kit_files": sorted(f.name for f in SUB_DIR.iterdir()),
    }, indent=2))


if __name__ == "__main__":
    main()
