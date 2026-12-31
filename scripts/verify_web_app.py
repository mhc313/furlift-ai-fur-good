"""Playwright end-to-end browser verification & Kaggle Media Gallery screenshot capture for FurLift Studio."""

from __future__ import annotations

import functools
import http.server
import socketserver
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = REPO_ROOT / "web"
SHOT_DIR = REPO_ROOT / "docs" / "screenshots"


def start_static_server(directory: Path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))

    class QuietServer(socketserver.TCPServer):
        allow_reuse_address = True

    httpd = QuietServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def main() -> None:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    httpd, port = start_static_server(WEB_DIR)
    url = f"http://127.0.0.1:{port}/index.html"
    console_errors = []
    page_errors = []

    try:
        with sync_playwright() as p:
            browser = None
            for ch in ("msedge", "chrome", None):
                try:
                    browser = p.chromium.launch(headless=True, channel=ch) if ch else p.chromium.launch(headless=True)
                    break
                except Exception:
                    continue
            if browser is None:
                raise RuntimeError("No Chromium/Edge/Chrome browser available for Playwright.")
            page = browser.new_page(viewport={"width": 1440, "height": 960}, device_scale_factor=1.5)
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(url, wait_until="networkidle")
            page.wait_for_function("() => document.getElementById('kpi-paw-orig').textContent !== '--'")

            # Tab 1: Verify Pawpularity scoring, enhancement, and RM 9 unlock
            orig_score = float(page.locator("#kpi-paw-orig").inner_text())
            enh_score = float(page.locator("#kpi-paw-enh").inner_text())
            assert 1.0 <= orig_score <= 100.0 and 1.0 <= enh_score <= 100.0, (orig_score, enh_score)

            page.click("#btn-unlock-pawcard")
            receipt_text = page.locator("#pawcard-receipt").inner_text()
            assert "RM 9.00" in receipt_text and "85%" in receipt_text
            page.evaluate("window.scrollTo(0, 0)")
            page.screenshot(path=str(SHOT_DIR / "01_pawcard_photo_coach.png"), full_page=True)

            # Tab 2: Verify Shelter Triage & Counterfactual Listing Uplift + Vet Micro-Sponsorship
            page.click('[data-tab="tab-triage"]')
            before_risk = float(page.locator("#kpi-long-risk").inner_text().replace("%", ""))
            page.locator('[data-apply-cf="photo_upgrade"]').click()
            after_risk = float(page.locator("#kpi-long-risk").inner_text().replace("%", ""))
            assert after_risk < before_risk, f"Expected real photo_upgrade risk drop, got {before_risk} -> {after_risk}"
            page.locator('[data-apply-cf="vaccinate"]').click()
            assert "SANDBOX DUITNOW" in page.locator("#sponsorship-receipt").inner_text()
            page.evaluate("window.scrollTo(0, 0)")
            page.screenshot(path=str(SHOT_DIR / "02_shelter_triage_sponsorship.png"), full_page=True)

            # Tab 3: Verify Community Pledge dHash duplicate quarantine + Rapid Click-Bot block
            page.click('[data-tab="tab-guard"]')
            page.click("#btn-live-pledge")
            first_verdict = page.locator("#guard-verdict-box").inner_text()
            assert "VERIFIED" in first_verdict, first_verdict

            # Submit same photo again -> must trigger dHash duplicate quarantine!
            page.click("#btn-live-pledge")
            dup_verdict = page.locator("#guard-verdict-box").inner_text()
            assert "QUARANTINED" in dup_verdict, dup_verdict

            # Test Headless Rapid Click-Bot preset
            page.locator('[data-attack="rapid_click_bot"]').click()
            bot_verdict = page.locator("#guard-verdict-box").inner_text()
            assert "QUARANTINED" in bot_verdict, bot_verdict
            page.evaluate("window.scrollTo(0, 0)")
            page.screenshot(path=str(SHOT_DIR / "03_anti_abuse_guard_lab.png"), full_page=True)

            # Tab 4: Verify Benchmarks & Zero-Cost Unit Economics
            page.click('[data-tab="tab-benchmarks"]')
            assert "$0.00" in page.locator("#econ-kpis").inner_text()
            assert "lgbm_platt_calibrated" in page.locator("#tbl-m1-baselines").inner_text()
            page.evaluate("window.scrollTo(0, 0)")
            page.screenshot(path=str(SHOT_DIR / "04_benchmarks_unit_economics.png"), full_page=True)

            browser.close()
    finally:
        httpd.shutdown()

    assert not console_errors, f"Console errors: {console_errors}"
    assert not page_errors, f"Page errors: {page_errors}"
    print(f"Playwright verification PASSED! Orig Pawpularity={orig_score}, Enhanced={enh_score}, Triage Risk {before_risk}% -> {after_risk}%, 4 screenshots saved to {SHOT_DIR}")


if __name__ == "__main__":
    main()
