"""Verify the synchronized player with Playwright and its Chromium browser.

Run tests/browser_playback_app.py through Streamlit for --fixture-url.
Use --app-url with one or more --upload paths to also exercise the production app.
Playwright is a test-only dependency.
"""

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def player(page):
    frame = page.frame_locator('iframe[title$=".synced_player"]')
    expect(frame.get_by_role("button", name="Play")).to_be_enabled(timeout=120_000)
    return frame


def seek(frame, position):
    control = frame.get_by_role("slider", name="Seek audio")
    control.evaluate("""(control, position) => {
        control.value = String(position);
        control.dispatchEvent(new Event('input', {bubbles: true}));
        control.dispatchEvent(new Event('change', {bubbles: true}));
    }""", position)


def metric(page, label, value):
    row = page.get_by_test_id("stMetric").filter(has_text=label)
    expect(row.get_by_test_id("stMetricValue")).to_have_text(value)


def check_position(frame, expected):
    audio = frame.locator("audio")
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        position, seeking = audio.evaluate("(audio) => [audio.currentTime, audio.seeking]")
        if not seeking and math.isclose(position, expected, abs_tol=0.07):
            return
        time.sleep(0.05)
    raise AssertionError(f"Expected paused seek to {expected}; current time is {position}")


def click_plotly(locator):
    locator.evaluate("(el) => el.scrollIntoView({block: 'center'})")
    locator.click(force=True)


def verify_dock(page):
    main = page.get_by_test_id("stMain")
    dock = page.locator(".st-key-playback_dock")
    for fraction in (0, 0.5, 1, 0):
        main.evaluate("(main, f) => main.scrollTop = (main.scrollHeight - main.clientHeight) * f", fraction)
        box = dock.bounding_box()
        assert box is not None
        assert abs(box["y"] + box["height"] - page.viewport_size["height"]) <= 1
        assert box["x"] >= 0 and box["x"] + box["width"] <= page.viewport_size["width"]


def verify_fixture(page, url, continuous_s):
    page.goto(url)
    frame = player(page)
    audio = frame.locator("audio")
    verify_dock(page)
    expect(frame.locator("#total-time")).to_have_text("4:05")
    assert page.get_by_role("slider", name="Timestamp in seconds").count() == 0
    metric(page, "Tempo · BPM", "122.0")
    metric(page, "Relative energy", "0.20")
    metric(page, "Danceability score", "0.40")
    expect(page.get_by_text("Current key · 8B · C major")).to_be_visible()
    expect(page.locator(".js-plotly-plot").last.locator(".annotation-text")).to_have_text("8B")
    frame.get_by_role("button", name="Play").click()
    verify_dock(page)
    expect(page.locator(".js-plotly-plot").last.locator(".annotation-text")).to_have_text("9B", timeout=20_000)
    metric(page, "Tempo · BPM", "132.0")
    metric(page, "Relative energy", "0.70")
    metric(page, "Danceability score", "0.81")
    expect(page.get_by_text("Current key · 9B · G major")).to_be_visible()
    frame.get_by_role("button", name="Pause").click()
    paused_at = audio.evaluate("(audio) => audio.currentTime")
    frozen_time = frame.locator("#current-time").inner_text()
    page.wait_for_timeout(1200)
    assert audio.evaluate("(audio) => audio.currentTime") == paused_at
    expect(frame.locator("#current-time")).to_have_text(frozen_time)
    metric(page, "Tempo · BPM", "132.0")

    # Paused chart, track, key, and player seeks share one fractional timestamp.
    charts = page.get_by_test_id("stPlotlyChart")
    click_plotly(charts.nth(1).locator(".scatterlayer .point").first)
    check_position(frame, 2)
    page.get_by_role("button", name="0:12", exact=True).click()
    check_position(frame, 12.25)
    metric(page, "Danceability score", "Unknown")
    expect(page.get_by_text("Current key · Unknown or uncertain")).to_be_visible()
    expect(page.locator(".js-plotly-plot").last.locator(".annotation-text")).to_have_text("Unknown")
    page.get_by_test_id("stSelectbox").filter(has_text="Key segment").get_by_role("combobox").click()
    page.get_by_role("option", name=re.compile(r"0:04.*9B")).click()
    page.get_by_role("button", name="Seek to key segment").click()
    check_position(frame, 4)
    expect(audio).to_have_js_property("paused", True)

    # Drag the accessible range with real pointer events.
    slider = frame.get_by_role("slider", name="Seek audio")
    slider.evaluate("(element) => element.scrollIntoView({block: 'center'})")
    box = slider.bounding_box()
    page.mouse.move(box["x"] + 9, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] * 0.32, box["y"] + box["height"] / 2, steps=8)
    page.mouse.up()
    assert 60 < audio.evaluate("(audio) => audio.currentTime") < 100
    metric(page, "Tempo · BPM", "138.0")

    seek(frame, 7.2)
    check_position(frame, 7.2)
    frame.get_by_role("button", name="Play").click()
    page.get_by_text("· Drop · Evidence", exact=False).click()
    page.get_by_role("button", name="Seek to lead-in").click()
    expect(audio).to_have_js_property("paused", False)
    expect(frame.locator("#current-time")).to_have_text(re.compile(r"0:1[01]"), timeout=8000)
    assert 10.5 <= audio.evaluate("(audio) => audio.currentTime") < 13
    metric(page, "Tempo · BPM", "138.0")
    audio.evaluate("(el) => el.dataset.smokeStable = 'true'")
    page.get_by_text("Show raw BPM", exact=True).click()
    expect(audio).to_have_attribute("data-smoke-stable", "true")
    expect(audio).to_have_js_property("paused", False)
    # Keep the muted headless test's player in view for the clock measurement.
    frame.locator("#play-toggle").evaluate("(el) => el.scrollIntoView({block: 'center'})")
    expect(frame.locator("#current-time")).to_have_text(re.compile(r"0:1[3-9]"), timeout=20_000)
    audio.evaluate("""(el) => {
        el.dataset.waits = '0';
        el.addEventListener('waiting', () => el.dataset.waits = String(Number(el.dataset.waits) + 1));
    }""")

    full_runs = page.get_by_text(re.compile(r"Full fixture runs:"))
    expect(full_runs).to_have_text("Full fixture runs: 2")
    print("Chart, track, key, drag, and playing drop seeks passed. Checking continuous playback.", flush=True)
    started = time.monotonic()
    start_position = audio.evaluate("(el) => el.currentTime")
    previous_position = start_position
    next_progress = 30
    while time.monotonic() - started < continuous_s:
        page.wait_for_timeout(min(5000, max(10, (continuous_s - time.monotonic() + started) * 1000)))
        position = audio.evaluate("(el) => el.currentTime")
        assert position > previous_position, (previous_position, position)
        previous_position = position
        if time.monotonic() - started >= next_progress:
            print(f"Playback advanced {position - start_position:.1f}s after {next_progress}s", flush=True)
            next_progress += 30
    elapsed = time.monotonic() - started
    position = audio.evaluate("(el) => el.currentTime")
    assert abs(position - start_position - elapsed) <= 2.5, (position - start_position, elapsed)
    expect(full_runs).to_have_text("Full fixture runs: 2")
    expect(audio).to_have_attribute("data-waits", "0")
    expect(audio).to_have_attribute("data-smoke-stable", "true")
    cursor = page.locator(".js-plotly-plot").first.evaluate("(el) => el.layout.shapes.at(-1).x0")
    assert abs(cursor - position) < 2
    print(f"Fixture playback and synchronized features/cursors passed after {elapsed:.1f}s continuous", flush=True)

    seek(frame, 244.45)
    expect(frame.get_by_role("button", name="Play")).to_be_enabled(timeout=15_000)
    expect(audio).to_have_js_property("ended", True)
    expect(frame.locator("#current-time")).to_have_text("4:05")
    seek(frame, 0)
    check_position(frame, 0)
    expect(audio).to_have_js_property("paused", True)

    page.get_by_text("Use second recording", exact=True).click()
    frame = player(page)
    expect(frame.locator("#total-time")).to_have_text("0:24")
    check_position(frame, 0)
    expect(frame.locator("audio")).to_have_js_property("paused", True)
    print("End, restart-at-zero seek, and replacement reset passed", flush=True)


def verify_uploads(page, url, uploads, expect_ai):
    previous_path = None
    previous_hash = None
    for path in uploads:
        data_hash = hashlib.sha256(Path(path).read_bytes()).digest()
        if previous_path is None or data_hash == previous_hash:
            page.goto(url)
        page.locator('input[type="file"]').set_input_files(path)
        export = page.get_by_role("button", name="Download JSON", exact=True)
        if previous_path is not None:
            expect(export).to_have_count(0, timeout=30_000)
        page.get_by_role("button", name="Analyze Selected Segment").click()
        frame = player(page)
        expect(page.get_by_role("heading", name="Camelot wheel")).to_be_visible(timeout=120_000)
        expect(frame.locator("#current-time")).to_have_text("0:00")
        expect(frame.locator("audio")).to_have_js_property("paused", True)
        with page.expect_download() as download:
            export.click()
        result = json.loads(download.value.path().read_text())
        assert result["source_name"] == Path(path).name
        assert result["windows"] and result["key_segments"]
        with page.expect_download() as window_csv:
            page.get_by_role("button", name="Download CSV", exact=True).click()
        assert "start_s,end_s" in window_csv.value.path().read_text().splitlines()[0]
        rows = result["feature_windows"]["danceability"]
        if expect_ai is not None:
            assert any(row["ai_status"] == expect_ai for row in rows)
        frame.get_by_role("button", name="Play").click()
        expect(frame.locator("#current-time")).not_to_have_text("0:00", timeout=15_000)
        page.get_by_text("Show raw BPM", exact=True).click()
        expect(frame.get_by_role("button", name="Pause")).to_be_visible()
        assert not page.get_by_test_id("stException").count()
        print(f"{Path(path).name} upload, reset, exports, and widget rerender passed", flush=True)
        previous_path, previous_hash = path, data_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-url")
    parser.add_argument("--app-url")
    parser.add_argument("--upload", action="append", default=[])
    parser.add_argument("--continuous-seconds", type=int, default=180)
    parser.add_argument("--ai-status", choices=("ok", "unavailable"))
    args = parser.parse_args()
    if not (args.fixture_url or (args.app_url and args.upload)):
        parser.error("Supply --fixture-url or --app-url with --upload.")
    if not 1 <= args.continuous_seconds <= 200:
        parser.error("Continuous fixture playback must be 1–200 seconds.")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--no-sandbox", "--disable-audio-output"])
        page = browser.new_page()
        if args.fixture_url:
            verify_fixture(page, args.fixture_url, args.continuous_seconds)
        if args.app_url and args.upload:
            verify_uploads(page, args.app_url, args.upload, args.ai_status)
        browser.close()


if __name__ == "__main__":
    main()
