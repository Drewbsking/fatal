"""Check phone/tablet layouts and touch controls in Chromium and WebKit.

Requires Playwright and its browsers: python -m playwright install chromium webkit
Use --screenshots DIR to save scorecards and the complete rendered chart canvases.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import expect, sync_playwright


@contextmanager
def dashboard_server():
    root = Path(__file__).resolve().parents[1]
    with socket.socket() as connection:
        connection.bind(("127.0.0.1", 0))
        port = connection.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(root / "Year-to-DateFatals.py"),
         "--server.headless=true", "--server.address=127.0.0.1", f"--server.port={port}",
         "--browser.gatherUsageStats=false"],
        cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        for attempt in range(100):
            try:
                with urllib.request.urlopen(url + "/_stcore/health", timeout=1):
                    break
            except OSError:
                if server.poll() is not None:
                    raise RuntimeError("The test Streamlit server did not start.")
                time.sleep(0.1)
        else:
            raise TimeoutError("The test Streamlit server did not become ready.")
        yield url
    finally:
        server.terminate()
        server.wait(timeout=10)


def sidebar(page, expanded):
    panel = page.get_by_test_id("stSidebar")
    if (panel.get_attribute("aria-expanded") == "true") != expanded:
        control = "stSidebarCollapsedControl" if expanded else "stSidebarCollapseButton"
        page.get_by_test_id(control).get_by_role("button").tap()
    expect(panel).to_have_attribute("aria-expanded", str(expanded).lower())
    # Streamlit animates both the panel and the main content width.
    page.wait_for_timeout(400)


def check_layout(page, expected_charts):
    charts = page.get_by_test_id("stVegaLiteChart").locator("canvas")
    expect(charts).to_have_count(expected_charts)
    expect(page.get_by_test_id("stException")).to_have_count(0)
    page.wait_for_timeout(300)
    result = page.evaluate("""() => {
        const main = document.querySelector('[data-testid="stMain"]');
        const bounds = main.getBoundingClientRect();
        const charts = [...main.querySelectorAll('[data-testid="stVegaLiteChart"] canvas')].map(c => {
            const r = c.getBoundingClientRect();
            const pixels = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
            let ink = 0;
            for (let i = 0; i < pixels.length; i += 4) {
                if (pixels[i+3] && Math.min(pixels[i], pixels[i+1], pixels[i+2]) < 180) ink++;
            }
            return {width:r.width, fits:r.left >= bounds.left && r.right <= bounds.right + 1, ink};
        });
        const clipped = [...main.querySelectorAll(
            '[data-testid="stMetricLabel"] p, [data-testid="stMetricDelta"] > div, '
            + '[data-testid="stMetricValue"] > div')]
            .filter(e => e.scrollWidth > e.clientWidth + 1 || e.scrollHeight > e.clientHeight + 1)
            .map(e => e.innerText);
        return {width:main.clientWidth, scrollWidth:main.scrollWidth, charts, clipped};
    }""")
    assert result['scrollWidth'] <= result['width'] + 1, result
    assert all(c['fits'] and c['width'] > 200 and c['ink'] > 100 for c in result['charts']), result
    assert not result['clipped'], result
    return result


def select_option(page, label, option):
    page.get_by_test_id("stSelectbox").filter(has=page.get_by_text(label, exact=True)).get_by_role("combobox").tap()
    page.get_by_role("option", name=option, exact=True).tap()


def exercise_view(page, annual):
    sidebar(page, True)
    if annual:
        page.get_by_text("Year Over Year", exact=True).tap()
        page.get_by_text("Focus year (highlighted)", exact=True).wait_for()
    slider = page.get_by_role("slider").first
    slider.scroll_into_view_if_needed()
    old_year = int(slider.get_attribute("aria-valuenow"))
    box = slider.bounding_box()
    # Tap the track beside the first thumb, as a phone user would.
    page.touchscreen.tap(box['x'] - 20, box['y'] + box['height'] / 2)
    expect(slider).not_to_have_attribute("aria-valuenow", str(old_year))
    new_year = slider.get_attribute("aria-valuenow")
    prefix = "Showing complete years " if annual else "slider "
    page.wait_for_function("s => document.body.innerText.includes(s)", arg=prefix + new_year)
    select_option(page, "Value label mode", "All")
    if annual:
        select_option(page, "Focus year (highlighted)", str(int(page.get_by_role("slider").last.get_attribute("aria-valuenow")) - 1))
    else:
        report = page.get_by_test_id("stSelectbox").filter(has=page.get_by_text("Report through", exact=True))
        report.get_by_role("combobox").tap()
        page.get_by_role("option").nth(1).tap()
    sidebar(page, False)
    expected_charts = 5 if annual else 3
    result = check_layout(page, expected_charts)
    table_label = "Show complete-year totals" if annual else "Show cumulative table"
    page.get_by_text(table_label, exact=True).tap()
    expect(page.get_by_test_id("stDataFrame").first).to_be_visible()
    check_layout(page, expected_charts)
    # Reflow the already rendered charts without reloading the app.
    portrait = page.viewport_size
    page.set_viewport_size({'width': portrait['height'], 'height': portrait['width']})
    page.wait_for_timeout(400)
    check_layout(page, expected_charts)
    page.set_viewport_size(portrait)
    page.wait_for_timeout(400)
    check_layout(page, expected_charts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with dashboard_server() as url, sync_playwright() as playwright:
        for engine in ["chromium", "webkit"]:
            browser = getattr(playwright, engine).launch(headless=True)
            try:
                for width, height in [(320, 568), (375, 812), (390, 844), (768, 1024)]:
                    page = browser.new_page(viewport={'width': width, 'height': height},
                                            is_mobile=True, has_touch=True, device_scale_factor=2)
                    errors = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.goto(url)
                    page.get_by_test_id("stVegaLiteChart").first.locator("canvas").wait_for(timeout=60000)
                    for annual in [False, True]:
                        result = exercise_view(page, annual)
                        name = f"{engine}-{width}-{'annual' if annual else 'ytd'}"
                        if args.screenshots:
                            page.get_by_test_id("stMain").evaluate("e => e.scrollTop = 0")
                            page.screenshot(path=str(args.screenshots / f"{name}.png"))
                            for i, canvas in enumerate(page.get_by_test_id("stVegaLiteChart").locator("canvas").all()):
                                # Capturing canvas pixels avoids sticky toolbars obscuring chart titles.
                                data = canvas.evaluate("c => c.toDataURL()")
                                (args.screenshots / f"{name}-chart-{i+1}.png").write_bytes(base64.b64decode(data.split(',')[1]))
                        assert not errors, errors
                        print(json.dumps({'case': name, 'chart_widths': [c['width'] for c in result['charts']],
                                          'layout_and_touch': 'passed'}), flush=True)
                    page.close()
            finally:
                browser.close()


if __name__ == "__main__":
    main()
