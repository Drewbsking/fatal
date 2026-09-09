"""Check real chart rendering and time slider changes in headless Chromium.

Requires the optional Playwright package and its Chromium browser. Run from any
directory with: python scripts/benchmark_dashboard.py
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright
from streamlit.proto.ForwardMsg_pb2 import ForwardMsg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args()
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
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 1100})
                errors = []
                completions = []

                def receive_frame(payload):
                    if isinstance(payload, bytes):
                        message = ForwardMsg()
                        message.ParseFromString(payload)
                        if message.HasField("script_finished"):
                            completions.append(message.script_finished)

                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on("websocket", lambda connection: connection.on("framereceived", receive_frame))
                page.goto(url)
                canvas = page.get_by_test_id("stVegaLiteChart").first.locator("canvas")
                canvas.wait_for(timeout=60000)
                for view in ["YTD Dashboard", "Year Over Year"]:
                    if view == "Year Over Year":
                        page.get_by_text(view, exact=True).click()
                        page.get_by_text("Focus year (highlighted)", exact=True).wait_for()
                    page.wait_for_timeout(700)
                    for direction in ["ArrowLeft", "ArrowLeft", "ArrowRight"]:
                        slider = page.get_by_role("slider").first
                        old_year = slider.get_attribute("aria-valuenow")
                        old_pixels = canvas.evaluate("c => c.toDataURL()")
                        completion_start = len(completions)
                        started = time.perf_counter()
                        slider.press(direction)
                        new_year = slider.get_attribute("aria-valuenow")
                        prefix = "slider " if view == "YTD Dashboard" else "Showing complete years "
                        page.wait_for_function(
                            "text => document.body.innerText.includes(text)",
                            arg=prefix + new_year, timeout=15000,
                        )
                        page.wait_for_function(
                            """old => {
                                const c = document.querySelector('[data-testid=stVegaLiteChart] canvas');
                                return c && c.toDataURL() !== old;
                            }""", arg=old_pixels, timeout=15000,
                        )
                        page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
                        print(json.dumps({"view": view, "from": old_year, "to": new_year,
                                          "seconds": round(time.perf_counter() - started, 3)}), flush=True)
                        page.wait_for_timeout(200)
                        statuses = completions[completion_start:]
                        if statuses != [ForwardMsg.FINISHED_FRAGMENT_RUN_SUCCESSFULLY]:
                            raise AssertionError(f"Slider reran more than its section: {statuses}")
                        expected_charts = 3 if view == "YTD Dashboard" else 5
                        if page.get_by_test_id("stVegaLiteChart").count() != expected_charts:
                            raise AssertionError("Chart elements accumulated or disappeared after an update.")
                    if args.screenshot:
                        screenshot = (args.screenshot if view == "YTD Dashboard" else
                                      args.screenshot.with_stem(args.screenshot.stem + "-annual"))
                        page.screenshot(path=str(screenshot))
                # Include a full browser refresh to catch cache/spec mutation.
                page.reload()
                canvas.wait_for(timeout=30000)
                page.wait_for_timeout(700)
                if errors:
                    raise AssertionError(f"Browser rendering errors: {errors}")
                if page.get_by_test_id("stException").count():
                    raise AssertionError("Streamlit displayed an exception.")
                print("Both views and browser refresh passed without JavaScript errors.", flush=True)
            finally:
                browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    main()
