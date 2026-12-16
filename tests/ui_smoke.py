"""Run a production UI smoke test with synthetic inputs and intercepted API calls."""
from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


def synthetic_pdb():
    return "\n".join(
        f"ATOM  {n:5}  CA  GLY A{n:4}{'A' if n == 3 else ' '}   "
        f"{n * 3.:8.3f}{(n % 4) * 1.:8.3f}{0.:8.3f}  1.00 12.00           C"
        for n in range(1, 12)
    ) + "\nEND\n"


def smoke(page, url, screenshots):
    errors, posts, polls = [], [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    def console_message(msg):
        if msg.type == "error" and "503 (Service Unavailable)" not in msg.text:
            errors.append(msg.text[:200])

    page.on("console", console_message)
    fake = {"id": "test", "status": "queued", "progress": 0, "message": "Queued"}
    data = synthetic_pdb()

    def api(route):
        path = route.request.url.split("/api/")[-1]
        if path == "capabilities":
            route.fulfill(json={"max_residues": 16, "missing": [], "refold_files_present": True})
        elif path == "jobs":
            posts.append(route.request.post_data_json)
            route.fulfill(status=202, json=fake)
        elif path == "jobs/test":
            polls.append(path)
            if len(polls) == 1:
                return route.fulfill(status=503)
            route.fulfill(json=dict(fake, status="failed", progress=100, result_url="/api/jobs/test/result.pdb",
                                    error="Refold unavailable. The Stage 2 PDB is still available."))
        elif path == "jobs/test/result.pdb":
            route.fulfill(body=data.replace("   3A", "   3 "), content_type="chemical/x-pdb")
        else:
            route.abort()

    def shot(name):
        if screenshots:
            screenshots.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(screenshots / (name + ".png")), full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    page.route("**/api/**", api)
    page.goto(url)
    expect(page).to_have_title("VenusSketch")
    expect(page.get_by_role("heading", name="VenusSketch", exact=True)).to_be_visible()
    expect(page.get_by_text("API connected", exact=False)).to_be_visible()
    shot("desktop")
    page.set_viewport_size({"width": 360, "height": 770})
    shot("mobile")
    upload = page.locator("input[type=file]")
    upload.set_input_files({"name": "bad.pdb", "mimeType": "text/plain", "buffer": b"bad file"})
    expect(page.get_by_role("alert")).to_be_visible()
    upload.set_input_files({"name": "sample.pdb", "mimeType": "text/plain", "buffer": data.encode()})
    expect(page.locator("#start-index")).to_be_visible()
    page.locator("#start-index").fill("8")
    page.locator("#end-index").fill("3A")
    page.locator("#end-index").fill("3")
    expect(page.locator("#count")).to_have_count(0)
    page.locator("#end-index").fill("3A")
    count = page.locator("#count")
    lock = page.get_by_role("button", name="Lock view")
    for bad in ("1.5", "10"):
        count.fill(bad)
        expect(lock).to_be_disabled()
    count.fill("4")
    page.locator("#sse").fill("HX")
    expect(lock).to_be_disabled()
    page.locator("#sse").fill("CEHU")
    page.locator("#refold-enabled").check()
    expect(lock).to_be_enabled(timeout=30000)
    page.wait_for_timeout(400)
    shot("mobile-input")
    page.set_viewport_size({"width": 1360, "height": 900})
    page.wait_for_timeout(600)
    shot("input")
    lock.click()
    canvas = page.locator(".sketch-canvas")
    expect(canvas).to_be_visible()
    original_width = int(canvas.get_attribute("width"))
    page.set_viewport_size({"width": 1000, "height": 800})
    box = canvas.bounding_box()
    x, y = box["x"], box["y"] + box["height"] / 2
    page.mouse.move(x + box["width"] * .8, y)
    page.mouse.down()
    page.mouse.move(x + box["width"] * .2, y - 30, steps=15)
    page.mouse.up()
    shot("locked")
    page.get_by_role("button", name="Run inference").click()
    expect(count).to_be_disabled()
    expect(upload).to_be_disabled()
    expect(page.get_by_text("Connection interrupted", exact=False)).to_be_visible(timeout=5000)
    expect(page.get_by_role("heading", name="Stage 2 result")).to_be_visible(timeout=10000)
    assert len(posts) == 1
    request = posts[0]
    assert request["left_anchor"]["insertion_code"] == "A"
    assert request["generated_sse"] == [3, 1, 2, 0]
    assert abs(request["sketch_points"][0]["x"] / original_width - .2) < .01
    assert "screenshot_data_url" not in request
    link = page.get_by_role("link", name="Download Stage 2 PDB")
    expect(link).to_be_visible()
    expect(link).to_have_css("background-color", "rgb(8, 105, 108)")
    expect(page.get_by_role("heading", name="Refold failed")).to_be_visible()
    expect(page.locator(".overlay")).to_have_count(0)
    page.wait_for_timeout(500)
    shot("result")
    page.get_by_text("Return to input structure").click()
    expect(page.locator(".downloads")).to_have_count(0)
    upload.set_input_files({"name": "sample.pdb", "mimeType": "text/plain", "buffer": data.encode()})
    expect(page.locator("#start-index")).to_have_value("")
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("web/dist"))
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    if not (args.dist / "index.html").exists():
        parser.error("Build the web app first")
    handler = partial(SimpleHTTPRequestHandler, directory=str(args.dist))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, sync_playwright() as playwright:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = playwright.chromium.launch(args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1360, "height": 900})
        try:
            smoke(page, f"http://127.0.0.1:{server.server_port}", args.screenshots)
            print("UI smoke test passed")
        finally:
            browser.close()
            server.shutdown()
