import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
import websockets
import asyncio

CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUTPUT_DIR = Path(r"reports/figures/screenshots")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PAGES = [
    ("01_overview", ""),
    ("02_predict_rul", "predict"),
    ("03_dataset_explorer", "dataset"),
    ("04_eda", "eda"),
    ("05_preprocessing_features", "preprocessing"),
    ("06_model_performance", "performance"),
    ("07_prediction_diagnostics", "diagnostics"),
    ("08_methodology_limitations", "methodology"),
]

VIEWPORTS = [
    ("1366x768", 1366, 768),
    ("1920x1080", 1920, 1080),
]


async def cdp_command(ws, req_id, method, params=None):
    payload = {"id": req_id, "method": method, "params": params or {}}
    await ws.send(json.dumps(payload))
    while True:
        resp = json.loads(await ws.recv())
        if resp.get("id") == req_id:
            return resp.get("result", {})


async def capture_all():
    with tempfile.TemporaryDirectory() as user_data_dir:
        # 1. Start Chrome with remote debugging
        proc = subprocess.Popen([
            CHROME_PATH,
            "--headless=new",
            "--remote-debugging-port=9222",
            "--remote-allow-origins=*",
            f"--user-data-dir={user_data_dir}",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
        ])
        try:
            time.sleep(2.5)
            # Find WebSocket URL
            with urllib.request.urlopen("http://localhost:9222/json/list") as r:
                targets = json.loads(r.read().decode())
            page_targets = [t for t in targets if t.get("type") == "page"]
            ws_url = (page_targets[0] if page_targets else targets[0])["webSocketDebuggerUrl"]

            async with websockets.connect(ws_url, max_size=25_000_000) as ws:
                req_id = 1
                await cdp_command(ws, req_id, "Page.enable"); req_id += 1

                for prefix, path in PAGES:
                    url = f"http://localhost:8501/{path}"
                    for vp_name, width, height in VIEWPORTS:
                        print(f"Capturing {prefix} at {vp_name} ...")
                        await cdp_command(ws, req_id, "Emulation.setDeviceMetricsOverride", {
                            "width": width,
                            "height": height,
                            "deviceScaleFactor": 1,
                            "mobile": False,
                        })
                        req_id += 1

                        await cdp_command(ws, req_id, "Page.navigate", {"url": url})
                        req_id += 1

                        # Wait for Streamlit to render completely
                        await asyncio.sleep(4.5)

                        res = await cdp_command(ws, req_id, "Page.captureScreenshot", {"format": "png"})
                        req_id += 1

                        import base64
                        png_bytes = base64.b64decode(res["data"])
                        dest_file = OUTPUT_DIR / f"{prefix}_{vp_name}.png"
                        dest_file.write_bytes(png_bytes)
                        print(f"  Saved {dest_file} ({len(png_bytes):,} bytes)")

                        if vp_name == "1920x1080" and path == "predict":
                            await cdp_command(ws, req_id, "Runtime.evaluate", {
                                "expression": """
                                (() => {
                                    const labels = Array.from(document.querySelectorAll('label'));
                                    const bundled = labels.find(l => l.innerText.includes('Bundled sample'));
                                    if (bundled) bundled.click();
                                })()
                                """
                            })
                            req_id += 1
                            await asyncio.sleep(2.0)
                            await cdp_command(ws, req_id, "Runtime.evaluate", {
                                "expression": """
                                (() => {
                                    const btns = Array.from(document.querySelectorAll('button'));
                                    const predBtn = btns.find(b => b.innerText.includes('Predict RUL'));
                                    if (predBtn) predBtn.click();
                                })()
                                """
                            })
                            req_id += 1
                            await asyncio.sleep(4.5)
                            res = await cdp_command(ws, req_id, "Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})
                            req_id += 1
                            dest_file = OUTPUT_DIR / "02b_predict_rul_result_1920x1080.png"
                            dest_file.write_bytes(base64.b64decode(res["data"]))
                            print(f"  Saved {dest_file}")

                        if vp_name == "1920x1080" and path == "performance":
                            await cdp_command(ws, req_id, "Runtime.evaluate", {
                                "expression": """
                                (() => {
                                    const labels = Array.from(document.querySelectorAll('label'));
                                    const tab = labels.find(l => l.innerText.includes('Explainability & Coverage'));
                                    if (tab) tab.click();
                                })()
                                """
                            })
                            req_id += 1
                            await asyncio.sleep(3.5)
                            res = await cdp_command(ws, req_id, "Page.captureScreenshot", {"format": "png"})
                            req_id += 1
                            dest_file = OUTPUT_DIR / "06b_explainability_coverage_1920x1080.png"
                            dest_file.write_bytes(base64.b64decode(res["data"]))
                            print(f"  Saved {dest_file}")

        finally:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    asyncio.run(capture_all())
