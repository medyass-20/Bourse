"""Capture the actual local Streamlit page with a fresh headless Chrome profile."""
import base64
import argparse
import json
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen

import websocket

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CHROME = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
profile = PROJECT / ".pytest_cache/chrome_step6"
profile.mkdir(parents=True, exist_ok=True)
shots = HERE / "captures"
shots.mkdir(exist_ok=True)
parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8516)
parser.add_argument("--prospective", action="store_true")
args = parser.parse_args()
url = f"http://127.0.0.1:{args.port}"

process = subprocess.Popen([str(CHROME), "--headless=new", "--disable-gpu", "--no-first-run",
    "--no-default-browser-check", "--disable-background-networking", "--hide-scrollbars",
    "--remote-debugging-port=9336", "--remote-allow-origins=*", f"--user-data-dir={profile}",
    "--window-size=1600,1300", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    creationflags=subprocess.CREATE_NO_WINDOW)
ws = None
try:
    for _ in range(50):
        try:
            target = json.load(urlopen(Request(f"http://127.0.0.1:9336/json/new?{url}", method="PUT"), timeout=2))
            break
        except Exception:
            time.sleep(.3)
    else:
        raise RuntimeError("Headless Chrome debugging endpoint unavailable")
    ws = websocket.create_connection(target["webSocketDebuggerUrl"], timeout=20,
                                      http_no_proxy=["127.0.0.1", "localhost"])
    serial = 0

    def call(method, params=None):
        global serial
        serial += 1
        ident = serial
        ws.send(json.dumps({"id": ident, "method": method, "params": params or {}}))
        while True:
            response = json.loads(ws.recv())
            if response.get("id") == ident:
                if "error" in response:
                    raise RuntimeError(response["error"])
                return response.get("result", {})

    def evaluate(code):
        result = call("Runtime.evaluate", {"expression": code, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")

    call("Page.enable")
    call("Runtime.enable")
    call("Emulation.setDeviceMetricsOverride", {"width": 1600, "height": 1300, "deviceScaleFactor": 1, "mobile": False})
    for _ in range(70):
        if evaluate("document.body.innerText.includes('6b5e78defccf681a36290e31442414b934bf0acec2dc6a79857912db4966174a') && document.querySelectorAll('[data-testid=stMetric]').length >= 10"):
            break
        time.sleep(.4)
    else:
        raise RuntimeError("Streamlit did not render the expected new model: " + str(evaluate("document.body.innerText")))

    def screenshot(name):
        result = call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        (shots / name).write_bytes(base64.b64decode(result["data"]))

    time.sleep(1)
    screenshot("dashboard_prospectif.png" if args.prospective else "dashboard_nouveau_modele.png")
    # Open the actual action selector and choose MSFT using the browser UI.
    evaluate("""(()=>{const e=[...document.querySelectorAll('[data-testid=stSelectbox]')].find(e=>e.innerText.includes('Fiche action')); e.scrollIntoView({block:'center'}); e.querySelector('[role=combobox]').click(); return true;})()""")
    time.sleep(.4)
    option = evaluate("""(()=>{const e=[...document.querySelectorAll('[role=option]')].find(e=>e.innerText.trim()==='MSFT');if(e){e.click();return true;}return false;})()""")
    if not option:
        call("Input.insertText", {"text": "MSFT"})
        time.sleep(.4)
        call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13})
        call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13})
    for _ in range(40):
        if evaluate("document.body.innerText.includes('Fiche action · MSFT')"):
            break
        time.sleep(.3)
    else:
        raise RuntimeError("MSFT action sheet was not selected")
    evaluate("""(()=>{const e=[...document.querySelectorAll('h3')].find(e=>e.innerText.includes('Fiche action'));e.scrollIntoView({block:'start'});return true;})()""")
    time.sleep(1)
    screenshot("fiche_msft_prospectif.png" if args.prospective else "fiche_msft_rejeu.png")
    evaluate("""(()=>{const e=[...document.querySelectorAll('summary')].find(e=>e.innerText.includes('Traçabilité'));if(e){e.click();e.scrollIntoView({block:'center'});}return true;})()""")
    time.sleep(.5)
    screenshot("tracabilite_prospectif.png" if args.prospective else "tracabilite_sha256.png")
    (HERE / ("browser_evidence_prospective.json" if args.prospective else "browser_evidence.json")).write_text(json.dumps({"actual_browser": "headless Chrome",
        "url": url, "expected_model_sha256": "6b5e78defccf681a36290e31442414b934bf0acec2dc6a79857912db4966174a",
        "page_text": evaluate("document.body.innerText"), "screenshots": [p.name for p in shots.glob('*.png')]}, indent=2), encoding="utf-8")
    print("Actual Streamlit screenshots saved:", [p.name for p in shots.glob("*.png")])
finally:
    if ws:
        ws.close()
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
