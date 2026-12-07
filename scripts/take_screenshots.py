import base64
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from choreographer.browsers.chromium import Chromium
from websockets.sync.client import connect


PROJECT_DIR = Path(__file__).resolve().parents[1]
IMAGE_DIR = PROJECT_DIR / "docs" / "images"
VIEWPORT_WIDTH = 1680
VIEWPORT_HEIGHT = 1200


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _stop_process(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)


def _read_log(log_path):
    try:
        return log_path.read_text(errors="replace")[-4000:]
    except OSError:
        return ""


def _start_app(port, log_path):
    log_file = log_path.open("w")
    process = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.address", "127.0.0.1",
            "--server.port", str(port),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=PROJECT_DIR,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return process, log_file


def _wait_for_app(process, port, log_path):
    health_url = f"http://127.0.0.1:{port}/_stcore/health"
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Streamlit exited before becoming healthy.\n{_read_log(log_path)}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as response:
                if response.status == 200 and response.read().strip() == b"ok":
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Streamlit did not become healthy.\n{_read_log(log_path)}")


class ChromePage:
    def __init__(self, process, socket):
        self.process = process
        self.socket = socket
        self.next_id = 0

    def call(self, method, **params):
        self.next_id += 1
        command_id = self.next_id
        self.socket.send(json.dumps({"id": command_id, "method": method, "params": params}))
        while True:
            message = json.loads(self.socket.recv())
            if message.get("id") != command_id:
                continue
            if "error" in message:
                raise RuntimeError(f"{method}: {message['error']}")
            return message.get("result", {})

    def evaluate(self, expression):
        result = self.call(
            "Runtime.evaluate", expression=expression,
            returnByValue=True, awaitPromise=True,
        )
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"].get("text", "Browser evaluation failed"))
        return result.get("result", {}).get("value")

    def wait_for(self, expression, label, timeout=120):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.evaluate(expression):
                return
            if self.process.poll() is not None:
                raise RuntimeError("Chrome exited unexpectedly")
            time.sleep(0.5)
        raise TimeoutError(f"Timed out waiting for {label}")

    def click_at(self, x, y):
        for event_type in ("mousePressed", "mouseReleased"):
            self.call(
                "Input.dispatchMouseEvent", type=event_type, x=x, y=y,
                button="left", clickCount=1,
            )

    def click_element(self, expression, label):
        target = self.evaluate(
            f"(() => {{ const element = {expression}; if (!element) return null; "
            "element.scrollIntoView({block: 'center', inline: 'center'}); "
            "const rect = element.getBoundingClientRect(); "
            "return {x: rect.x + rect.width / 2, y: rect.y + rect.height / 2}; })()"
        )
        if not target:
            raise RuntimeError(f"Could not find {label}")
        self.click_at(target["x"], target["y"])

    def settle(self):
        self.wait_for(
            "!document.querySelector('[data-testid=\"stStatusWidget\"]') && "
            "!document.querySelector('[data-testid=\"stSkeleton\"]')",
            "the app to finish rendering",
        )
        time.sleep(2.5)

    def _selectbox(self, label):
        return (
            "[...document.querySelectorAll('[data-testid=\"stSelectbox\"]')]"
            f".find(box => box.querySelector('label')?.innerText.trim() === {json.dumps(label)})"
        )

    def select_value(self, label, value, prefix=False):
        box = self._selectbox(label)
        value_json = json.dumps(value)
        match = (
            f"candidate.toLocaleLowerCase().startsWith({value_json}.toLocaleLowerCase())"
            if prefix else
            f"candidate.toLocaleLowerCase() === {value_json}.toLocaleLowerCase()"
        )
        current_matches = (
            f"(() => {{ const box = {box}; if (!box) return false; "
            "const candidates = [box.querySelector('input[role=\"combobox\"]')?.value || '', "
            "...box.innerText.split('\\n').map(text => text.trim()).filter(Boolean)]; "
            f"return candidates.some(candidate => {match}); }})()"
        )
        if self.evaluate(current_matches):
            return

        self.click_element(
            f"({box})?.querySelector('[role=\"combobox\"]') || ({box})?.querySelector('[data-baseweb=\"select\"]')",
            f"the {label} selector",
        )
        self.wait_for(
            "!!(document.querySelector('[role=\"listbox\"]') || document.querySelector('[role=\"option\"]'))",
            f"the {label} options",
            timeout=10,
        )
        text_input = self.evaluate(
            "(() => { const box = " + box + "; const input = box?.querySelector('input'); "
            "if (!input) return null; const rect = input.getBoundingClientRect(); "
            "return {x: rect.x + rect.width / 2, y: rect.y + rect.height / 2}; })()"
        )
        if text_input:
            self.click_at(text_input["x"], text_input["y"])
            self.call("Input.dispatchKeyEvent", type="keyDown", key="Meta", code="MetaLeft", modifiers=4)
            self.call("Input.dispatchKeyEvent", type="keyDown", key="a", code="KeyA", modifiers=4)
            self.call("Input.dispatchKeyEvent", type="keyUp", key="a", code="KeyA", modifiers=4)
            self.call("Input.dispatchKeyEvent", type="keyUp", key="Meta", code="MetaLeft")
            self.call("Input.insertText", text=value)

        def option_expression():
            return (
                "(() => { const options = [...document.querySelectorAll('[role=\"option\"]')]; "
                f"return options.some(option => {{ const candidate = option.innerText.trim(); return {match}; }}); }})()"
            )

        self.wait_for(option_expression(), f"the {value} option", timeout=15)
        option = (
            "[...document.querySelectorAll('[role=\"option\"]')]"
            f".find(option => {{ const candidate = option.innerText.trim(); return {match}; }})"
        )
        self.click_element(option, f"the {value} option")
        self.settle()
        try:
            self.wait_for(current_matches, f"{label} to show {value}", timeout=15)
        except TimeoutError as error:
            displayed = self.evaluate(f"({box})?.outerHTML || ''")
            options = self.evaluate(
                "[...document.querySelectorAll('[role=\"option\"]')]"
                ".map(option => option.innerText.trim()).join(' | ')"
            )
            raise RuntimeError(
                f"Could not select {value!r} in {label}; displayed={displayed!r}, options={options!r}"
            ) from error

    def click_tab(self, label):
        tab = (
            "[...document.querySelectorAll('[role=\"tab\"]')]"
            f".find(item => item.innerText.trim() === {json.dumps(label)})"
        )
        self.click_element(tab, f"the {label} tab")
        self.wait_for(
            f"({tab})?.getAttribute('aria-selected') === 'true'",
            f"the {label} tab to open",
        )
        self.settle()

    def dismiss_popups(self):
        self.call("Input.dispatchKeyEvent", type="keyDown", key="Escape", code="Escape")
        self.call("Input.dispatchKeyEvent", type="keyUp", key="Escape", code="Escape")
        self.evaluate(
            "(() => { const welcome = [...document.querySelectorAll('details')]"
            ".find(item => item.innerText.includes('Welcome to Scout Sheet')); "
            "if (welcome?.open) welcome.querySelector('summary')?.click(); "
            "document.querySelectorAll('[data-testid=\"stToast\"] button, "
            "[role=\"dialog\"] button[aria-label*=\"close\" i]').forEach(button => button.click()); "
            "document.activeElement?.blur(); window.scrollTo(0, 0); "
            "document.querySelectorAll('[data-testid=\"stMain\"], section').forEach(item => item.scrollTop = 0); })()"
        )
        self.call("Input.dispatchMouseEvent", type="mouseMoved", x=VIEWPORT_WIDTH - 2, y=VIEWPORT_HEIGHT - 2)
        time.sleep(0.5)

    def assert_view(self, expected, label):
        expression = f"document.body.innerText.includes({json.dumps(expected)})"
        if not self.evaluate(expression):
            raise RuntimeError(f"Expected wording {expected!r} is missing from {label}")

    def screenshot(self, name):
        self.dismiss_popups()
        data = self.call("Page.captureScreenshot", format="png")["data"]
        path = IMAGE_DIR / name
        path.write_bytes(base64.b64decode(data))
        with path.open("rb") as image:
            header = image.read(24)
        dimensions = (int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big"))
        if dimensions != (VIEWPORT_WIDTH, VIEWPORT_HEIGHT):
            raise RuntimeError(f"{name} has size {dimensions}, expected {(VIEWPORT_WIDTH, VIEWPORT_HEIGHT)}")
        print(f"Saved {path.relative_to(PROJECT_DIR)} ({dimensions[0]}×{dimensions[1]})")


def _start_chrome(chrome_path, debug_port, profile_dir):
    process = subprocess.Popen(
        [
            chrome_path,
            "--headless=new",
            f"--remote-debugging-port={debug_port}",
            "--remote-allow-origins=*",
            f"--user-data-dir={profile_dir}",
            f"--window-size={VIEWPORT_WIDTH},{VIEWPORT_HEIGHT}",
            "--force-device-scale-factor=1",
            "--hide-scrollbars",
            "--no-first-run",
            "--no-default-browser-check",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return process


def _connect_chrome(process, debug_port):
    endpoint = f"http://127.0.0.1:{debug_port}/json"
    deadline = time.monotonic() + 30
    target_url = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Chrome exited before exposing its debugging endpoint")
        try:
            with urllib.request.urlopen(endpoint, timeout=2) as response:
                targets = [target for target in json.load(response) if target.get("type") == "page"]
            if targets:
                target_url = targets[0]["webSocketDebuggerUrl"]
                break
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.5)
    if target_url is None:
        raise TimeoutError("Chrome did not expose a page target")
    return ChromePage(process, connect(target_url, max_size=None, open_timeout=10, legacy=True))


def _download_report(page, download_dir):
    download_dir.mkdir(parents=True, exist_ok=True)
    try:
        page.call("Browser.setDownloadBehavior", behavior="allow", downloadPath=str(download_dir))
    except RuntimeError:
        page.call("Page.setDownloadBehavior", behavior="allow", downloadPath=str(download_dir))

    button = (
        "[...document.querySelectorAll('button')]"
        ".find(item => item.innerText.trim() === 'Download scouting report')"
    )
    page.click_element(button, "the scouting report download button")
    deadline = time.monotonic() + 120
    report_path = download_dir / "scout-sheet-scouting-report.html"
    while time.monotonic() < deadline:
        if report_path.is_file() and not list(download_dir.glob("*.crdownload")):
            if report_path.stat().st_size > 1000:
                return report_path
        time.sleep(0.5)
    raise TimeoutError("The printable scouting report did not finish downloading")


def _run():
    chrome_path = Chromium.find_browser(skip_local=False)
    if not chrome_path:
        raise RuntimeError("Chrome for Testing is missing; install it with `uv run plotly_get_chrome -y`.")

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    app_port = _free_port()
    debug_port = _free_port()

    with tempfile.TemporaryDirectory(prefix="scout-sheet-screenshots-") as temp_dir:
        temp_path = Path(temp_dir)
        app, app_log = _start_app(app_port, temp_path / "streamlit.log")
        chrome = None
        page = None
        try:
            _wait_for_app(app, app_port, temp_path / "streamlit.log")
            chrome = _start_chrome(chrome_path, debug_port, temp_path / "chrome-profile")
            page = _connect_chrome(chrome, debug_port)
            page.call("Page.enable")
            page.call("Runtime.enable")
            page.call(
                "Emulation.setDeviceMetricsOverride",
                width=VIEWPORT_WIDTH, height=VIEWPORT_HEIGHT,
                deviceScaleFactor=1, mobile=False,
            )
            page.call("Page.navigate", url=f"http://127.0.0.1:{app_port}")
            page.wait_for("document.body.innerText.includes('Hot zones')", "the Utility Map")
            page.settle()

            page.select_value("Circuit", "VCT Americas")
            page.select_value("Team", "Cloud9", prefix=True)
            page.select_value("Map", "lotus")
            page.select_value("Side", "defense")
            page.wait_for(
                "document.body.innerText.includes('Hot zones') && document.body.innerText.includes('Cloud9')",
                "the Cloud9 Utility Map",
            )
            page.assert_view("Hot zones", "the Utility Map")
            page.screenshot("utility-map.png")

            page.click_tab("Operator Profiler")
            page.select_value("Map", "All maps")
            page.wait_for("document.body.innerText.includes('Who buys the Operator')", "the Operator Profiler")
            page.assert_view("Cloud9 Operator profile · All maps", "the Operator Profiler")
            page.screenshot("operator-profiler.png")

            page.select_value("Team", "G2 Esports", prefix=True)
            page.click_tab("Counter Plan")
            page.select_value("Map", "lotus")
            page.select_value("Side", "defense")
            page.wait_for(
                "document.body.innerText.includes('Counter Plan · Lotus · Defense')",
                "G2 Esports Counter Plan for Lotus defense",
            )
            page.assert_view("Counter Plan · Lotus · Defense", "the Counter Plan")
            page.screenshot("counter-plan.png")

            report_path = _download_report(page, temp_path / "downloads")
            page.call("Page.navigate", url=report_path.as_uri())
            page.wait_for(
                "document.body.innerText.includes('G2 Esports · Scouting Report')",
                "the printable G2 Esports scouting report",
            )
            page.assert_view("Lotus · Defense", "the printable scouting report")
            page.screenshot("scouting-report.png")
        finally:
            if page is not None:
                page.socket.close()
            _stop_process(chrome)
            _stop_process(app)
            app_log.close()


if __name__ == "__main__":
    _run()