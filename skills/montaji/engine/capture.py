"""Screenshots of a website (or a local app in development) for the "device" item.

The browser starts with an empty profile: no sign-ins, no cookies from the user's own browser.
"""
from __future__ import annotations
import re
import time
import urllib.parse
from pathlib import Path

from . import web

VIEWS = {"phone": (390, 844, 3, True), "laptop": (1440, 900, 2, False)}  # width, height, pixel ratio, mobile
MAX_HEIGHT = 5000  # css px: a long page is cut here


def check_url(url: str) -> str:
    url = url.strip()
    if "://" not in url:
        url = ("http://" if re.match(r"^(localhost|127\.|\[::1\])", url) else "https://") + url
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("capture takes a web address (http or https)")
    return url


def load(b, url: str, limit=30.0):
    """Open a real website: a page still fetching pictures or trackers after `limit` s is taken as it is."""
    nav = b.call("Page.navigate", url=url)
    if nav.get("errorText"):
        raise ValueError(f"could not open {url}: {nav['errorText']}")
    end = time.time() + limit
    state = ""
    while time.time() < end:
        try:
            state = b.js("location.href === 'about:blank' ? '' : document.readyState")
        except RuntimeError:  # the page is being replaced (a redirect)
            state = ""
        if state == "complete":
            return
        time.sleep(0.1)
    if state != "interactive":
        raise ValueError(f"{url} did not load in {int(limit)} s")


def shoot(url: str, out: Path, device="phone", full=True, wait=2.0) -> Path:
    url = check_url(url)
    W, H, ratio, mobile = VIEWS[device]
    b = web.Browser(W, H, online=True)
    try:
        b.call("Emulation.setDeviceMetricsOverride", width=W, height=H, deviceScaleFactor=ratio, mobile=mobile)
        b.call("Emulation.setDefaultBackgroundColorOverride", color={"r": 255, "g": 255, "b": 255, "a": 1})
        if mobile:
            b.call("Emulation.setTouchEmulationEnabled", enabled=True)
            ua = b.js("navigator.userAgent").replace("HeadlessChrome", "Chrome")
            ua = re.sub(r"\([^)]*\)", "(Linux; Android 10; K)", ua, count=1).replace(" Safari/", " Mobile Safari/")
            b.call("Network.setUserAgentOverride", userAgent=ua)
        load(b, url)
        time.sleep(wait)
        height = H
        if full:  # scroll through once so lazy pictures load, then go back to the top
            total = int(b.js("Math.max(document.body?.scrollHeight || 0, document.documentElement?.scrollHeight || 0)") or H)
            height = max(H, min(total, MAX_HEIGHT))
            for y in range(0, height, H):
                b.js(f"window.scrollTo(0,{y});true")
                time.sleep(0.25)
            b.js("window.scrollTo(0,0);true")
            time.sleep(0.6)
        r = b.call("Page.captureScreenshot", format="png", fromSurface=True, captureBeyondViewport=height > H,
                   clip={"x": 0, "y": 0, "width": W, "height": height, "scale": 1})
        import base64
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(base64.b64decode(r["data"]))
        return out
    finally:
        b.close()
