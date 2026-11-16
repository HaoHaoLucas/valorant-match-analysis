from __future__ import annotations

import os
from pathlib import Path


def launch_browser(playwright):
    """Reuse an installed Chromium/Edge before asking Playwright to download one."""
    candidates = [os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH"),
                  r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                  r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"]
    for value in candidates:
        if value and Path(value).is_file():
            return playwright.chromium.launch(headless=True, executable_path=value)
    return playwright.chromium.launch(headless=True)
