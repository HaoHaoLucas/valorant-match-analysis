"""The comparison report also works for batches without changed tracks."""

import shutil
import subprocess

import pytest

from experiments.trajectory_corridor.view import build


def test_empty_report_does_not_start_playback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_bytes(b"")
    page = tmp_path / "comparison.html"
    build(tmp_path, catalog, page)
    html = page.read_text(encoding="utf-8")
    assert '<div id="comparison" hidden>' in html
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to run the embedded report script")
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    harness = """
const assert = require('node:assert/strict')
const panel = {hidden:true}, menu = {}, button = {}, status = {}, slider = {}
const controls = {select:menu, button, input:slider, '#score':status, '#comparison':panel}
const document = {querySelector: selector => controls[selector]}
const source = require('node:fs').readFileSync(0, 'utf8')
require('node:vm').runInNewContext(source, {document, Image:class {}})
assert.equal(panel.hidden, true)
assert.equal(menu.hidden, true)
assert.equal(button.onclick, undefined)
assert.equal(slider.oninput, undefined)
assert.ok(status.textContent.length > 0)
"""
    subprocess.run([node, "-e", harness], input=script.encode(), check=True, timeout=15)
