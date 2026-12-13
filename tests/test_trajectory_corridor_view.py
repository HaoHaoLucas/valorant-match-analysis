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
    harness = """
const assert = require('node:assert/strict')
const panel = {hidden:true}, menu = {}, button = {}, status = {}, slider = {}
const controls = {select:menu, button, input:slider, '#score':status, '#comparison':panel}
const document = {querySelector: selector => controls[selector]}
const html = require('node:fs').readFileSync(process.argv[1], 'utf8')
const source = html.split('<script>')[1].split('</script>')[0]
require('node:vm').runInNewContext(source, {document, Image:class {}}, {timeout:2000})
assert.equal(panel.hidden, true)
assert.equal(menu.hidden, true)
assert.equal(button.onclick, undefined)
assert.equal(slider.oninput, undefined)
assert.ok(status.textContent.length > 0)
"""
    subprocess.run(
        [node, "-e", harness, str(page)], stdin=subprocess.DEVNULL, check=True, timeout=60
    )
