"""Exercise evidence lifecycle even when media events arrive after a selection."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_candidate_evidence_cannot_survive_map_player_or_empty_partition():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node required for standalone review lifecycle regression')
    result = subprocess.run([node, str(Path(__file__).with_name('trajectory_anchor_review_lifecycle.cjs'))],
                            capture_output=True, text=True, encoding='utf-8', timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
