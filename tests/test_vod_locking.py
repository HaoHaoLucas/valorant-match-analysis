import os
from pathlib import Path
import subprocess
import sys
import pytest
from src.vod_enrichment.locking import artifact_lock,LockTimeout


def test_process_interruption_releases_artifact_lock(tmp_path):
    script='from pathlib import Path; import os,sys; from src.vod_enrichment.locking import artifact_lock;\nwith artifact_lock(Path(sys.argv[1])):\n print("locked",flush=True)\n os._exit(17)\n'
    child=subprocess.run([sys.executable,'-c',script,str(tmp_path)],capture_output=True,text=True,timeout=10)
    assert child.returncode==17 and child.stdout.strip()=='locked'
    with artifact_lock(tmp_path,timeout=.2):pass


def test_competing_writer_cannot_enter(tmp_path):
    script='from pathlib import Path; import sys; from src.vod_enrichment.locking import artifact_lock,LockTimeout;\ntry:\n with artifact_lock(Path(sys.argv[1]),timeout=.15): print("entered")\nexcept LockTimeout: print("blocked")\n'
    with artifact_lock(tmp_path):
        child=subprocess.run([sys.executable,'-c',script,str(tmp_path)],capture_output=True,text=True,timeout=10)
        assert child.returncode==0 and child.stdout.strip()=='blocked'
    with artifact_lock(tmp_path,timeout=.2):pass
