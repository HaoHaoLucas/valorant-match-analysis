"""Process-owned file locks, automatically released by the OS after interruption."""
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path


class LockTimeout(ValueError):
    pass


@contextmanager
def artifact_lock(directory: Path, timeout: float = 3):
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'.artifact.lock'
    with path.open('a+b') as handle:
        handle.seek(0,os.SEEK_END)
        if handle.tell()==0:handle.write(b'0');handle.flush()
        deadline=time.monotonic()+timeout
        while True:
            try:
                handle.seek(0)
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic()>=deadline:raise LockTimeout('Artifact is being updated; retry') from exc
                time.sleep(.05)
        try:
            # Diagnostic metadata is not used to decide ownership; the kernel owns the lock.
            handle.seek(1);handle.truncate();handle.write(json.dumps({'pid':os.getpid(),'acquired_at':time.time()}).encode());handle.flush()
            yield
        finally:
            handle.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
