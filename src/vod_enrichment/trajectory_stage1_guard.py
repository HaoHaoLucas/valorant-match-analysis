"""Python file-access isolation audit for the independent inference call."""
from contextlib import contextmanager
from pathlib import Path
import sys

_active = []
_installed = False


def _audit(event, args):
    if event!='open' or not _active or not isinstance(args[0],(str,bytes)):
        return
    path=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
    for roots,files in _active:
        if path in files or any(path.is_relative_to(root) for root in roots):
            raise PermissionError(f'Independent inference blocked protected input: {path}')


@contextmanager
def independent_files(*, roots=(), files=()):
    """Covers Python open/Path.read; this is not an OS/native-library sandbox."""
    global _installed
    if not _installed:
        sys.addaudithook(_audit)
        _installed=True
    policy=([Path(p).resolve() for p in roots],{Path(p).resolve() for p in files})
    _active.append(policy)
    try:
        yield
    finally:
        _active.remove(policy)
