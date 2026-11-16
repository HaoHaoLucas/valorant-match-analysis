"""Machine-local placement for rebuildable video caches."""
import json
from pathlib import Path


def cache_root(root: Path) -> Path:
    config = root / 'storage.local.json'
    if not config.exists():
        return root / 'cache'
    value = json.loads(config.read_text(encoding='utf-8')).get('cache_directory')
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError('cache_directory must be an absolute local path')
    return Path(value)
