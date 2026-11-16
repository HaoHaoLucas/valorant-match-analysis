from __future__ import annotations

from .base import ModelInfo, WinProbModel

_MODELS: dict[str, WinProbModel] = {}
_DEFAULT: str | None = None


def register(model: WinProbModel, *, default: bool = False) -> None:
    _MODELS[model.id] = model
    global _DEFAULT
    if default or _DEFAULT is None:
        _DEFAULT = model.id


def get(model_id: str | None) -> WinProbModel:
    key = model_id or _DEFAULT
    if not key or key not in _MODELS:
        known = ", ".join(sorted(_MODELS)) or "(none)"
        raise KeyError(f"unknown model {model_id!r}; have {known}")
    return _MODELS[key]


def default_id() -> str | None:
    return _DEFAULT


def set_default(model_id: str) -> None:
    if model_id not in _MODELS:
        raise KeyError(model_id)
    global _DEFAULT
    _DEFAULT = model_id


def list_models() -> list[ModelInfo]:
    return [{"id": m.id, "name": m.name} for m in _MODELS.values()]


def replace_all(models: list[WinProbModel], default: str) -> None:
    global _DEFAULT
    _MODELS.clear()
    for model in models:
        _MODELS[model.id] = model
    _DEFAULT = default


def bootstrap() -> None:
    from .lightgbm import ensure_fresh

    ensure_fresh()
