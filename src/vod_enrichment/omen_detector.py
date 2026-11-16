"""Shared, explicit production detector. Frozen experiments remain unchanged."""
from pathlib import Path

from . import omen_flight, omen_ring_shape
from .store import digest

DEFAULT = {'name': 'hollow_ring', 'min_ring_fraction': .60, 'min_hollow_contrast': 45}


def configuration(config=None):
    value = dict(DEFAULT if config is None else config)
    if value.get('name') not in {'original', 'hollow_ring'}:
        raise ValueError('Unknown Omen detector')
    if value['name'] == 'hollow_ring' and value != DEFAULT:
        raise ValueError('Production hollow-ring detector requires frozen parameters')
    return value


def fingerprint(config=None):
    return digest({'config': configuration(config), 'code': {
        n: Path(__file__).with_name(n).read_text(encoding='utf-8') for n in
        ('omen_detector.py', 'omen_flight.py', 'omen_ring_shape.py', 'attribution_features.py')}})


def candidates(roi, template, min_score=.61, *, detector=None):
    config = configuration(detector)
    if config['name'] == 'original':
        return omen_flight.candidates(roi, template, min_score, teal_saturation_min=None)
    return omen_ring_shape.candidates(roi, template, min_score,
        min_ring_fraction=config['min_ring_fraction'], min_hollow_contrast=config['min_hollow_contrast'])
