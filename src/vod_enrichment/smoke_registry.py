"""Replay identifiers and mechanism constraints, independent of visual models."""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class SmokeRule:
    agent: str
    mechanism: str
    persistent: bool = False
    repeatable: bool = False
    group_cast: bool = False
    posthumous: bool = False


RULES = {
    'dark-cover': SmokeRule('omen', 'remote_marker'),
    'sky-smoke': SmokeRule('brimstone', 'map_selection', group_cast=True),
    'ruse': SmokeRule('clove', 'map_selection', group_cast=True, posthumous=True),
    'nebula-dissipate': SmokeRule('astra', 'star_activation', persistent=True),
    'nebula': SmokeRule('astra', 'star_activation', persistent=True),
    'cloudburst': SmokeRule('jett', 'steerable_projectile'),
    'cove': SmokeRule('harbor', 'remote_marker_shield'),
    'poison-cloud': SmokeRule('viper', 'emitter_toggle', persistent=True, repeatable=True),
    'cyber-cage': SmokeRule('cypher', 'deployed_trigger', persistent=True),
}
CLASSES = ('smoke_body', 'cage_body', 'moving_marker', 'deployed_device', 'astra_star')
VERSION = 'smoke-registry-1'


def compatible(class_name):
    if class_name == 'cage_body':
        return ['cyber-cage']
    if class_name == 'astra_star':
        return ['nebula-dissipate', 'nebula']
    if class_name == 'deployed_device':
        return ['poison-cloud', 'cyber-cage']
    if class_name == 'moving_marker':
        return ['dark-cover', 'cloudburst', 'cove', 'poison-cloud', 'cyber-cage']
    return list(RULES)


def manifest():
    return {'version': VERSION, 'classes': list(CLASSES),
            'rules': {key: asdict(value) for key, value in RULES.items()},
            'stars': 'Deployment cue, never a smoke cast',
            'event_semantics': 'Raw RIB roles remain unverified until source review',
            'harbor': '11.10+ selected-location Cove; shield is not a new deployment'}
