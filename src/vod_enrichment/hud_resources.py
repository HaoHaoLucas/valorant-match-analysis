"""Versioned resource semantics and opt-in stability; no replay or label access."""
from copy import deepcopy
from .recognition_review import read, sha


class ResourceSemantics:
    def __init__(self, path, layout_sha256, game_version):
        self.config = read(path)
        self.pin = dict(version=self.config['version'], sha256=sha(path), game_version=game_version)
        self.layout_sha256 = layout_sha256
        self.game_version = game_version

    def resolve(self, agent, phase, side):
        if not self.game_version or self.game_version in ('unknown', 'unverified'):
            return None, 'match_version_unverified'
        for entry in self.config['profiles']:
            if (entry['layout_sha256'], entry['game_version'], entry['agent'], entry['phase'], entry['side']) == (
                    self.layout_sha256, self.game_version, agent, phase, side):
                return entry, None
        return None, 'agent_layout_version_mapping_unverified'

    def ability(self, profile, n, marks):
        item = (profile or {}).get('abilities', {}).get(str(n), {})
        provenance = dict(self.pin, mapping=deepcopy(item))
        if item.get('verified') is not True or not item.get('sources'):
            return None, 'agent_layout_slot_semantics_unverified', provenance
        if item.get('resource_type') != 'charges' or item.get('observation') != 'visible_marks':
            return None, 'resource_type_requires_dedicated_reader', provenance
        if (not item.get('ability_id') or type(item.get('maximum')) is not int or item['maximum'] < 0):
            return None, 'invalid_verified_resource_configuration', provenance
        if type(marks) is not int or not 0 <= marks <= item['maximum']:
            return None, 'resource_count_unreadable_or_out_of_range', provenance
        return dict(ability_id=item['ability_id'], resource_type='charges', remaining=marks,
                    maximum=item['maximum']), None, provenance

    def required(self, profile):
        item = (profile or {}).get('ultimate', {})
        valid = item.get('verified') is True and item.get('sources') and type(item.get('required')) is int and item['required'] > 0
        return item['required'] if valid else None, dict(self.pin, mapping=deepcopy(item))


class ResourceStability:
    """Only accepted fields: two adjacent equal observations, no inference of casts."""
    def __init__(self, accepted_fields=(), max_gap_ms=250):
        self.accepted = set(accepted_fields)
        self.max_gap = max_gap_ms
        self.states = {}

    def observe(self, key, pts, value, context, *, cut=False):
        if key[-1] not in self.accepted:return None
        before = self.states.get(key)
        continuous = before and before['context'] == context and 0 < pts-before['pts'] <= self.max_gap and not cut
        if not continuous:before = None
        state = dict(pts=pts, context=context, value=value, first=pts, stable=None)
        result = None
        if value is not None and before and before['value'] is not None:
            state['stable'] = before['stable']
            if value == before['value']:
                state['first'] = before['first']
                stable = before['stable']
                result = dict(value=value, first_observed_ms=state['first'], confirmed_ms=pts, change=None)
                if stable and stable['value'] != value:
                    result['change'] = dict(type='resource_change', before=stable['value'], after=value,
                        time_interval_ms=[stable['last_seen_ms'], state['first']])
                state['stable'] = dict(value=value, last_seen_ms=pts)
        self.states[key] = state
        return result


def merge_assisted(visual, assisted, *, choose='visual'):
    """Explicit product merge outside the pure-video adapter."""
    if choose not in ('visual', 'assisted'):raise ValueError('Explicit source choice required')
    if assisted is not None and not assisted.get('source'):raise ValueError('Assisted provenance required')
    a = assisted.get('value') if assisted else None
    v = visual.get('value')
    return dict(visual=deepcopy(visual), assisted=deepcopy(assisted),
                conflict=v is not None and a is not None and v != a,
                selected_source=choose, value=v if choose == 'visual' else a)
