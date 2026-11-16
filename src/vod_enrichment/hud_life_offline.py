"""Revise pending observations after confirmation, retaining causal evidence."""
from copy import deepcopy


def backfill(clip,method):
    result=deepcopy(clip);pending={};revised=0
    for obs in result['observations']:
        pts=obs['video_ms']
        for slot in obs['slots']:
            raw=slot['results'][method];uid=slot.get('player_uid')
            key=(slot['slot_index'],uid)
            slot.setdefault('offline_results',{})[method]=deepcopy(raw)
            target=slot['offline_results'][method]
            if not uid:
                pending.pop(key,None);continue
            # A changed identity cannot inherit pending observations of an old one.
            for old in list(pending):
                if old[0]==slot['slot_index'] and old!=key:pending.pop(old)
            if raw['value']=='unknown':
                if raw.get('reason')=='waiting_for_temporal_support':
                    pending.setdefault(key,[]).append((pts,target))
                else:pending.pop(key,None)
                continue
            start=raw.get('candidate_start_ms')
            if raw['value'] in ('alive','dead') and start is not None:
                for previous_pts,previous in pending.get(key,[]):
                    if start<=previous_pts<pts:
                        previous.update(value=raw['value'],internal_state=raw['value'],
                            original_value='unknown',original_reason=previous['reason'],
                            reason='offline_same_candidate_chain_confirmed',
                            offline_revision=True,evidence_available_at_ms=pts,
                            candidate_start_ms=start,change_interval_ms=deepcopy(raw.get('change_interval_ms')),
                            life_segment_id=raw.get('life_segment_id'),
                            cold_start_event_time_unknown=raw['value']=='dead' and raw.get('change_interval_ms') is None)
                        revised+=1
            pending.pop(key,None)
    return result,revised
