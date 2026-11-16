"""Explicit optional telemetry adapter; never imported by pure-video ingestion."""
from .trajectory_schema import VideoInput


def assisted_context(video_input: VideoInput, map_id: str, round_uid: str):
    from .replay import context

    rnd = next(r for r in video_input.rounds if r.round_uid == round_uid)
    return {'mode': 'rib_assisted', 'round_uid': round_uid,
            'auxiliary_sources': {'rib_map_id': map_id, 'fields': ['roster', 'agents', 'life_states', 'positions', 'casts']},
            'context': context(map_id, rnd.round_num)}
