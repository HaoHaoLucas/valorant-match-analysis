"""Explicit assisted HUD -> trajectory-state adapter, never an evaluation reference."""
from .trajectory_schema import PlayerState, StateFrame


def state_frames(round_data):
    """Supply stable roster/life hints, with no minimap observations or positions."""
    round_uid = f"{round_data['map_id']}:r{round_data['round_num']}"
    last_known, segments = {}, {}
    for frame in round_data['timeline']:
        players = []
        for p in frame['player_states']:
            uid, life = p['player_uid'], p['life']['value']
            if life == 'alive' and last_known.get(uid) in (None, 'dead'):
                segments[uid] = segments.get(uid, 0)+1
            if life != 'unknown':
                last_known[uid] = life
            players.append(PlayerState(player_uid=uid, life_state=life,
                life_segment_id=f'{round_uid}:{uid}:life:{segments[uid]}' if uid in segments else None,
                identity_status='assigned', obs_status=None if life == 'dead' else 'unknown',
                unknown_reason=None if life == 'dead' else 'hud_has_no_minimap_position'))
        window = frame.get('action_window')
        yield StateFrame(state_id=f'{round_uid}:{frame["video_ms"]:.6f}', round_uid=round_uid,
                         video_ms=frame['video_ms'], action_ms=window['action_ms'] if window else None,
                         mode='rib_assisted', view_valid=False, players=players)
