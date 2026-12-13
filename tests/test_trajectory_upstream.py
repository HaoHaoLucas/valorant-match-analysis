import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.vod_enrichment import trajectory_upstream as upstream
from src.vod_enrichment.trajectory_upstream_assignment import assign_round, player_scores


@pytest.mark.parametrize('team,expected', [(None, 'base'), ('opponents', 'base'), ('allies', 'adapted')])
def test_allied_portrait_only_for_agent_on_visible_team(team, expected):
    roster = [dict(team_uid='allies', agent='Waylay'), dict(team_uid='opponents', agent='hush')]
    source = dict(minimap_team_uid=team, roster=roster)
    models = dict(checkpoint='base.pt', checkpoint_sha256='base')
    assert upstream.portrait_checkpoint(models, source) is models
    models['allied_portrait'] = dict(agent='waylay', checkpoint='adapted.pt', checkpoint_sha256='adapted')
    selected = upstream.portrait_checkpoint(models, source)
    assert (selected['checkpoint'], selected['checkpoint_sha256']) == (expected + '.pt', expected)


def test_team_roster_pooling_keeps_background_and_unmapped_mirrors_out():
    roster = [dict(player_uid='a', team_uid='left', agent='kay/o'),
              dict(player_uid='b', team_uid='right', agent='kayo')]
    colors = dict(red=.99, teal=.01)
    mapping = dict(left='red', right='teal')
    assert player_scores(dict(kayo=.85), colors, {}, roster) == {}
    scores = player_scores(dict(kayo=.85), colors, mapping, roster)
    assert scores['b'] < scores['a'] <= 0  # Matching color supplies no positive evidence.
    assert not player_scores(dict(kayo=.12, non_player=.88), colors, mapping, roster)


def test_assignment_respects_competing_tracks_and_native_barrier():
    observations, evidence = [], {}
    for i in range(5):
        obs = dict(video_ms=i*67, round_uid='r', segment_id=int(i >= 3),
                   roi_px=[0, 0, 400, 400], view_valid=True, detections=[])
        for j, x in enumerate((10, 90)):
            did = f'{i}-{j}'
            obs['detections'].append(dict(detection_id=did, center_px=[x, 50]))
            # Second track can take another well-supported slot. Both cannot claim A.
            scores = {'a': 2.5, 'b': .1} if j == 0 else {'a': 1.9, 'b': 1.6}
            if i >= 3:
                scores = {'a': .7, 'b': .7}
            evidence[did] = dict(scores=scores, weight=1., segment=obs['segment_id'])
        observations.append(obs)
    bindings, result = assign_round(observations, evidence, 18)
    assert result['optimal']
    assert bindings == {f'{i}-{j}': 'ab'[j] for i in range(3) for j in range(2)}


def test_native_sampling_stays_on_requested_clock_at_50hz():
    native = {t: (dict(video_ms=t), 0) for t in range(0, 2000, 20)}
    sampled = list(upstream.sample_times(native, 15))
    assert len(sampled) == 30
    assert all(0 <= t - i * 1000 / 15 < 20 for i, t in enumerate(sampled))


def test_clear_single_frame_survives_abstaining_pool_but_dead_slot_cannot_return():
    obs = [dict(video_ms=0., round_uid='r', segment_id=0, roi_px=[0, 0, 100, 100],
                view_valid=True, detections=[dict(detection_id='clear', center_px=[10., 10.]),
                                             dict(detection_id='dead', center_px=[60., 60.])])]
    evidence = dict(clear=dict(scores={'p': .6, 'q': .59}, weight=.9, segment=0, direct_uid='p'),
                    dead=dict(scores={}, weight=.9, segment=0, direct_uid='q'))
    named, _ = assign_round(obs, evidence, 18)
    assert named == {'clear': 'p'}


@pytest.mark.parametrize(('roster_agent', 'model_label'),
                         [('kay/o', 'kayo'), ('Hush', 'hush'), ('遐思', 'hush')])
def test_round_entry_replaces_old_positions_and_keeps_life_and_cuts(tmp_path, monkeypatch, roster_agent, model_label):
    roster = [dict(player_uid='p', team_uid='team', agent=roster_agent)]
    video = tmp_path / 'video'
    video.write_bytes(b'test')
    frames = [dict(round_uid='r', video_ms=i * 67., view_valid=i != 2, validity={'cut': i == 2},
                   players=[dict(player_uid='p', position=[99, 99], life_segment_id='life1',
                                 life_state='dead' if i >= 5 else 'unknown', observation_ids=['old'])])
              for i in range(7)]
    frames[5]['players'][0]['life_observed_at_ms'] = frames[5]['video_ms']
    bundle = dict(map_uid='m', roster=roster, frames=frames, observations=['old'],
                  provenance=dict(media_sha256=upstream.file_sha256(video)))
    source = dict(roster=roster, media_path=str(video), crop_margin=1.1, measurement_id='test',
                  registration=dict(rect=[0, 0, 40, 40], homography=np.eye(3).tolist()),
                  avatar_diameter_px=16)
    mapping = dict(round_uid='r', intervals=[])
    models = dict(detector=dict(weights='center.pt'), checkpoint='portrait.pt', checkpoint_sha256='a',
                  team_color_checkpoint='color.pt', team_color_checkpoint_sha256='b')
    files = []
    for name, value in [('timeline', bundle), ('config', dict(sources={'m': source})),
                        ('mapping', mapping), ('models', models)]:
        path = tmp_path / name
        if name == 'models':
            value['detector']['model_sha256'] = 'c'
        path.write_text(json.dumps(value))
        files.append(path)
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    monkeypatch.setattr(upstream, '_crops_at', lambda path, rect, times: ((t, image) for t in sorted(times)))
    monkeypatch.setattr(upstream, '_load_detector', lambda *_: None)
    monkeypatch.setattr(upstream, 'detect_batch', lambda model, batch, device:
                        [[(np.array([20., 20.]), 1.)] for _ in batch])
    # Use five declared slots. Each side's five-way normalization matters even if
    # only one player has visible evidence in this synthetic scene.
    for i in range(4):
        uid = f'other{i}'
        roster.append(dict(player_uid=uid, team_uid='team', agent=uid))
        for frame in frames:
            frame['players'].append(dict(player_uid=uid, life_segment_id='l', life_state='unknown'))
    files[0].write_text(json.dumps(bundle))
    files[1].write_text(json.dumps(dict(sources={'m': source})))
    portrait = SimpleNamespace(classes=(model_label, 'non_player'), metadata={'missing_target_agents': []},
        predict_batch=lambda batch: [dict(identity_probabilities={model_label: .99}) for _ in batch])
    monkeypatch.setattr(upstream, 'CompactIdentity', lambda *_: portrait)
    monkeypatch.setattr(upstream, 'TeamColor', lambda *args: SimpleNamespace(
        predict_batch=lambda batch: [dict(color='red', probabilities={'red': .99, 'teal': .01}) for _ in batch]))
    output = tmp_path / 'result'
    upstream.run(*files, output)
    raw = json.loads((output / 'raw.json').read_bytes())
    assert raw['frames'][5]['players'][0]['life_observed_at_ms'] == frames[5]['video_ms']
    assert len(raw['frames']) == 7
    assert [f['players'][0]['position'] for f in raw['frames']] == [
        [20., 20.], [20., 20.], None, [20., 20.], [20., 20.], None, None]
    assert raw['frames'][0]['players'][0]['conditional_alive']
    assert raw['observations'][2]['detections'] == []
    # The same portrait at a padded edge retains its unattenuated identity mass.
    monkeypatch.setattr(upstream, 'detect_batch', lambda model, batch, device:
                        [[(np.array([1., 1.]), .8)] for _ in batch])
    edge_output = tmp_path / 'edge-result'
    upstream.run(*files, edge_output, evidence_only=True)
    edge = json.loads((edge_output / 'raw.json').read_bytes())['observations'][0]['detections'][0]
    assert edge['visual_identity_scores']['p'] == pytest.approx(.99)
    assert edge['identity_scores']['p'] == pytest.approx(.99 * .25)
    assert edge['quality_weight'] == pytest.approx(.8 * .25)

    # Compare with the exact compact handoff used by video recovery. Even a
    # numeric PTS key and an alias into the original roster must round-trip.
    source['map_id'] = 'm'
    bundle['spike_carrier_samples'] = {101.125: {'position': (1, 2)}}
    snapshots = (bundle, {'sources': {'m': source}}, mapping)
    before = json.dumps(snapshots)
    for path, obj in zip(files[:3], snapshots, strict=True):
        path.write_text(json.dumps(obj, separators=(',', ':'), allow_nan=False), encoding='utf-8')
    disk = tmp_path / 'file-backed'
    upstream.run(*files, disk, evidence_only=True)
    memory = upstream.detect_bundle(bundle, source, mapping, files[3])
    assert memory['spike_carrier_samples'] == {'101.125': {'position': [1, 2]}}
    assert json.dumps(memory, separators=(',', ':')).encode() == (disk / 'raw.json').read_bytes()
    memory['roster'][0]['agent'] = 'changed'
    assert json.dumps(snapshots) == before

    assert all('old' not in p.get('observation_ids', []) for f in raw['frames'] for p in f['players'])
    with pytest.raises(FileExistsError):
        upstream.run(*files, output)
    if model_label == 'hush':
        for classes, missing in [(('jett', 'non_player'), []), (('hush', 'non_player'), ['hush'])]:
            portrait.classes, portrait.metadata['missing_target_agents'] = classes, missing
            with pytest.raises(ValueError, match='no trained Hush class'):
                upstream.run(*files, tmp_path / 'unsupported')
            assert not (tmp_path / 'unsupported').exists()


def test_pooled_objective_is_additive_and_confidence_is_absolute():
    from src.vod_enrichment.trajectory_upstream_assignment import pooled_fragments
    observations, evidence = [], {}
    for i in range(6):
        key = str(i)
        observations.append(dict(video_ms=i*66., round_uid='r', segment_id=0, view_valid=True,
            roi_px=[0,0,100,100], detections=[dict(detection_id=key,center_px=[20,20])]))
        evidence[key]=dict(scores={'p':2.}, weight=.8, segment=0, direct_uid='p')
    def utility(seq):
        return sum(f['candidates']['p'] for f in pooled_fragments(seq, evidence, 18))
    assert utility(observations) == pytest.approx(utility(observations[:3])+utility(observations[3:]))
    evidence['0']['weight']=.2
    assert not pooled_fragments(observations[:1],evidence,18)


def test_impossible_successive_singletons_require_relocation_evidence():
    obs, ev = [], {}
    for i, x in enumerate((10,90)):
        key = str(i)
        obs.append(dict(video_ms=i*67., round_uid='r',segment_id=0,view_valid=True,roi_px=[0,0,100,100],
            detections=[dict(detection_id=key,center_px=[x,10],center_plot=[x,10])]))
        ev[key]=dict(scores={'p':2.}, weight=1.,segment=0,direct_uid='p')
    assert len(assign_round(obs,ev,18)[0])==1
    assert len(assign_round(obs,ev,18,[dict(player_uid='p',video_ms=33,evidence_id='cast',verified=True,round_uid='r')])[0])==2


@pytest.mark.parametrize('invalid', (float('inf'), float('-inf'), float('nan')))
def test_in_memory_rejects_non_json_coordinates_before_inference(invalid):
    with pytest.raises(ValueError, match='Out of range'):
        upstream.detect_bundle({'frames': [{'video_ms': invalid}]}, {}, {}, 'missing.json')
