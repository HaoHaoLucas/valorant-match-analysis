"""Paired baseline/recovery on completed, frozen native tracking rounds."""
from __future__ import annotations

import argparse
import bisect
import math
from collections import defaultdict
from pathlib import Path

from .trajectory_compact_association import (
    read, write, file_sha256, anonymize_candidates, apply_native_barriers,
    declared_invalid_spans, cut_graph_edges, grounded_tracking, direct_anchor_bundle,
    states_with_identity,
)
from .trajectory_association_graph import build_graph, solve_graph, materialize_tracking
from .trajectory_reconstruction_solver import reconstruct_bundle
from .trajectory_occlusion_recovery import recover_reconstruction, display_occlusion_reconstruction
from .trajectory_occlusion_evaluate import compare_occlusion_reconstruction


def flatten_native_validity(rows):
    """Adapt layered sidecar flags back to the solver's native-scan contract."""
    return [dict(row.get('validity', {}), **{k:v for k,v in row.items() if k != 'validity'}) for row in rows]


def constrain_current_identities(candidates, anchors, *, classifications=None, policy=None):
    """Corroborated, conflict-free query identity initializes its short track.

    Exact fresh claims still split contradictions. Multiple observed identities
    on a query are never reduced to a majority winner. Old seed UIDs are absent.
    """
    claims = defaultdict(set)
    tracks = defaultdict(list)
    candidates_by_id = {c['candidate_id']: c for c in candidates}
    for anchor in anchors:
        claims[anchor['candidate_id']].add(anchor['player_uid'])
        candidate = candidates_by_id.get(anchor['candidate_id'])
        if candidate:
            tracks[candidate['round_uid'], candidate['track_id']].append(anchor)
    initialized = {}
    for track, evidence in tracks.items():
        uids = {a['player_uid'] for a in evidence}
        if len(uids) != 1 or not classifications or not policy:
            continue
        bins, hashes = set(), set()
        for eid in sorted({a['evidence_id'] for a in evidence}):
            raw = classifications.get(eid, {})
            t, pixel_hash = raw.get('video_ms'), raw.get('native_pixel_sha256')
            if isinstance(t, (int, float)) and pixel_hash:
                time_bin = math.floor(t/policy['time_bin_ms'])
                if time_bin not in bins and pixel_hash not in hashes:
                    bins.add(time_bin); hashes.add(pixel_hash)
        if len(bins) >= policy['min_support_bins'] and len(hashes) >= policy['min_distinct_crop_hashes']:
            initialized[track] = next(iter(uids))
    for candidate in candidates:
        # This field is derived here, never inherited from a caller's old hints.
        candidate.pop('allowed_player_uids', None)
        uid = initialized.get((candidate['round_uid'], candidate.get('track_id')))
        if uid:
            candidate['allowed_player_uids'] = [uid]
        if candidate['candidate_id'] in claims:
            candidate['allowed_player_uids'] = sorted(claims[candidate['candidate_id']])
    return dict(corroborated_query_tracks=len(initialized),
                conflicting_query_tracks=sum(len({a['player_uid'] for a in rows}) > 1 for rows in tracks.values()))


def frozen_clear_tracks(bundle, classifications, direct, roster, policy, *, diameter_px=18.):
    """Model-derived motion calibration from isolated, clear direct detections.

    The caller must freeze these inputs. No human reference or reconstructed
    position is used; each emitted track has at least three consecutive samples.
    """
    filtered, _ = direct_anchor_bundle(states_with_identity(bundle, direct), direct,
                                       classifications, roster, policy)
    observations = {(o['round_uid'], o['video_ms']): o for o in bundle['observations']}
    active, tracks = {}, []
    def finish(key):
        samples = active.pop(key, [])
        if len(samples) >= 3:
            tracks.append(dict(track_id=f'{key[0]}:{key[1]}:{samples[0]["video_ms"]}',
                player_uid=key[1], frozen=True, evidence_id=samples[0]['evidence_id'], samples=samples,
                human_gold=False, calibration_scope='isolated_current_raw_identity'))
    for state in sorted(filtered['states'], key=lambda s: s['video_ms']):
        obs = observations[state['round_uid'], state['video_ms']]
        detections = {d['detection_id']: d for d in obs['detections']}
        for player in state['players']:
            key = state['round_uid'], player['player_uid']
            ids = player.get('detection_ids', [])
            det = detections.get(ids[0]) if len(ids) == 1 else None
            isolated = (det is not None and obs['view_valid'] is True and player['life_state'] == 'alive'
                and all(math.dist(det['center_px'], other['center_px']) >= diameter_px
                        for other in detections.values() if other['detection_id'] != det['detection_id']))
            if not isolated:
                finish(key); continue
            if key in active and (state['video_ms']-active[key][-1]['video_ms'] > 250
                                  or state['video_ms'] <= active[key][-1]['video_ms']):
                finish(key)
            active.setdefault(key, []).append(dict(round_uid=state['round_uid'], video_ms=state['video_ms'],
                position=det['center_plot'], evidence_id=det['detection_id']))
    for key in list(active):
        finish(key)
    return tracks


def current_machine_anchors(bundle, candidates, *, radius=2., separation=.5):
    """Map each anonymous sample to a uniquely nearby clear current identity.

    Independent directions may observe the same detector resource. They can
    receive the same evidence ID; this is never counted as independent support.
    Competing different-UID detections within the separation margin abstain.
    """
    observations = {(o['round_uid'], o['video_ms']): o for o in bundle['observations'] if o['view_valid']}
    direct = defaultdict(list)
    for state in bundle['states']:
        obs = observations.get((state['round_uid'], state['video_ms']))
        if not obs:
            continue
        detections = {d['detection_id']: d for d in obs['detections']}
        for player in state['players']:
            for did in player.get('detection_ids', []):
                if did in detections:
                    direct[state['round_uid'], state['video_ms']].append((player['player_uid'], did, detections[did]['center_plot']))
    times = defaultdict(list)
    for rid, t in direct:
        times[rid].append(t)
    for rid in times:
        times[rid].sort()
    anchors = []
    for c in candidates:
        if not c.get('usable_for_position', True):
            continue
        ts = times[c['round_uid']]
        i = bisect.bisect_left(ts, c['video_ms']-.001)
        if i >= len(ts) or abs(ts[i]-c['video_ms']) > .001:
            continue
        rows = direct[c['round_uid'], ts[i]]
        ranked = sorted((math.dist(c['position'], p), uid, did) for uid, did, p in rows)
        if not ranked or ranked[0][0] > radius:
            continue
        distance, uid, did = ranked[0]
        if any(u != uid and d-distance < separation for d, u, _ in ranked[1:]):
            continue
        anchors.append(dict(source='machine_observation', evidence_id=did, player_uid=uid,
            round_uid=c['round_uid'], video_ms=ts[i], native_video_ms=c['video_ms'],
            native_mapping_delta_ms=c['video_ms']-ts[i], candidate_id=c['candidate_id'],
            position=c['position'], human_confirmed=False))
    return anchors


def run_round(bundle, source, cfg, classifications, direct, raw, validity, *, key, time_limit=30., clear_tracks=(), anchor_refinement=False):
    validity = flatten_native_validity(validity)
    anonymous = anonymize_candidates(raw)
    barriers = apply_native_barriers(anonymous, [*validity, *bundle['observations']],
                                     invalid_spans=declared_invalid_spans(bundle))
    eligible = [r for r in anonymous if r.get('usable_for_position', True)
                and all(math.isfinite(v) and 0 <= v <= 100 for v in r['position'])]
    anchor_source, anchor_filter = direct_anchor_bundle(states_with_identity(bundle, direct), direct,
                                                       classifications, source['roster'], cfg['identity_policy'])
    anchors = current_machine_anchors(anchor_source, eligible)
    query_identity = constrain_current_identities(eligible, anchors,
        classifications=classifications, policy=cfg['identity_policy'])
    graph = build_graph(eligible, source['roster'], anchors=anchors, respect_allowed_uids=True)
    removed = cut_graph_edges(graph, barriers)
    solved = solve_graph(graph, top_k=1, time_limit_s=time_limit)
    if solved['solutions']:
        materialized, changes = materialize_tracking(graph, solved['solutions'][0])
        grounded, rejected = grounded_tracking(materialized, anchors)
    else:
        grounded, rejected, changes = [], [], []
    support_cache = {}
    corroborated = []
    for row in grounded:
        ids = tuple(row.get('provenance', {}).get('identity_machine_evidence_ids', []))
        cache_key = row['player_uid'], ids
        if cache_key not in support_cache:
            bins, hashes = set(), set()
            for eid in ids:
                raw_identity = classifications.get(eid, {})
                pixel_hash = raw_identity.get('native_pixel_sha256')
                t = raw_identity.get('video_ms')
                if pixel_hash and isinstance(t, (int, float)):
                    time_bin = math.floor(t/cfg['identity_policy']['time_bin_ms'])
                    if time_bin not in bins and pixel_hash not in hashes:
                        bins.add(time_bin); hashes.add(pixel_hash)
            support_cache[cache_key] = (len(bins) >= cfg['identity_policy']['min_support_bins']
                and len(hashes) >= cfg['identity_policy']['min_distinct_crop_hashes'])
        if support_cache[cache_key]:
            corroborated.append(row)
        else:
            rejected.append(dict(candidate_id=row['candidate_id'], reason='insufficient_distinct_current_identity_support'))
    grounded = corroborated
    baseline = reconstruct_bundle(bundle,
        timeline_pts_ms=[dict(round_uid=r['round_uid'], video_ms=r['video_ms']) for r in validity],
        tracking_candidates=grounded, config=dict(run_id='occlusion-paired-baseline',
            map_uid=key.split(':')[0], roster=source['roster'], schema_version='trajectory-reconstruction-2',
            frame_validity=validity, initialization_anchors=[], association_backend='cp_sat'))
    candidate = reconstruct_bundle(anchor_source,
        timeline_pts_ms=[dict(round_uid=r['round_uid'], video_ms=r['video_ms']) for r in validity],
        tracking_candidates=grounded, config=dict(run_id='occlusion-current-direct-candidate',
            map_uid=key.split(':')[0], roster=source['roster'], schema_version='trajectory-reconstruction-2',
            frame_validity=validity, initialization_anchors=[], association_backend='cp_sat'))
    recovered, audit = recover_reconstruction(candidate, bundle, classifications, direct, source['roster'],
        native_samples=anonymous, policy=cfg['identity_policy'], clear_tracks=clear_tracks)
    if anchor_refinement:
        from .trajectory_occlusion_anchors import refine_overlap_anchors
        recovered, anchor_audit = refine_overlap_anchors(recovered, bundle, classifications, direct,
            audit['groups'], registration=source['registration'], native_samples=anonymous,
            policy=cfg['identity_policy'], avatar_diameter_px=source.get('avatar_diameter_px', 18.))
        audit['center_anchor_refinement'] = anchor_audit
    # Solvers return a feasible machine path, not evidence of unique identity.
    # Actual shared membership comes from independent raw entry/exit evidence.
    graph_audit = dict(nodes=len(graph['nodes']), edges=len(graph['edges']),
        query_identity=query_identity,
        anchors=len(anchors), anchor_filter=anchor_filter, removed_barrier_edges=len(removed),
        solutions=[{k:v for k,v in s.items() if k not in ('assignments', 'selected_edges')} for s in solved['solutions']],
        grounded_rows=len(grounded), rejected_rows=len(rejected), identity_changes=len(changes),
        unique_identity_proven=False, group_membership_source='fresh_raw_entry_exit_only')
    return baseline, recovered, audit, graph_audit


def run(args):
    predictions, cfg = read(args.predictions), read(args.config)
    frozen = read(Path(args.predictions).parent/'frozen.json')
    if frozen['predictions_sha256'] != file_sha256(args.predictions):
        raise ValueError('Predictions do not match frozen receipt')
    manifest = read(Path(args.native_root)/'manifest.json')
    if manifest['identity']['predictions_sha256'] != file_sha256(args.predictions) or manifest['identity']['config_sha256'] != file_sha256(args.config):
        raise ValueError('Native evidence belongs to different frozen inputs')
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    summary = read(out/'summary.json') if (out/'summary.json').exists() else dict(rounds={}, default_policy_switched=False)
    code = {name: file_sha256(Path(__file__).with_name(name)) for name in (
        'trajectory_occlusion_batch.py', 'trajectory_occlusion_recovery.py', 'trajectory_occlusion_groups.py',
        'trajectory_gap_recovery.py', 'trajectory_compact_identity.py', 'trajectory_compact_association.py',
        'trajectory_association_graph.py', 'trajectory_reconstruction_solver.py',
        'trajectory_reconstruction_schema.py', 'trajectory_reconstruction_review.py', 'trajectory_occlusion_evaluate.py',
        'trajectory_occlusion_anchors.py')}
    classification_inputs, calibration_tracks = {}, {}
    for candidate_key, candidate_bundle in predictions.items():
        candidate_mid, candidate_rid, _ = candidate_key.split(':')
        candidate_cls = Path(args.predictions).parent/candidate_mid/candidate_rid/'classification.json'
        candidate_direct = candidate_cls.with_name('direct-bindings.json')
        classification_inputs[candidate_key] = dict(classifications=file_sha256(candidate_cls),
                                                     direct=file_sha256(candidate_direct))
        candidate_source = cfg['sources'][candidate_mid]
        calibration_tracks[candidate_key] = frozen_clear_tracks(candidate_bundle, read(candidate_cls),
            read(candidate_direct), candidate_source['roster'], cfg['identity_policy'],
            diameter_px=candidate_source.get('avatar_diameter_px', 18.))
    identity = dict(native_run_hash=manifest['run_hash'], source_code_sha256=code,
                    predictions_sha256=file_sha256(args.predictions), config_sha256=file_sha256(args.config),
                    classifications_sha256=classification_inputs,
                    references_sha256=file_sha256(args.references) if args.references else None,
                    time_limit_s=args.time_limit, anchor_refinement=getattr(args, 'anchor_refinement', False))
    if summary.get('identity') and summary['identity'] != identity:
        raise ValueError('Recovery code or inputs changed; use a new output directory')
    summary['identity'] = identity
    write(out/'summary.json', summary)
    references = read(args.references) if args.references else []
    for key, native in manifest['rounds'].items():
        if args.bundle and key not in args.bundle:
            continue
        if native['status'] != 'completed_native_bidirectional_segments':
            continue
        mid, rid, _ = key.split(':'); directory = out/mid/rid
        if (directory/'report.json').exists():
            completed = read(directory/'report.json')
            if any(file_sha256(directory/name) != digest for name, digest in completed['artifact_sha256'].items()):
                raise ValueError('Completed recovery artifact changed')
            summary['rounds'][key] = completed
            continue
        path = Path(native['candidates_path'])
        if file_sha256(path) != native['tracking_sha256']:
            raise ValueError('Native tracking changed')
        cls_path = Path(args.predictions).parent/mid/rid/'classification.json'
        direct_path = cls_path.with_name('direct-bindings.json')
        source = cfg['sources'][mid]
        baseline, recovered, audit, graph = run_round(predictions[key], source, cfg, read(cls_path),
            read(direct_path), read(path)[key], read(native['native_validity_path']), key=key, time_limit=args.time_limit,
            clear_tracks=[track for other_key, tracks in calibration_tracks.items()
                          if other_key != key and other_key.split(':')[0] == mid for track in tracks],
            anchor_refinement=getattr(args, 'anchor_refinement', False))
        write(directory/'baseline.json', baseline)
        write(directory/'reconstruction.json', recovered)
        write(directory/'group-audit.json', audit.pop('groups'))
        display = display_occlusion_reconstruction(recovered)
        write(directory/'display-reconstruction.json', display)
        from .trajectory_reconstruction_review import review
        review(display, directory/'review.html', video_src=source.get('media_path'),
               registration=source.get('registration'))
        comparison = compare_occlusion_reconstruction(baseline, recovered,
            [r for r in references if r['round_uid'] == rid])
        write(directory/'comparison.json', comparison)
        report = dict(key=key, graph=graph, recovery=audit, native_frames=len(recovered['frames']),
                      groups=len(recovered['groups']), revisions=len(recovered['revisions']),
                      accuracy_accepted=False, default_policy_switched=False,
                      original_labels_changed=False, development_only=True,
                      inputs=dict(predictions_sha256=file_sha256(args.predictions),
                                  tracking_sha256=native['tracking_sha256'],
                                  classifications_sha256=file_sha256(cls_path), direct_sha256=file_sha256(direct_path)))
        report['artifact_sha256'] = {name: file_sha256(directory/name) for name in
            ('baseline.json', 'reconstruction.json', 'group-audit.json', 'display-reconstruction.json', 'review.html', 'comparison.json')}
        write(directory/'report.json', report)
        summary['rounds'][key] = report
        write(out/'summary.json', summary)
        print(key, 'completed', report['native_frames'], 'frames', report['groups'], 'groups', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('predictions', 'config', 'native-root', 'output'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--bundle', action='append')
    parser.add_argument('--references')
    parser.add_argument('--time-limit', type=float, default=30.)
    parser.add_argument('--anchor-refinement', action='store_true', help='Experimental per-member visible-center constraints')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
