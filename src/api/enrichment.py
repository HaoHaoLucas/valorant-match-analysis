from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Query
from fastapi.responses import FileResponse

from src.vod_enrichment import store, review_queue, references, smoke_timing, omen_provisional_timing, omen_instances, omen_locations
from src.vod_enrichment.replay import context
from src.vod_enrichment import smoke_locations
from src.vod_enrichment.schema import Correction, ReferenceAssignment, ReferenceSubmission

router = APIRouter()


def _validate_cast(record: dict, ctx: dict) -> None:
    cast_rows = ctx.get('ability_casts') or ctx.get('casts', [])
    if 'position_basis' in record:
        known = {c['id']: c for c in cast_rows}
        association = record['association']
        ids = association['candidate_cast_ids']
        if any(cid not in known or known[cid]['ability_id'] not in record['compatible_ability_ids'] for cid in ids):
            raise ValueError('Smoke position candidate contradicts this round casts')
        if association['status'] in {'inferred', 'reviewed'}:
            identities = {(known[cid]['player_id'], known[cid]['ability_id']) for cid in ids}
            if len(identities) != 1:
                raise ValueError('Resolved position needs one consistent player and ability')
    player = next((p for p in ctx['players'] if p['player_id'] == record.get('player_id')), None)
    ability = record.get('ability_id')
    if record.get('agent') is not None and player and record['agent'] != player.get('agent'):
        raise ValueError('Observation agent contradicts the locked map roster')
    if ability and player and 'ability_agents' in ctx:
        if player.get('agent') not in ctx['ability_agents'].get(ability, []):
            raise ValueError('Ability contradicts the player agent in the RIB map roster')
    for candidate in (record.get('attribution') or {}).get('candidates', []):
        actual = next((c for c in cast_rows if c['id'] == candidate['cast_id']), None)
        if actual is None or any(candidate[k] != actual[k] for k in ('player_id', 'ability_id')):
            raise ValueError('Attribution candidate contradicts this round RIB cast')
    for spatial in record.get('visual_spatial', []):
        association = spatial['association']
        candidates = association.get('candidate_cast_ids', [])
        known = {c['id']: c for c in cast_rows}
        if any(cid not in known for cid in candidates):
            raise ValueError('Visual spatial candidate is not a RIB cast in this round')
        if association['status'] in {'inferred', 'reviewed'}:
            if not candidates or record.get('cast_id') not in candidates:
                raise ValueError('Resolved spatial association must include its source cast')
            if any(known[cid]['player_id'] != record.get('player_id') or known[cid]['ability_id'] != ability for cid in candidates):
                raise ValueError('Resolved spatial association has conflicting identities')
    cast_id = record.get("cast_id")
    if cast_id is None:
        return
    cast = next((c for c in cast_rows if c["id"] == cast_id), None)
    if cast is None:
        raise ValueError("Associated RIB cast does not belong to this round")
    for key in ("player_id", "ability_id"):
        if record.get(key) is not None and record[key] != cast[key]:
            raise ValueError(f"Associated RIB cast contradicts {key}")
    if cast.get('category') is not None and record.get('category') is not None and record['category'] != cast['category']:
        raise ValueError("Associated RIB cast contradicts category")


def _payload(map_id: str, round_num: int) -> dict:
    ctx = context(map_id, round_num)
    data, history = store.load(map_id, round_num)
    base = data or {"generation": "absent", "ultimate_timeline": [], "utility_instances": [], "ability_observations": [],
                    "coverage": {}, "source": {}, "alignment": [], "coordinate_space": "plot_percent"}
    known = {p["player_id"] for p in ctx["players"]}
    for item in [*base["ultimate_timeline"], *base["utility_instances"], *base.get("ability_observations", []), *base.get('smoke_position_candidates', []), *base.get('smoke_positions', [])]:
        if item.get("player_id") is not None and item["player_id"] not in known:
            raise ValueError("Observation player is not in this map's roster")
        _validate_cast(item, ctx)
    payload = ctx | base | {"map_id": map_id, "round_num": round_num,
        "status": "available" if data else "absent", "revision": len(history), "history": history}
    payload['smoke_timing'] = smoke_timing.for_payload(payload, root=store.ROOT)
    payload['provisional_omen_timing'] = omen_provisional_timing.for_payload(payload, root=store.ROOT)
    payload['omen_smokes_candidate'] = omen_instances.candidate_for_payload(payload, root=store.ROOT)
    payload['omen_smokes'] = omen_instances.for_payload(payload, root=store.ROOT, candidate=payload['omen_smokes_candidate'])
    payload['omen_locations'] = omen_locations.for_payload(payload, root=store.ROOT)
    payload['smoke_locations'], payload['smoke_casts'] = smoke_locations.derive(payload)
    if payload['omen_smokes'].get('selection_mode')=='cast_anchored_accepted':
        payload['omen_smokes_legacy']=omen_instances.derive(payload,
            omen_instances.read_current(store.ROOT/'configs'/f'{map_id}.json'),omen_instances.parameters(map_id,store.ROOT))
    # Preserve the legacy wire shape while retiring per-instance marker-speed
    # predictions. Generic smoke timing carries reviewed mechanism estimates.
    payload['omen_arrivals'] = {'version': smoke_timing.VERSION, 'status': 'superseded', 'records': []}
    return payload


@router.get("/api/maps/{map_id}/rounds/{round_num}/enrichment")
def get_enrichment(map_id: str, round_num: int):
    try:
        return _payload(map_id, round_num)
    except store.ConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(422, f"补充数据不可用：{exc}") from exc


@router.post("/api/maps/{map_id}/rounds/{round_num}/enrichment/corrections")
def correct_enrichment(map_id: str, round_num: int, correction: Correction | ReferenceSubmission | ReferenceAssignment, request: Request):
    # Local review surface. Reject cross-site writes even if a browser can reach localhost.
    origin = request.headers.get("origin")
    if origin and origin not in {"http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:5174", "http://127.0.0.1:5174"}:
        raise HTTPException(403, "不允许此来源写入复核结果")
    try:
        ctx = context(map_id, round_num)
        if isinstance(correction, ReferenceAssignment):
            return references.assign_source(map_id, round_num, correction, root=store.ROOT)
        if isinstance(correction, Correction):
            for evidence in correction.evidence:
                store.asset_path(evidence.asset_id)
        record = correction.record.model_dump(mode='json') if isinstance(correction, ReferenceSubmission) else correction.record
        if record:
            pid = record.get("player_id")
            if pid is not None and pid not in {p["player_id"] for p in ctx["players"]}:
                raise ValueError("Player does not belong to this map")
            _validate_cast(record, ctx)
            # Validate all evidence before committing the journal.
            for ev in record.get("evidence", []):
                store.asset_path(ev["asset_id"])
            for ev in (record.get('attribution') or {}).get('evidence', []):
                store.asset_path(ev['asset_id'])
            for frame in record.get("geometry_frames", []):
                store.asset_path(frame["evidence"]["asset_id"])
            for event in record.get('lifecycle_events', []):
                for ev in event.get('evidence', []):
                    store.asset_path(ev['asset_id'])
            for spatial in record.get('visual_spatial', []):
                for ev in spatial.get('evidence', []):
                    store.asset_path(ev['asset_id'])
        if isinstance(correction, ReferenceSubmission):
            return references.append(map_id, round_num, correction, root=store.ROOT)
        store.append_correction(map_id, round_num, correction)
        return _payload(map_id, round_num)
    except store.ConflictError as exc:
        raise HTTPException(409, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get('/api/enrichment/review-queue')
def get_review_queue(map_id: str | None = None, status: str = 'pending',
                     offset: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=100)):
    try:
        return review_queue.query(map_id=map_id, status=status, offset=offset, limit=limit, root=store.ROOT)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get('/api/maps/{map_id}/rounds/{round_num}/enrichment/references')
def get_references(map_id: str, round_num: int, include_predictions: bool = False, reference_id: str | None = None):
    try:
        ctx = context(map_id, round_num)
        packets = references.packets(map_id, round_num, root=store.ROOT)
        tasks = references.source_tasks(map_id, round_num, root=store.ROOT)
        slots = references.detail_reference_slots(map_id, round_num, root=store.ROOT)
        gate = references.prediction_gate(map_id, round_num, packets, tasks=tasks, slots=slots, root=store.ROOT)
        if reference_id is not None:
            packets = [packet for packet in packets if packet['source']['reference_id'] == reference_id]
            if not packets:
                raise FileNotFoundError('Unknown reference')
        # RIB roster/casts and map coordinates are source observations. Do not send
        # utility predictions, candidate IDs, model geometry or review history.
        source_context = {key: ctx[key] for key in ('map_id', 'round_num', 'map_name', 'players', 'casts',
                          'geometry', 'ability_agents', 'action_end_ms', 'attacker_team',
                          'bounds', 'coordinate_space', 'coordinate_version', 'action_range_ms') if key in ctx}
        result = {'items': packets, 'source_tasks': tasks, 'detail_reference_slots': slots,
                  'context': source_context, 'blind': not include_predictions, 'submission_progress': gate}
        assignment = references.assignment_state(root=store.ROOT)
        result['assignment_revision'] = assignment['revision']
        result['manifest_digest'] = assignment['manifest_digest']
        if include_predictions:
            if not gate['predictions_allowed']:
                raise HTTPException(409, '请先完成本回合固定参考及未分配样本，再查看预测')
            data, _ = store.load(map_id, round_num)
            result['predictions'] = (data or {}).get('utility_instances', [])
        return result
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/api/enrichment/assets/{asset_id}")
def evidence_asset(asset_id: str):
    try:
        return FileResponse(store.asset_path(asset_id))
    except FileNotFoundError as exc:
        raise HTTPException(404, "证据素材未缓存") from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, "无效的证据素材") from exc
