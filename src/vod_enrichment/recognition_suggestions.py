"""Conservative appearance checks and review-boundary proposals, not life truth."""
import cv2
import numpy as np


def appearance_feature(rgb):
    pixels=cv2.resize(rgb,(32,32)).astype(np.float32).reshape(-1)
    pixels-=pixels.mean()
    norm=float(np.linalg.norm(pixels))
    return pixels/norm if norm>1e-8 else pixels*0


def build_sova_bank(rows):
    from .recognition_review import sha,check_source
    templates=[]
    for row in rows:
        if not (row.get('map_id')=='134-m1' and row.get('split')=='train' and
                row.get('verified') is True and row.get('reviewer_type')=='human' and
                row.get('is_player') is True and row.get('agent_readable') is True and row.get('agent')=='sova'):
            continue
        check_source(row['map_id'],row['split'],row['round_num'])
        path=row['rgb_texture_path']
        if sha(path)!=row['rgb_texture_sha256']:raise ValueError('Template pixels changed')
        rgb=cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB)
        templates.append(dict(sample_id=row['sample_id'],event_block=row['event_block'],
            image_sha256=sha(path),vector=appearance_feature(rgb).tolist()))
    blocks={r['event_block'] for r in templates}
    if len(blocks)<5:raise ValueError('Appearance guard requires at least five training event blocks')
    vectors=np.array([t['vector'] for t in templates],dtype=np.float32)
    scores=[max(float(vectors[i]@vectors[j]) for j in range(len(templates))
                if templates[i]['event_block']!=templates[j]['event_block']) for i in range(len(templates))]
    # Provisional assistance threshold from grouped training similarities only.
    # This is not a calibrated nine-class recognition operating point.
    threshold=float(np.percentile(scores,10))*.9
    return dict(version='sova-appearance-guard-1',agent='sova',templates=templates,
        training_blocks=len(blocks),threshold=threshold,grouped_training_scores=scores,
        threshold_policy='0.9 * training leave-event-block-out similarity tenth percentile',
        calibrated=False,purpose='annotation_assistance_only')


def check_hint(texture_rgb,hint,bank):
    if hint!=bank['agent']:
        return dict(accepted=False,reason='no_visual_support_for_hint',score=None,agent=None)
    vector=appearance_feature(texture_rgb)
    score=max(float(vector@np.asarray(t['vector'],dtype=np.float32)) for t in bank['templates'])
    accepted=score>=bank['threshold']
    return dict(accepted=accepted,score=score,threshold=bank['threshold'],
        reason='training_appearance_support' if accepted else 'appearance_conflicts_with_sampling_hint',
        agent=hint if accepted else None,calibrated=False)


def propose_boundary(records):
    """Keep the first clear-dead observation separate from a possible transition onset."""
    dead=next((r for r in records if r['state']=='dead'),None)
    if dead is None:return None
    alive=[r for r in records if r['state']=='alive' and r['video_ms']<dead['video_ms']]
    if not alive:return None  # A cold start has no observed alive/dead boundary.
    last=alive[-1]
    between=[r for r in records if last['video_ms']<r['video_ms']<=dead['video_ms']]
    return dict(last_clear_alive_ms=last['video_ms'],first_clear_dead_ms=dead['video_ms'],
        transition_candidate_ms=between[0]['video_ms'],
        transition_candidate_state=between[0]['state'],
        review_pts=[r['video_ms'] for r in between],
        reason='Unknown frames may contain transition; candidate is not a confirmed death label')
