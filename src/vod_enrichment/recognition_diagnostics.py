"""Run video-only HUD baseline before joining human endpoint references."""
import argparse
from collections import Counter
from pathlib import Path
import cv2
from .recognition_review import read, sha
from . import store


def run(batch, imported, output):
    from .hud_full_reader import FullReader
    from .hud_full_state import LifeTracker
    from .valoscribe_backend import DEFAULT_CACHE, lock_data
    batch, output = Path(batch), Path(output)
    if output.exists():
        raise ValueError('Use a new diagnostic directory')
    original = read(batch/'review-manifest.json')
    reader = FullReader(DEFAULT_CACHE/lock_data()['commit'],
                        Path(__file__).with_name('hud_americas2026.json'), [], ocr=False)
    output.mkdir(parents=True)
    predictions = []
    # Inference sees original unlabeled inventory, never imported human decisions.
    for unit in original['samples']:
        if unit['task'] != 'hud_life':
            continue
        slot = unit['slot_id']
        side, number = slot.split('-')
        index = int(number)-1+(5 if side == 'right' else 0)
        tracker = LifeTracker()
        rows = []
        for frame in unit['timeline']:
            raw = reader.read(cv2.imread(str(batch/frame['context_path'])), frame['video_ms'])
            evidence = raw.get('slots', [])
            state = tracker.observe(slot, None, frame['video_ms'],
                evidence[index] if len(evidence)>index else {}, raw.get('layout') == 'active')
            rows.append(dict(video_ms=frame['video_ms'], life=state,
                             evidence=evidence[index] if len(evidence)>index else {}, layout=raw.get('layout')))
        predictions.append(dict(sample_id=unit['sample_id'], observations=rows))
        store.atomic_json(output/'predictions.json', predictions)
        print(unit['sample_id'], flush=True)
    references = read(Path(imported)/'human-manifest.json')
    by_id = {p['sample_id']:p for p in predictions}
    comparisons = []
    for ref in references['samples']:
        if ref['task'] != 'hud_life':
            continue
        targets = {ref['annotation_video_ms']:ref['life_state']}
        for key, value in [('last_alive_ms','alive'), ('first_dead_ms','dead')]:
            if ref.get(key) is not None:
                targets[ref[key]] = value
        for pts, truth in targets.items():
            pred = next(p for p in by_id[ref['sample_id']]['observations'] if p['video_ms']==pts)
            comparisons.append(dict(sample_id=ref['sample_id'], video_ms=pts,
                expected=truth, predicted=pred['life']['value'], reason=pred['life'].get('reason')))
    report = dict(purpose='training_development_diagnostic', independent_acceptance=False,
        identity_mode='reference slot only; no inferred player identity; isolates life rules',
        killfeed_assistance=False, ocr=False, comparisons=comparisons,
        confusion=dict(Counter(f'{r["expected"]}->{r["predicted"]}' for r in comparisons)),
        reference_sha256=sha(Path(imported)/'human-manifest.json'),
        limitations=['No OCR slot binding measurement', 'No dedicated calibrated card classifier',
                     'No 15fps boundary refinement', 'No agent classification comparison'])
    store.atomic_json(output/'report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('batch','imported','output'):
        parser.add_argument('--'+key, type=Path, required=True)
    print(run(**vars(parser.parse_args())))
