"""Diagnostic evaluation of a frozen compact bundle candidate, never acceptance.

Weak source labels measure agreement only; human training fit and development
observations are reported separately. No development macro score is computed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import html
import json
import os
from pathlib import Path

from .agent_identity_bundle_loader import AgentIdentityBundleDataset, file_sha256


def summarize(rows, predictions, classes):
    classes = list(classes)
    if not classes or len(set(classes)) != len(classes) or classes[-1] != 'non_player':
        raise ValueError('Invalid ordered class metadata')
    if len(predictions) != len(rows) or set(predictions) != {r['sample_id'] for r in rows}:
        raise ValueError('Predictions must match sample IDs exactly')
    for row in rows:
        p = predictions[row['sample_id']]
        if p['predicted_class'] not in classes:
            raise ValueError('Prediction outside model classes')
        if row['identity_mask'] and not 0 <= row['identity_target'] < len(classes):
            raise ValueError('Supervised identity outside class metadata')
        if row['identity_mask'] and row.get('agent') != classes[row['identity_target']] and not (
                row.get('is_player') is False and classes[row['identity_target']] == 'non_player'):
            raise ValueError('Class order disagrees with target label')
    selectors = {
        'weak_training_label_agreement': lambda r: r['split'] == 'train' and r['trust'] == 'public_weak',
        'assistant_weak_training_label_agreement': lambda r: r['split'] == 'train' and r['trust'] == 'assistant_weak',
        'human_training_diagnostic': lambda r: r['split'] == 'train' and r['trust'] == 'human' and r['pool'] == 'strong_train',
        'human_development_observation': lambda r: r['split'] == 'development' and r['trust'] == 'human',
        'negative_training_observation': lambda r: r['split'] == 'train' and r['pool'] == 'negative',
        'readability_training_observation': lambda r: r['split'] == 'train' and r['pool'] == 'readability',
    }
    result = {}
    for name, select in selectors.items():
        subset = [r for r in rows if select(r)]
        matrix = [[0 for _ in classes] for _ in classes]
        observed = Counter()
        readable_correct = readable_total = 0
        for r in subset:
            p = predictions[r['sample_id']]
            observed[p['predicted_class']] += 1
            if r['identity_mask']:
                matrix[r['identity_target']][classes.index(p['predicted_class'])] += 1
            if r['readability_mask']:
                readable_total += 1
                readable_correct += int((p['readability_probability'] >= .5) == bool(r['readability_target']))
        per_class = []
        for i, c in enumerate(classes):
            count, correct = sum(matrix[i]), matrix[i][i]
            per_class.append(dict(agent=c, count=count, correct=correct,
                                  accuracy=correct/count if count else None,
                                  confusions={classes[j]: n for j, n in enumerate(matrix[i]) if n and j != i}))
        total = sum(sum(r) for r in matrix)
        correct = sum(matrix[i][i] for i in range(len(classes)))
        result[name] = dict(rows=len(subset), identity_supervised=total, identity_correct=correct,
                           identity_agreement=correct/total if total else None,
                           per_class=per_class, confusion=matrix, predicted_counts=dict(observed),
                           readability_supervised=readable_total, readability_correct=readable_correct,
                           readability_accuracy=readable_correct/readable_total if readable_total else None,
                           readability_threshold=.5, threshold_calibrated=False)
    return dict(class_order=classes, sections=result, independent_benchmark=False,
                limitations=['Weak labels are source candidates, not human ground truth.',
                             'Training agreement does not measure generalization.',
                             'Human development observations have limited class/source coverage and cannot measure all-agent quality.',
                             'No macro development score, production acceptance or active-model change.'])


def gallery(root, rows, predictions, classes, out):
    cards = []
    for agent in classes:
        cards.append('<h2>'+html.escape(agent)+'</h2>')
        members = [r for r in rows if r.get('agent') == agent or
                   (agent == 'non_player' and r.get('is_player') is False)]
        selected = []
        for trust in ('human', 'public_weak', 'assistant_weak'):
            for matched in (False, True):
                candidates = [r for r in members if r['trust'] == trust and
                              (predictions[r['sample_id']]['predicted_class'] == agent) == matched]
                selected.extend(sorted(candidates, key=lambda r: r['sample_id'])[:3])
        for r in selected:
            p = predictions[r['sample_id']]
            label = ('Human reference' if r['trust'] == 'human' else 'Weak source label (unverified)')
            readable_note = 'supervised' if r['readability_mask'] else 'unsupervised; do not interpret'
            info = f"{label}: {agent}; prediction: {p['predicted_class']} ({p['confidence']:.3f}); readability {p['readability_probability']:.3f} ({readable_note}); {r['split']}; {r['sample_id']}"
            src = Path(os.path.relpath((root/r['native_crop_path']).resolve(), out)).as_posix()
            cards.append(f'<article><img src="{html.escape(src, quote=True)}"><p>{html.escape(info)}</p></article>')
        if not selected:
            cards.append('<p>No supervised examples.</p>')
    cards.append('<h2>Readability-only human training examples</h2><p>Identity is masked; raw top-1 predictions have no identity ground truth here.</p>')
    for r in rows:
        if r['readability_mask'] and not r['identity_mask']:
            p = predictions[r['sample_id']]
            src = Path(os.path.relpath((root/r['native_crop_path']).resolve(), out)).as_posix()
            info = f"Human readability target: {r['readability_target']}; probability: {p['readability_probability']:.6f}; identity masked, raw top-1: {p['predicted_class']}; {r['sample_id']}"
            cards.append(f'<article><img src="{html.escape(src, quote=True)}"><p>{html.escape(info)}</p></article>')
    intro = f"{sum(r['split']=='train' for r in rows)} training rows and {sum(r['split']=='development' for r in rows)} human development observations, including {sum(r['split']=='development' and r.get('agent')=='veto' for r in rows)} Veto rows."
    (out/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>Compact identity diagnostics</title><style>body{font:16px system-ui;background:#eee;padding:20px}article{display:inline-block;vertical-align:top;background:white;padding:12px;margin:5px;width:260px;overflow-wrap:anywhere}img{width:128px;height:128px;image-rendering:pixelated}</style><h1>Frozen candidate diagnostics</h1><p>'+html.escape(intro)+' Weak labels are not ground truth. Examples selected deterministically by trust, agreement and ID.</p>'+''.join(cards), encoding='utf-8')


def run(manifest, checkpoint, out, *, batch_size=64, device='cpu', threads=4):
    import torch
    from torch.utils.data import DataLoader
    from .agent_identity_bundle_train import load_package
    torch.set_num_threads(threads)
    manifest, checkpoint, out = Path(manifest).resolve(), Path(checkpoint).resolve(), Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use an empty output directory')
    model_hash, manifest_hash = file_sha256(checkpoint), file_sha256(manifest)
    predictor = load_package(checkpoint, expected_sha256=model_hash, device=device)
    selected = json.loads((checkpoint.parent/'selected.json').read_text(encoding='utf-8'))
    if (Path(selected['checkpoint']).resolve() != checkpoint
            or selected['checkpoint_sha256'] != model_hash
            or selected['epoch'] != predictor.metadata['config']['epochs']
            or selected['selection'] != 'predeclared_final_epoch_no_development_selection'
            or predictor.metadata['manifest_sha256'] != manifest_hash):
        raise ValueError('Expected frozen final candidate from the same bundle')
    datasets = [AgentIdentityBundleDataset(manifest, split=s, allow_weak=True, allow_assistant_weak=True) for s in ('train', 'development')]
    classes = list(predictor.classes)
    if any(list(ds.classes) != classes for ds in datasets):
        raise ValueError('Model and manifest class order differ')
    rows, predictions = [], {}
    with torch.inference_mode():
        for ds in datasets:
            rows.extend(ds.rows)
            for batch in DataLoader(ds, batch_size=batch_size, shuffle=False):
                outputs = predictor.model(batch['image'].to(device))
                prob = outputs['identity_logits'].softmax(-1).cpu()
                readability = outputs['readability_logits'].sigmoid().cpu()
                for sid, p, rp in zip(batch['sample_id'], prob, readability):
                    confidence, index = p.max(0)
                    predictions[sid] = dict(predicted_class=classes[int(index)], confidence=float(confidence),
                                           readability_probability=float(rp), probabilities=p.tolist())
    if model_hash != file_sha256(checkpoint) or manifest_hash != file_sha256(manifest):
        raise ValueError('Evaluation inputs changed')
    result = summarize(rows, predictions, classes)
    result.update(checkpoint=str(checkpoint), checkpoint_sha256=model_hash, manifest=str(manifest),
                  manifest_sha256=manifest_hash, selection=selected['selection'], epoch=selected['epoch'],
                  missing_target_agents=predictor.metadata['missing_target_agents'],
                  preprocessing_contract=predictor.metadata['preprocessing_contract'])
    all_rows = datasets[0].manifest['samples']
    result['inventory'] = dict(ledger_rows=len(all_rows), evaluated_rows=len(rows),
                              by_pool=dict(Counter(r['pool'] for r in all_rows)),
                              allocation_reasons=dict(Counter(reason for r in all_rows for reason in r.get('allocation_reasons', []))),
                              conflict_rows_not_scored=sum(any('conflict' in reason or 'overlapping_different_labels' == reason for reason in r.get('allocation_reasons', [])) and r['split'] is None for r in all_rows))
    for r in rows:
        predictions[r['sample_id']].update(reference_label=classes[r['identity_target']] if r['identity_mask'] else r.get('agent'), label_trust=r['trust'],
                                          reference_is_human=r['trust'] == 'human', split=r['split'],
                                          pool=r['pool'], identity_mask=r['identity_mask'],
                                          readability_mask=r['readability_mask'],
                                          readability_target=r['readability_target'] if r['readability_mask'] else None)
    out.mkdir(parents=True, exist_ok=True)
    for filename, data in [('report.json', result), ('predictions.json', predictions)]:
        (out/filename).write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    with (out/'confusion.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['section', 'reference_label', *classes])
        for name, section in result['sections'].items():
            writer.writerows([name, c, *values] for c, values in zip(classes, section['confusion']))
    gallery(manifest.parent, rows, predictions, classes, out)
    lines = ['# Compact candidate diagnostic evaluation', '', f'Frozen checkpoint SHA256: `{model_hash}`.', '',
             f'{len(classes)-1} agents + non_player. Missing target agents: {predictor.metadata["missing_target_agents"]}. No independent benchmark is available.', '',
             f"Ledger {len(all_rows)} rows; evaluated {len(rows)} train/development rows. Conflict/overlap rows outside scoring: {result['inventory']['conflict_rows_not_scored']}. Allocation reasons are retained in report.json.", '',
             '| Observation | Rows | Identity matching labels | Readability matching labels |', '|---|---:|---:|---:|']
    for name, section in result['sections'].items():
        lines.append(f"| {name} | {section['rows']} | {section['identity_correct']}/{section['identity_supervised']} | {section['readability_correct']}/{section['readability_supervised']} |")
    lines += ['', 'Per-class training diagnostic (weak source labels are unverified):', '', '| Agent | Public weak fit | Assistant weak fit | Human train | Human development |', '|---|---:|---:|---:|---:|']
    for i, agent in enumerate(classes):
        cells = [f"{result['sections'][key]['per_class'][i]['correct']}/{result['sections'][key]['per_class'][i]['count']}" for key in ('weak_training_label_agreement', 'assistant_weak_training_label_agreement', 'human_training_diagnostic', 'human_development_observation')]
        lines.append('| '+agent+' | '+' | '.join(cells)+' |')
    lines += ['', *result['limitations'], '', 'Readability threshold 0.5 is uncalibrated. Negative/readability observations reuse training rows. See gallery.html and confusion.csv; these are diagnostics, not deployment acceptance.']
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return result


def compare_refresh(manifest, parent_checkpoint, new_checkpoint, out, *, device='cuda'):
    """Shared old references and Veto diagnostics, aligned by label name across heads."""
    import torch
    from torch.utils.data import DataLoader
    from .agent_identity_bundle_train import load_package
    torch.set_num_threads(4)
    datasets = [AgentIdentityBundleDataset(manifest, split=s, allow_weak=True,
                allow_assistant_weak=True) for s in ('train', 'development')]
    rows = [r for ds in datasets for r in ds.rows]
    sections = {
        'old_human_training': lambda r: r['trust']=='human' and r['split']=='train' and r.get('source')!='veto_refresh_human' and r['pool']=='strong_train',
        'old_negative_training': lambda r: r['pool']=='negative',
        'old_chamber_development': lambda r: r['split']=='development' and r.get('source')!='veto_refresh_human',
        'new_veto_human_training': lambda r: r['trust']=='human' and r['agent']=='veto' and r['split']=='train',
        'new_veto_human_development': lambda r: r['trust']=='human' and r['agent']=='veto' and r['split']=='development',
        'new_veto_assistant_weak_agreement': lambda r: r['trust']=='assistant_weak' and r['agent']=='veto' and r['split']=='train',
        'old_public_weak_training_agreement': lambda r: r['trust']=='public_weak' and r['split']=='train',
    }
    output = dict(independent_benchmark=False, epoch_selection='fixed_final_epoch', models={})
    for name, checkpoint in [('parent', parent_checkpoint), ('refresh', new_checkpoint)]:
        digest = file_sha256(checkpoint)
        predictor = load_package(checkpoint, expected_sha256=digest, device=device)
        predictions = {}
        with torch.inference_mode():
            for ds in datasets:
                for batch in DataLoader(ds, batch_size=128):
                    logits = predictor.model(batch['image'].to(device))['identity_logits']
                    for sid, index in zip(batch['sample_id'], logits.argmax(-1).cpu().tolist()):
                        predictions[sid] = predictor.classes[index]
        summaries = {}
        for section, selector in sections.items():
            members = [r for r in rows if selector(r) and r['identity_mask']]
            per_class = {}
            for r in members:
                label = 'non_player' if r.get('is_player') is False else r['agent']
                stats = per_class.setdefault(label, dict(rows=0, supported=label in predictor.classes, correct=0))
                stats['rows'] += 1
                if stats['supported']:
                    stats['correct'] += predictions[r['sample_id']]==label
            summaries[section] = dict(rows=len(members), per_class=per_class,
                supported_rows=sum(v['rows'] for v in per_class.values() if v['supported']),
                correct=sum(v['correct'] for v in per_class.values()),
                unsupported_rows=sum(v['rows'] for v in per_class.values() if not v['supported']))
        output['models'][name] = dict(checkpoint_sha256=digest, class_order=list(predictor.classes), sections=summaries)
        output['models'][name]['predictions'] = predictions
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out/'comparison.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--parent-checkpoint', help='Optional by-class-name comparison against earlier package')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    result = run(args.manifest, args.checkpoint, args.out, batch_size=args.batch_size, device=args.device, threads=args.threads)
    if args.parent_checkpoint:
        compare_refresh(args.manifest, args.parent_checkpoint, args.checkpoint, args.out, device=args.device)
    print(json.dumps({key: {k: s[k] for k in ('rows', 'identity_correct', 'identity_supervised')} for key, s in result['sections'].items()}))


if __name__ == '__main__':
    main()
