"""Receipt-checked ablation of circle constraints on frozen overlap sidecars."""
from __future__ import annotations

import argparse
import html
import math
from pathlib import Path

from .trajectory_compact_association import read, write, file_sha256
from .trajectory_occlusion_anchors import refine_overlap_anchors
from .trajectory_occlusion_evaluate import compare_occlusion_reconstruction, _region_contains
from .trajectory_occlusion_recovery import display_occlusion_reconstruction
from .trajectory_reconstruction_evaluate import _quantile
from .trajectory_reconstruction_review import review


def paired_diagnostics(before, after, references):
    old = {(f['round_uid'], f['video_ms'], p['player_uid']): p for f in before['frames'] for p in f['players']}
    new = {(f['round_uid'], f['video_ms'], p['player_uid']): p for f in after['frames'] for p in f['players']}
    if old.keys() != new.keys():
        raise ValueError('Native frame/slot change')
    for key, a in old.items():
        b = new[key]
        if a['position_source'] != b['position_source']:
            raise ValueError('Source promotion forbidden')
        if a['position_source'] != 'group_shared' and a != b:
            raise ValueError('Individual evidence or non-overlap estimate changed')
    common_old, common_new, shared = [], [], []
    for ref in references:
        key = ref['round_uid'], ref['video_ms'], ref['player_uid']
        if key not in old or ref.get('position_evaluable') is False or ref.get('visible') is not True:
            continue
        a, b = old[key], new[key]
        if a['position'] is None or b['position'] is None:
            continue
        ea, eb = math.dist(a['position'], ref['position']), math.dist(b['position'], ref['position'])
        if a['position_source'] == 'group_shared':
            shared.append(dict(round_uid=ref['round_uid'], video_ms=ref['video_ms'], player_uid=ref['player_uid'],
                reference_position=ref['position'], before_position=a['position'], after_position=b['position'],
                before_region_contains=_region_contains(ref['position'], a, None),
                after_region_contains=_region_contains(ref['position'], b, None),
                before_representative_distance=ea, after_representative_distance=eb,
                anchor_applied=b.get('provenance', {}).get('occlusion_anchor', {}).get('applied', False),
                scope='visible reference diagnostic; shared representatives are not recovered hidden truth'))
        else:
            common_old.append(ea); common_new.append(eb)
    return dict(non_shared_cells_unchanged=True, position_source_counts_unchanged=True,
        individual_reference_cells=len(common_old), individual_p95_before=_quantile(common_old, .95),
        individual_p95_after=_quantile(common_new, .95), shared_reference_cells=len(shared),
        shared_contained_before=sum(r['before_region_contains'] is True for r in shared),
        shared_contained_after=sum(r['after_region_contains'] is True for r in shared),
        newly_excluded_visible_references=sum(r['before_region_contains'] is True and r['after_region_contains'] is False for r in shared),
        shared_representative_p95_before=_quantile([r['before_representative_distance'] for r in shared], .95),
        shared_representative_p95_after=_quantile([r['after_representative_distance'] for r in shared], .95),
        shared_reference_diagnostics=shared, hidden_position_accuracy_evaluated=False)


def run(args):
    cfg, predictions = read(args.config), read(args.predictions)
    frozen = read(Path(args.predictions).parent/'frozen.json')
    pred_sha, cfg_sha = file_sha256(args.predictions), file_sha256(args.config)
    if pred_sha != frozen['predictions_sha256']:
        raise ValueError('Predictions changed since freeze')
    natives = {}
    for root in args.native_root:
        manifest = read(Path(root)/'manifest.json')
        if manifest['identity']['predictions_sha256'] != pred_sha or manifest['identity']['config_sha256'] != cfg_sha:
            raise ValueError('Native inputs do not match predictions/config')
        natives.update({k:v for k,v in manifest['rounds'].items() if v['status'] == 'completed_native_bidirectional_segments'})
    reports = sorted(p for root in args.source_root for p in Path(root).glob('*/*/report.json'))
    if len({read(p)['key'] for p in reports}) != len(reports):
        raise ValueError('Duplicate source rounds')
    out = Path(args.output)
    identity = dict(predictions=pred_sha, config=cfg_sha, sources={str(p.resolve()):file_sha256(p) for p in reports},
        code={name:file_sha256(Path(__file__).with_name(name)) for name in (
            'trajectory_occlusion_anchor_batch.py', 'trajectory_occlusion_anchors.py',
            'trajectory_occlusion_recovery.py', 'trajectory_compact_identity.py',
            'trajectory_reconstruction_review.py', 'trajectory_reconstruction_schema.py',
            'trajectory_occlusion_evaluate.py', 'trajectory_compact_association.py',
            'trajectory_reconstruction_evaluate.py')},
        references=file_sha256(args.references) if args.references else None)
    summary = read(out/'summary.json') if (out/'summary.json').exists() else dict(identity=identity, rounds={})
    if summary['identity'] != identity:
        raise ValueError('Frozen inputs/code changed; use new output')
    write(out/'summary.json', summary)
    references = read(args.references) if args.references else []
    for report_path in reports:
        report = read(report_path); key = report['key']; mid, rid, _ = key.split(':')
        directory = out/mid/rid
        if (directory/'report.json').exists():
            previous = read(directory/'report.json')
            if any(file_sha256(directory/name) != digest for name,digest in previous['artifact_sha256'].items()):
                raise ValueError('Completed output mutated')
            summary['rounds'][key] = previous
            continue
        for name, digest in report['artifact_sha256'].items():
            if file_sha256(report_path.parent/name) != digest:
                raise ValueError('Original sidecar receipt mismatch')
        native = natives[key]; tracking = Path(native['candidates_path'])
        cls = Path(args.predictions).parent/mid/rid/'classification.json'
        direct = cls.with_name('direct-bindings.json')
        if (file_sha256(tracking) != native['tracking_sha256']
                or report['inputs']['tracking_sha256'] != native['tracking_sha256']
                or report['inputs']['predictions_sha256'] != pred_sha
                or file_sha256(cls) != report['inputs']['classifications_sha256']
                or file_sha256(direct) != report['inputs']['direct_sha256']):
            raise ValueError('Raw identity/tracking does not belong to frozen sidecar')
        source = cfg['sources'][mid]
        before = read(report_path.parent/'reconstruction.json')
        after, audit = refine_overlap_anchors(before, predictions[key], read(cls), read(direct),
            read(report_path.parent/'group-audit.json'), registration=source['registration'],
            native_samples=read(tracking)[key], policy=cfg['identity_policy'],
            avatar_diameter_px=source.get('avatar_diameter_px', 18.))
        refs = [r for r in references if r['round_uid'] == rid]
        paired = paired_diagnostics(before, after, refs)
        comparison = compare_occlusion_reconstruction(before, after, refs)
        write(directory/'reconstruction.json', after)
        write(directory/'anchor-audit.json', audit)
        write(directory/'comparison.json', comparison)
        display = display_occlusion_reconstruction(after)
        write(directory/'display-reconstruction.json', display)
        image = None
        for candidate in (Path(args.asset_root)/'web/public/minimaps').glob('*.png'):
            if file_sha256(candidate) == source['registration']['overview_sha256']:
                image = candidate; break
        if image is None:
            raise ValueError('Registered overview image unavailable')
        review(display, directory/'review.html', video_src=source['media_path'], map_image_src=image,
               registration=source['registration'])
        row = dict(key=key, native_frames=len(after['frames']), counts=audit['counts'], paired=paired,
            previous_reconstruction_sha256=report['artifact_sha256']['reconstruction.json'],
            artifact_sha256={name:file_sha256(directory/name) for name in (
                'reconstruction.json', 'anchor-audit.json', 'comparison.json', 'display-reconstruction.json', 'review.html')},
            review=str((directory/'review.html').relative_to(out)).replace('\\', '/'),
            default_policy_switched=False, accuracy_accepted=False)
        write(directory/'report.json', row)
        summary['rounds'][key] = row
        write(out/'summary.json', summary)
        print(key, audit['counts'], 'visible-region containment', paired['shared_contained_before'],
              '->', paired['shared_contained_after'], flush=True)
    summary.update(default_policy_switched=False, accuracy_accepted=False, complete_rounds=len(summary['rounds']))
    write(out/'summary.json', summary)
    rows = []
    for r in summary['rounds'].values():
        p = r['paired']; c = r['counts']
        rows.append(f'<tr><td><a href="{html.escape(r["review"])}">{html.escape(r["key"])}</a></td>'
            f'<td>{r["native_frames"]}</td><td>{c.get("applied",0)}</td><td>{c.get("constraint_conflict",0)}</td>'
            f'<td>{p["shared_contained_before"]} → {p["shared_contained_after"]} / {p["shared_reference_cells"]}</td></tr>')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>圆心锚定重叠恢复</title>'
        '<style>body{background:#111827;color:#eee;font:16px/1.6 system-ui;margin:40px}a{color:#80caff}'
        'td,th{padding:12px;border-bottom:1px solid #555}table{border-collapse:collapse}</style>'
        '<h1>圆心锚定重叠恢复 · 实验对照</h1><p>可见圆心保持独立，隐藏成员分别受前后位置约束。'
        '紫色点和区域仍是估计；问号不代表身份已确认。原始观测、个人跟踪和非重叠估计保持不变，默认策略未切换。</p>'
        '<table><tr><th>完整回合</th><th>原生帧</th><th>约束应用次数</th><th>约束冲突</th><th>共享区域包含可见参考点</th></tr>'
        + ''.join(rows) + '</table><p>参考点包含率只能检查区域兼容性，扩大区域也可能提高它，不能视为隐藏轨迹准确率。'
        '详细对照见 <a href="summary.json">summary.json</a>。</p>', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ('predictions', 'config', 'output', 'asset-root'):
        parser.add_argument('--'+name, required=True)
    for name in ('source-root', 'native-root'):
        parser.add_argument('--'+name, action='append', required=True)
    parser.add_argument('--references')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
