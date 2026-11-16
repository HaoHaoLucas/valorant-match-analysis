"""Isolated one-class smoke-body experiment; never eligible for production promotion.

Source-only visual reviews are separate from the five-class annotation store.
Validation is an unseen training series, but is used for early stopping: not a blind test.
"""
from __future__ import annotations

import argparse
import csv
import html
import importlib.metadata
import json
import math
from pathlib import Path
import shutil

from .smoke_dataset import ROOT, sha256
from .smoke_training import add_appearance_augmentation
from .store import atomic_json, digest

PILOT = ROOT / 'body-pilot'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def freeze(root=PILOT):
    from .smoke_body_review import human_records, validate_record
    selection = read(root / 'selection.json')
    reviews = read(root / 'manual-review.json')
    humans = human_records(root)
    validation_humans = human_records(root,'val')
    rows, excluded = [], []
    groups = {}
    for index, source in enumerate(selection['images']):
        if str(index) not in reviews:
            raise ValueError(f'Unreviewed source: {index}')
        circles = reviews[str(index)]
        human = (validation_humans if source['split']=='val' else humans).get(source['id'])
        if human:
            validate_record(human, source, source['split'])
        if (human and human['status']=='uncertain') or (not human and circles is None):
            excluded.append(source['id'])
            continue
        row = {k: v for k, v in source.items() if k not in ('annotations', 'proposals', 'review_status')}
        if row['split'] not in ('train', 'val'):
            raise ValueError('Pilot must not consume final holdout')
        for key in (('series', str(row['series_id'])), ('asset', row['asset_id'])):
            if key in groups and groups[key] != row['split']:
                raise ValueError('Series/source leakage')
            groups[key] = row['split']
        image = ROOT / row['image']
        if sha256(image) != row['image_sha256']:
            raise ValueError(f'Changed source image: {image}')
        boxes = []
        for cx, cy, radius in ([] if human else circles):
            box = [cx-radius, cy-radius, cx+radius, cy+radius]
            if radius <= 0 or min(box) < 0 or box[2] > row['width'] or box[3] > row['height']:
                raise ValueError(f'Invalid annotation: {row["id"]}')
            boxes.append(box)
        row.update(boxes=boxes, reviewer='codex_visual_source_review', complete_for_pilot_class=True,
                   ability=None, phase=None, review_status='reviewed_body_only', selection_index=index)
        if human:
            row.update(boxes=[list(a['box']) for a in human['annotations']],reviewer=human['reviewer'],
                       reviewer_type='human',review_annotations=human['annotations'],human_review_status=human['status'])
        rows.append(row)
    for split in ('train', 'val'):
        if not any(r['split'] == split and r['boxes'] for r in rows):
            raise ValueError(f'No positive {split} labels')
    manifest = dict(version='body-pilot-1', classes=['smoke_body'], rows=rows, excluded_ids=excluded,
                    scope='Readable filled smoke-body discs only. No cage outlines, moving markers, devices or stars. Ambiguous entire frames excluded.',
                    review_method='AI visual review of complete native source crops, not human-certified. Boxes approximate visible disc extents; agent identity unknown.',
                    validation_role='development_validation_used_for_early_stopping_not_blind_test',
                    training_supplement='CV proposals prioritized additional training-source review; labels manually corrected from source sheets. Validation selection did not use proposals.',
                    selection_sha256=sha256(root/'selection.json'), review_sha256=sha256(root/'manual-review.json'))
    if humans:
        manifest['human_reviews_sha256']=sha256(root/'human-reviews.json')
        manifest['review_method']+=' Imported human training corrections override AI drafts; uncertain frames excluded.'
    if validation_humans:
        manifest['validation_human_reviews_sha256']=sha256(root/'validation-human-reviews.json')
        manifest['review_method']+=' Human development-validation corrections remain in val; prediction-exposed, not blind-test labels.'
    correction_file = root/'label-corrections-v2.json'
    if correction_file.exists():
        manifest['label_corrections'] = read(correction_file)
        manifest['label_corrections_sha256'] = sha256(correction_file)
    destination = root / 'datasets' / digest(manifest)[:20]
    if not destination.exists():
        for split in ('train', 'val'):
            for folder in ('images', 'labels'):
                (destination/folder/split).mkdir(parents=True, exist_ok=True)
        for row in rows:
            source = ROOT/row['image']
            relative = Path('images')/row['split']/source.name
            shutil.copyfile(source, destination/relative)
            lines=[]
            for x1,y1,x2,y2 in row['boxes']:
                w,h=row['width'],row['height']
                lines.append(f'0 {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
            label = Path('labels')/row['split']/(source.stem+'.txt')
            (destination/label).write_text('\n'.join(lines)+'\n' if lines else '', encoding='utf-8')
            row['frozen_image']=relative.as_posix()
            row['frozen_label']=label.as_posix()
            row['label_sha256']=sha256(destination/label)
        yaml = f'path: {destination.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: smoke_body\n'
        (destination/'dataset.yaml').write_text(yaml, encoding='utf-8')
        manifest['yaml_sha256']=sha256(destination/'dataset.yaml')
        atomic_json(destination/'manifest.json', manifest)
    verify(destination)
    atomic_json(root/'frozen-dataset.json', dict(path=str(destination.resolve()), manifest_sha256=sha256(destination/'manifest.json')))
    return destination


def verify(dataset):
    manifest=read(dataset/'manifest.json')
    for row in manifest['rows']:
        for path_key, hash_key in (('frozen_image','image_sha256'),('frozen_label','label_sha256')):
            if sha256(dataset/row[path_key]) != row[hash_key]:
                raise ValueError(f'Frozen dataset modified: {row["id"]}')
    if sha256(dataset/'dataset.yaml') != manifest['yaml_sha256']:
        raise ValueError('Frozen YAML modified')
    return manifest


def train(root=PILOT, epochs=100, amp=True):
    import torch
    from ultralytics import YOLO
    dataset=freeze(root)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for the local pilot')
    weights=ROOT/'pretrained'/'yolo11s.pt'
    settings=dict(data=str((dataset/'dataset.yaml').resolve()), imgsz=640, epochs=epochs, patience=20,
                  seed=42, deterministic=True, device=0, workers=0, amp=amp, mosaic=0., close_mosaic=0,
                  mixup=0., copy_paste=0., hsv_h=0., hsv_s=0., hsv_v=.12, degrees=0., shear=0.,
                  perspective=0., flipud=0., fliplr=0., scale=.1, translate=.02,
                  project=str((root/'runs').resolve()), exist_ok=False)
    errors=[]
    atomic_json(root/'training-request.json',dict(dataset=str(dataset.resolve()), settings=settings,
                pretrained_sha256=sha256(weights), status='requested', production_eligible=False))
    for batch in (8,4,2):
        try:
            model=YOLO(str(weights.resolve()))
            model.add_callback('on_train_start', add_appearance_augmentation)
            result=model.train(**settings, batch=batch, name=f'yolo11s-body-b{batch}')
            best=Path(model.trainer.best)
            best_model=YOLO(str(best))
            if not all(torch.isfinite(value).all().item() for value in best_model.model.state_dict().values()):
                raise ValueError('Best checkpoint contains nonfinite weights')
            with (best.parent.parent/'results.csv').open(encoding='utf-8') as handle:
                history=[{k.strip():v for k,v in row.items()} for row in csv.DictReader(handle)]
            nonfinite=[dict(epoch=int(row['epoch']), column=k) for row in history
                       for k,v in row.items() if not math.isfinite(float(v))]
            metadata=dict(version='body-pilot-model-1', classes=['smoke_body'], weights=str(best.resolve()),
                          model_sha256=sha256(best), dataset=str(dataset.resolve()),
                          dataset_manifest_sha256=sha256(dataset/'manifest.json'), production_eligible=False,
                          validation_role='development_validation_not_blind_test', settings=settings|dict(batch=batch),
                          device=torch.cuda.get_device_name(0), oom_attempts=errors,
                          pretrained_sha256=sha256(weights), validation_metrics=dict(result.results_dict),
                          completed_epochs=len(history), best_weights_finite=True,
                          nonfinite_history=nonfinite, training_source_sha256=sha256(Path(__file__)),
                          dependencies={k:importlib.metadata.version(k) for k in ('torch','torchvision','ultralytics','numpy','opencv-python')})
            atomic_json(root/'body-model.json', metadata)
            atomic_json(root/'training-request.json', read(root/'training-request.json')|
                        dict(status='completed', model_sha256=metadata['model_sha256'], weights=metadata['weights']))
            return metadata
        except torch.cuda.OutOfMemoryError as exc:
            errors.append(dict(batch=batch, reason=str(exc)))
            if 'model' in locals():
                del model
            import gc
            gc.collect();torch.cuda.empty_cache()
    raise RuntimeError('All training batch sizes exhausted GPU memory')


def match_boxes(reference, prediction, threshold=.5):
    """Max cardinality one-to-one IoU matching, then maximize total IoU."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if not reference or not prediction:
        return []
    a=np.asarray(reference,dtype=float);b=np.asarray(prediction,dtype=float)
    low=np.maximum(a[:,None,:2],b[None,:,:2]);high=np.minimum(a[:,None,2:],b[None,:,2:])
    intersection=np.maximum(high-low,0).prod(axis=2)
    union=(a[:,2:]-a[:,:2]).prod(axis=1)[:,None]+(b[:,2:]-b[:,:2]).prod(axis=1)[None,:]-intersection
    iou=intersection/np.maximum(union,1e-10)
    valid=iou>=threshold
    gain=valid*(min(len(a),len(b))+1+iou)
    ri,pi=linear_sum_assignment(-gain)
    return [(int(i),int(j)) for i,j in zip(ri,pi) if valid[i,j]]


def metrics(rows, key):
    import numpy as np
    tp=fp=fn=negative_frames=negative_fp=0;errors=[];within5=0;center5_tp=0
    for row in rows:
        reference=row['reference'];prediction=row[key]
        pairs=match_boxes(reference,[p['box'] for p in prediction])
        center5_tp+=len(match_centers(reference,[p['box'] for p in prediction],5.))
        tp+=len(pairs);fp+=len(prediction)-len(pairs);fn+=len(reference)-len(pairs)
        if not reference:
            negative_frames+=1;negative_fp+=bool(prediction)
        for i,j in pairs:
            a,b=np.array(reference[i]),np.array(prediction[j]['box'])
            error=float(np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2))
            errors.append(error);within5+=error<=5
    return dict(frames=len(rows), reference_boxes=tp+fn, tp=tp, fp=fp, fn=fn,
                precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0.,
                recall_within_5px=within5/(tp+fn) if tp+fn else 0.,
                center_p50_px=float(np.percentile(errors,50)) if errors else None,
                center_p95_px=float(np.percentile(errors,95)) if errors else None,
                center_5px_tp=center5_tp, center_5px_recall=center5_tp/(tp+fn) if tp+fn else 0.,
                center_5px_precision=center5_tp/(tp+fp) if tp+fp else 0.,
                center_error_population='IoU-matched detections only; missed objects counted separately in recall',
                negative_frames=negative_frames, negative_frames_with_false_positive=negative_fp)


def match_centers(reference, prediction, max_distance):
    """Radius-independent comparison for the center-only OpenCV baseline."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if not reference or not prediction:return []
    a=np.asarray(reference);b=np.asarray(prediction)
    ac=(a[:,:2]+a[:,2:])/2;bc=(b[:,:2]+b[:,2:])/2
    distance=np.linalg.norm(ac[:,None,:]-bc[None,:,:],axis=2)
    valid=distance<=max_distance
    gain=valid*((min(len(a),len(b))+1)*max_distance+max_distance-distance)
    ri,pi=linear_sum_assignment(-gain)
    return [(int(i),int(j)) for i,j in zip(ri,pi) if valid[i,j]]


def write_report(root, result, manifest, metadata):
    destination=root/'evaluation'
    def pct(v):return f'{v*100:.1f}%'
    def px(v):return 'n/a' if v is None else f'{v:.2f}'
    human_reviewed=all(r.get('reviewer_type')=='human' for r in manifest['rows'])
    counts={s:dict(frames=sum(r['split']==s for r in manifest['rows']),
                   positive=sum(r['split']==s and bool(r['boxes']) for r in manifest['rows']),
                   boxes=sum(len(r['boxes']) for r in manifest['rows'] if r['split']==s),
                   series=sorted({r['series_id'] for r in manifest['rows'] if r['split']==s}),
                   rounds=len({(r['map_id'],r['round_num']) for r in manifest['rows'] if r['split']==s}))
            for s in ('train','val')}
    lines=['# 首版烟体 YOLO11s：开发验证报告','',
           '已实际微调并保存权重。本报告仅评估可读烟体检测，不代表八特工识别、RIB 归属或生产验收通过。','',
           '## 数据与标签','',
           f'逐张检查 {len(manifest["rows"])+len(manifest["excluded_ids"])} 张原生裁剪图；纳入 {len(manifest["rows"])} 张，排除 {len(manifest["excluded_ids"])} 张歧义、淡化或转播转换画面。',
           ('本次纳入的训练图和开发验证图均已由用户逐张核验并修订 AI 初标。开发验证图已暴露于旧模型对比，也用于早停，不属于独立盲测。' if human_reviewed else '标签由 Codex 查看完整源图后绘制，属于 AI 视觉复核，尚未经独立人工审核。')+'可见烟体全标；无法确定的整张排除。技能/特工字段留空，烟笼轮廓、移动标记、装置与星体不属于此单类实验。','',
           '| 集合 | 系列赛 | 图像 | 含烟图像 | 烟体框 | 地图回合数 |','|---|---|---:|---:|---:|---:|']
    for s,c in counts.items():lines.append(f'| {s} | {", ".join(c["series"])} | {c["frames"]} | {c["positive"]} | {c["boxes"]} | {c["rounds"]} |')
    if manifest.get('label_corrections') and not human_reviewed:
        lines+=['', '第二轮标签修订：第一轮错误图暴露参考框坐标偏移，随后复查全部正样本源图，保存逐项更正记录 `../label-corrections-v2.json`，第一轮数据、权重和结果保留在 `../round-1/`。修订发生在查看预测之后；本轮结果仅作开发复核，不能当作冻结盲测。部分源图中心定位借助原始 OpenCV 提议核验，因此中心精度对比也不是独立人工基准。']
    negative=sum(not r['boxes'] for r in manifest['rows'])
    lines+=['',f'无目标图像 {negative}/{len(manifest["rows"])}（{pct(negative/len(manifest["rows"]))}），高于起始计划约 20%。训练补样使用 OpenCV 提议筛选待复核源帧；验证抽样未按 OpenCV 提议筛选。抽样间隔至少 4 秒，但同回合帧仍有关联，框数不能当作独立烟实例数。',
            '验证系列赛 274 未进入训练；它用于 early stopping 和最佳权重选择，因此是开发验证集，不是盲测。系列赛 272 的最终留出集未参与本轮。','',
            '## 同素材结果','',
            'YOLO 固定置信度 0.25、NMS IoU 0.7；逐框一对一 IoU≥0.5 匹配。误检和漏检均计数；中心误差使用原始裁剪像素，不是缩放后的 640px 坐标。OpenCV 使用原实现 grey-center-3，无针对验证集调参。','',
            '| 检测器 | TP / FP / FN | 精确率 | 召回率 | 中心误差 P50 / P95（px） | 负帧误检 |',
            '|---|---|---:|---:|---:|---:|']
    for key in ('yolo','opencv'):
        m=result[key];lines.append(f'| {key} | {m["tp"]} / {m["fp"]} / {m["fn"]} | {pct(m["precision"])} | {pct(m["recall"])} | {px(m["center_p50_px"])} / {px(m["center_p95_px"])} | {m["negative_frames_with_false_positive"]}/{m["negative_frames"]} |')
    lines+=['','P50/P95 仅对成功匹配的检测计算，漏检不混入误差分位数。参考中心来自'+('人工修订的框中心' if human_reviewed else 'AI 绘制的近似框')+'，并非单独测量的精密中心真值。OpenCV 半径是内部搜索参数，所以另做不依赖框尺寸的 5px 中心匹配：','',
            '| 检测器 | 5px 内匹配数 | 精确率 | 召回率 |','|---|---:|---:|---:|']
    for key in ('yolo','opencv'):
        m=result[key];lines.append(f'| {key} | {m["center_5px_tp"]} | {pct(m["center_5px_precision"])} | {pct(m["center_5px_recall"])} |')
    lines+=['','逐地图结果：','', '| 地图 | 检测器 | TP / FP / FN | 召回率 |','|---|---|---|---:|']
    for mid,values in result['per_map'].items():
        for key,m in values.items():lines.append(f'| {mid} | {key} | {m["tp"]} / {m["fp"]} / {m["fn"]} | {pct(m["recall"])} |')
    reviewed_errors=destination/'error-review.md'
    has_error_review=reviewed_errors.exists() and metadata['model_sha256'] in reviewed_errors.read_text(encoding='utf-8')
    if has_error_review:
        lines+=['', '[逐帧错误复查及相邻源视频证据](error-review.md)：包含重复检测、遮挡漏检和三处仍需独立核验的参考歧义。当前 FP/FN 是相对冻结标签的计数，不应全部解释为已确认的模型错误。']
    lines+=['','## 可复查交付','',
            '- 权重与运行参数：`../body-model.json`。权重不写入主 candidate-model.json / active-model.json。',
            f'- 本次模型对应的冻结图像、标签与源信息：`{Path(metadata["dataset"]).as_posix()}/manifest.json`。`../frozen-dataset.json` 可能已指向后续人工修订，不能代替本次评估参考。',
            '- 所有预测、匹配关系、指标：`comparison.json`；所有验证帧并排对照：`review.html`。',
            '- 框颜色：绿色参考，粉色预测；左 YOLO、右 OpenCV。缺框/多框可直接复核。',
            f'- 训练曲线、每 epoch 指标和实际参数见 `{Path(metadata["weights"]).parent.parent.as_posix()}` 下的 results.csv、results.png 和 args.yaml。',
            f'- 实际训练 {metadata.get("completed_epochs", "未知")} epochs；最佳权重有限性检查：{metadata.get("best_weights_finite", "未记录")}；非有限训练历史记录：{metadata.get("nonfinite_history", [])}。','',
            f'评估推理精度：{result.get("inference_precision", "未记录")}；全部预测有限：{result.get("all_predictions_finite", "未记录")}；训练 AMP：{metadata.get("settings",{}).get("amp", "未记录")}。旧实验出现过非有限验证损失，本次是否出现见上方历史记录。','',
            f'权重 SHA256：`{metadata["model_sha256"]}`。',
            f'冻结清单 SHA256：`{metadata["dataset_manifest_sha256"]}`。','',
            '## 复现','', '在仓库根目录运行：','', '```powershell',
            '.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_body_pilot train'+(' --no-amp' if metadata.get('settings',{}).get('amp') is False else ''),
            '.venv-smoke/Scripts/python -m src.vod_enrichment.smoke_body_pilot evaluate','```','',
            '训练使用 YOLO11s、640、batch 8（OOM 才降 4/2）、最多 100 epochs、patience 20、seed 42。轻微亮度、模糊、JPEG 增强，无 Mosaic/MixUp/强色相扰动。重复训练会创建新运行目录。','',
            '## 验证边界与后续','',
            '当前样本量小、部分歧义帧被排除，不能推断复杂遮挡、淡化状态、八类技能或整回合效果。后续按开发验证错误补充不同实例和场景；在开发集迭代后，冻结独立系列赛盲测。当前默认检测器及旧 Omen 接口保持原有行为。']
    (destination/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    cases=[]
    for row in result['rows']:
        matched=len(row['yolo_matches']);fp=len(row['yolo'])-matched;fn=len(row['reference'])-matched
        cases.append((fp+fn,row,fp,fn))
    cards=[]
    coverage_file=ROOT/'source-coverage.json'
    sources={r['map_id']:r.get('source_video_id') for r in read(coverage_file).get('maps',[])} if coverage_file.exists() else {}
    for _,row,fp,fn in sorted(cases,key=lambda x:-x[0]):
        name=html.escape(row['id'])
        video=sources.get(row['map_id'])
        jump=f' · <a href="https://www.youtube.com/watch?v={html.escape(video)}&amp;t={int(row["video_ms"]//1000)}s" target="_blank" rel="noopener noreferrer">跳转源视频</a>' if video else ''
        cards.append(f'<article data-error="{int(bool(fp+fn))}"><h2>{name} · FP {fp} / FN {fn}</h2><p>源视频 {row["video_ms"]/1000:.3f}s · 参考 {len(row["reference"])} 个 · 左 YOLO / 右 OpenCV{jump}</p><img loading="lazy" src="{name}.jpg" alt="{name} comparison"></article>')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>烟体模型验证对照</title><style>body{max-width:1100px;margin:24px auto;padding:0 12px;font:16px system-ui;background:#17212b;color:#edf2f7}article{margin:24px 0;padding:12px;background:#243343;border-radius:8px}img{display:block;width:100%;height:auto}h2{font-size:18px}button{padding:10px}a{color:#7dd3fc}</style><h1>烟体模型：逐帧对照</h1><p>绿色=冻结参考；粉色=检测结果。AI 复核标签，尚需独立人工审核。开发验证集，不是盲测。</p><p><a href="comparison.json">预测 JSON</a> · <a href="report.md">报告</a></p><button onclick="document.querySelectorAll('article[data-error=\\'0\\']').forEach(e=>e.hidden=!e.hidden)">切换仅看 YOLO 错误帧</button>'''+''.join(cards)+'</html>'
    if human_reviewed:
        page=page.replace('AI 复核标签，尚需独立人工审核。','参考标签已由用户逐张核验；中心为标注框中点。')
    if has_error_review:
        page=page.replace('<button onclick=', '<p><a href="error-review.md">错误分析与源视频证据</a> · 三处参考歧义待独立核验</p><button onclick=', 1)
    review_pointer=root/'latest-review-packet.json'
    if review_pointer.exists():
        review_info=read(review_pointer)
        review_page=Path(review_info['page'])
        if review_page.exists() and review_page.is_relative_to(root.resolve()):
            link='../'+review_page.relative_to(root.resolve()).as_posix()
            page=page.replace('<button onclick=',f'<p><a href="{html.escape(link)}">开始核验标注（{review_info["frames"]} 张，可编辑；集合见页面说明）</a></p><button onclick=',1)
    (destination/'review.html').write_text(page,encoding='utf-8')


def evaluate(root=PILOT):
    import cv2
    from ultralytics import YOLO
    from .smoke_centers import detect, VERSION
    metadata=read(root/'body-model.json');dataset=Path(metadata['dataset'])
    if sha256(dataset/'manifest.json') != metadata['dataset_manifest_sha256']:
        raise ValueError('Changed reference manifest')
    manifest=verify(dataset)
    if sha256(Path(metadata['weights'])) != metadata['model_sha256']:
        raise ValueError('Changed weights')
    model=YOLO(metadata['weights'])
    rows=[]
    destination=root/'evaluation';destination.mkdir(parents=True,exist_ok=True)
    for source in manifest['rows']:
        if source['split']!='val':continue
        roi=cv2.imread(str(dataset/source['frozen_image']))
        result=model.predict(roi,imgsz=640,conf=.25,iou=.7,device=0,half=False,verbose=False)[0]
        prediction=[dict(box=b.xyxy[0].cpu().tolist(),confidence=float(b.conf[0])) for b in result.boxes]
        if any(not all(math.isfinite(v) for v in p['box']+[p['confidence']]) for p in prediction):
            raise ValueError(f'Nonfinite prediction: {source["id"]}')
        baseline=[]
        for hit in detect(roi):
            x,y,r=hit['x'],hit['y'],hit['radius_internal_px']
            baseline.append(dict(box=[x-r,y-r,x+r,y+r],score=hit['score']))
        row=dict(id=source['id'],map_id=source['map_id'],round_num=source['round_num'],video_ms=source['video_ms'],
                 reference=source['boxes'],yolo=prediction,opencv=baseline)
        row['yolo_matches']=match_boxes(row['reference'],[p['box'] for p in prediction])
        row['opencv_matches']=match_boxes(row['reference'],[p['box'] for p in baseline])
        rows.append(row)
        panels=[]
        for key in ('yolo','opencv'):
            panel=roi.copy()
            for box in source['boxes']:
                x1,y1,x2,y2=map(round,box);cv2.rectangle(panel,(x1,y1),(x2,y2),(0,255,0),1)
            for p in row[key]:
                x1,y1,x2,y2=map(round,p['box']);cv2.rectangle(panel,(x1,y1),(x2,y2),(255,0,255),1)
            cv2.putText(panel,key+' green=ref pink=pred',(5,18),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1)
            panels.append(panel)
        cv2.imwrite(str(destination/(source['id']+'.jpg')),cv2.hconcat(panels),[cv2.IMWRITE_JPEG_QUALITY,95])
    result=dict(version='body-pilot-comparison-1', model_sha256=metadata['model_sha256'],
                dataset_manifest_sha256=metadata['dataset_manifest_sha256'],
                label_corrections_sha256=manifest.get('label_corrections_sha256'),
                validation_role='development_validation_not_blind_test',
                reference_geometry_assistance='Human-corrected AI initial boxes; centers are box midpoints, not independent center annotations' if manifest.get('validation_human_reviews_sha256') else 'OpenCV proposals assisted visually checked corrected centers' if manifest.get('label_corrections') else None,
                validation_human_reviews_sha256=manifest.get('validation_human_reviews_sha256'),
                yolo_confidence=.25, nms_iou=.7, matching_iou=.5, baseline=VERSION,
                inference_precision='FP32', all_predictions_finite=True,
                baseline_box_note='OpenCV internal search radius supplies a proposal box, not a measured contour.',
                yolo=metrics(rows,'yolo'),opencv=metrics(rows,'opencv'),
                per_map={mid:{key:metrics([r for r in rows if r['map_id']==mid],key) for key in ('yolo','opencv')}
                         for mid in sorted({r['map_id'] for r in rows})}, rows=rows,
                limitations=[('Human-corrected AI initial labels; prediction-exposed development reference, not blind testing.' if manifest.get('validation_human_reviews_sha256') else 'AI-reviewed approximate boxes; no independent human certification.'),
                             'Single held-out training series used for early stopping, not final blind testing.',
                             'Ambiguous frames excluded; does not measure all-frame or all-agent recall.',
                             'Frame observations are correlated within rounds; not unique smoke instances.',
                             'No RIB attribution, tracking or center-refinement acceptance in this pilot.'])
    atomic_json(destination/'comparison.json',result)
    write_report(root,result,manifest,metadata)
    return {k:v for k,v in result.items() if k!='rows'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['freeze','train','evaluate']);parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--no-amp',action='store_true',help='Use FP32 training to avoid mixed-precision numerical issues')
    args=parser.parse_args()
    if not 1<=args.epochs<=100:parser.error('epochs must be 1..100')
    result=freeze() if args.command=='freeze' else train(epochs=args.epochs,amp=not args.no_amp) if args.command=='train' else evaluate()
    print(json.dumps(str(result) if isinstance(result,Path) else result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
