"""Offline whole-map Valoscribe integration: scan, align, merge, report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .hud_candidates import CONFIG
from .hud_assisted import CORRECTIONS
from .hud_full_scan import ROOT, scan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('scan', 'align', 'merge', 'report','information'))
    p.add_argument('--maps', nargs='+', default=['270-m1', '274-m2'])
    p.add_argument('--rounds', nargs='+', type=int)
    p.add_argument('--run', type=Path)
    p.add_argument('--alignment', type=Path)
    p.add_argument('--output', type=Path, default=ROOT)
    p.add_argument('--layout', type=Path, default=CONFIG)
    p.add_argument('--dependency', type=Path)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--corrections', type=Path, default=CORRECTIONS)
    p.add_argument('--ocr', choices=('paddle', 'none'), default='paddle')
    p.add_argument('--recognition-root',type=Path)
    p.add_argument('--information-clips',nargs='+')
    p.add_argument('--field-reference',type=Path)
    p.add_argument('--life-policy',choices=('visual','legacy','rule_candidate'),default='visual')
    args = p.parse_args()
    if args.command == 'scan':
        if not 1 <= args.workers <= 4:
            p.error('workers must be 1..4')
        root = scan(args.maps, args.rounds, args.output, args.dependency, args.layout, args.workers, args.ocr == 'paddle')
    elif args.command=='information':
        if args.recognition_root is None:p.error('--recognition-root is required for information')
        from .hud_information_run import run
        run(args.recognition_root,args.output,clips=args.information_clips,life_policy=args.life_policy,field_reference=args.field_reference)
        root=args.output
    else:
        if args.run is None:
            p.error('--run is required')
        from .hud_full_merge import align, merge, report
        if args.command == 'align':
            root = align(args.run)
        elif args.command == 'merge':
            root = merge(args.run, args.alignment, args.corrections)
        else:
            root = report(args.run)
    print(json.dumps({'run': str(root)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
