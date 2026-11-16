"""One map initialization session, including unconfirmed-map candidate frames."""
from __future__ import annotations

import argparse
from pathlib import Path

from .trajectory_reconstruction import prepare_initialization, read
from .trajectory_reconstruction_review import initialization_review
from .store import atomic_json


def prepare_anchor_review(predictions, config, anchor_set, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    draft = prepare_initialization(predictions, output/'initialization-draft.json', anchor_set_path=anchor_set)
    anchors = read(anchor_set)
    # Review partitions separately; unconfirmed map times never enter confirmed ranks.
    set_for_review = draft['anchor_sets'][anchors['map_uid']]
    extra = anchors.get('partitions', {}).get('template_match_map_time_unconfirmed', [])
    if isinstance(extra, dict):
        extra = extra.get('candidates', [])
    set_for_review['candidates'].extend(c for c in extra if c['candidate_id'] not in {v['candidate_id'] for v in set_for_review['candidates']})
    draft['map_interval_proposals'] = anchors.get('map_interval_proposals', [])
    draft['map_interval_confirmation_scope'] = 'selected native support frames only; intervening time remains unknown'
    atomic_json(output/'initialization-draft.json',draft)
    path = initialization_review(draft, read(config), output/'review.html')
    page = path.read_text(encoding='utf-8')
    page += '<script>\n' + Path(__file__).with_suffix('.js').read_text(encoding='utf-8') + '\n</script>'
    path.write_text(page,encoding='utf-8')
    return dict(review=str(path),draft=str(output/'initialization-draft.json'),
                human_confirmed=False,confirmation_sessions_per_map=1)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(__doc__)
    for name in ('predictions','config','anchor-set','output'):
        parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    print(prepare_anchor_review(args.predictions,args.config,args.anchor_set,args.output))
