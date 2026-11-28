"""Report a killfeed name conflict before publishing routes for the round."""
from pathlib import Path

from .store import atomic_json


class AliasReviewRequired(RuntimeError):
    def __init__(self, output, report):
        self.report = report
        output = Path(output)
        path = output.with_name(output.name + '.alias-review.json')
        atomic_json(path, report)
        labels = ', '.join(dict.fromkeys(row['text'] for row in report['unresolved_aliases']))
        super().__init__(f"Killfeed alias review required for {report['round_uid']}: {labels}. "
                         f"See {path}. Resolve the roster mapping and rerun the same output.")


def require_resolved(feed, bundle, output):
    if feed.get('unresolved_aliases') or feed.get('status') == 'alias_review_required':
        report = {key: feed[key] for key in ('status', 'round_uid', 'asset_id',
                                             'alias_sha256', 'unresolved_aliases')}
        report['roster'] = [{k: p.get(k) for k in ('player_uid', 'name', 'team_uid', 'agent')}
                            for p in bundle['roster']]
        raise AliasReviewRequired(output, report)
