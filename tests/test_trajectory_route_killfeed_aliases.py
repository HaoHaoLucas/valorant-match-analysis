import pytest

from src.vod_enrichment.trajectory_route_killfeed import _victim


@pytest.mark.parametrize(('banner', 'roster_name'), [
    ('ENVY POPPIN', 'P0PPIN'),
    ('ENVY keznitdeuS', 'keznit'),
    ('ENVY keznit', 'keznitdeuS'),
    ('EG dgz', 'dgzin'),
    ('EG dgzin', 'dgz'),
    ('2G brk777', 'Brinks'),
    ('2G Brinks', 'brk777'),
    ('2G brk777', 'brk'),
    ('2G brk', 'Brinks'),
])
def test_registered_victim_names_match_across_roster_spellings(banner, roster_name):
    assert _victim(banner, [dict(name=roster_name, player_uid='p')]) == 'p'


def test_victim_alias_conflict_leaves_banner_unbound():
    roster = [dict(name='Brinks', player_uid='p'), dict(name='brk', player_uid='q')]
    assert _victim('2G brk', roster) is None
    assert _victim('2G brk777', roster) is None


def test_alias_matching_does_not_guess_a_player_by_truncated_name():
    assert _victim('2G brk77', [dict(name='Brinks', player_uid='p')]) is None
