from src.vod_enrichment.hud_slot_binding import SlotBindings

ROSTER = [dict(player_uid='a', name='alpha', agent='omen', team_uid='one'),
          dict(player_uid='b', name='beta', agent='omen', team_uid='two')]


def row(pts, names, layout='active'):
    return dict(video_ms=pts, layout=layout, slots=[dict(name={'value': name},
        agent={'value': 'omen' if name else None}) for name in names])


def test_identity_survives_missing_name_and_death_but_not_layout_switch():
    t = SlotBindings(ROSTER)
    assert t.observe(row(0, ['alpha']))[0]['player_uid'] == 'a'
    data = row(200, [None])
    data['slots'][0]['death_card'] = True
    assert t.observe(data)[0]['player_uid'] == 'a'
    assert t.observe(row(400, [None], 'preround')) == [None]
    assert t.intervals[0]['end_ms'] == 400


def test_reorder_closes_interval_and_requires_new_binding():
    t = SlotBindings(ROSTER)
    t.observe(row(0, ['alpha', 'beta']))
    assert t.observe(row(200, ['beta', 'alpha'])) == [None, None]
    assert all(item['end_ms'] == 200 for item in t.intervals)
    assert t.observe(row(400, ['beta', 'alpha']))[0]['player_uid'] == 'b'


def test_duplicate_identity_and_ambiguous_name_abstain():
    t = SlotBindings(ROSTER)
    assert t.observe(row(0, ['alpha', 'alpha'])) == [None, None]
    assert t.observe(row(200, ['alph'])) == [None]


def test_exact_name_candidate_needs_two_fresh_high_quality_readings():
    t=SlotBindings(ROSTER,allow_exact_name_only=True)
    def reading(pts,observed=None):
        return dict(video_ms=pts,layout='active',slots=[dict(name=dict(value='alpha',score=.999,
            observed_at_ms=pts if observed is None else observed),agent={'value':None})])
    assert t.observe(reading(0))==[None]
    assert t.observe(reading(600,0))==[None]  # Cached text cannot confirm itself.
    bound=t.observe(reading(1000))[0]
    assert bound['player_uid']=='a'
    assert bound['binding_basis']=='repeated_exact_name'


def test_name_only_cannot_resolve_duplicate_name_or_override_agent():
    roster=ROSTER+[dict(player_uid='c',name='alpha',agent='sova',team_uid='two')]
    for players,agent in [(roster,None),(ROSTER,'sova')]:
        t=SlotBindings(players,allow_exact_name_only=True)
        for pts in (0,1000,2000):
            assert t.observe(dict(video_ms=pts,layout='active',slots=[dict(
                name=dict(value='alpha',score=.999),agent={'value':agent})]))==[None]
