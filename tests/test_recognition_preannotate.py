from src.vod_enrichment.recognition_preannotate import choose_hud_frame


def test_unreadable_low_health_sampling_stays_at_target_instead_of_later_death():
    rows=[dict(video_ms=0,state='alive',health=100),dict(video_ms=200,state='unknown',health=None),
          dict(video_ms=400,state='dead',health=None)]
    assert choose_hud_frame(rows,200,'low_health_alive') is rows[1]
    assert choose_hud_frame(rows,200,'death_transition') is rows[2]


def test_low_health_review_prefers_observed_low_hp_not_sampling_hint():
    rows=[dict(video_ms=0,state='alive',health=100),dict(video_ms=200,state='alive',health=8),
          dict(video_ms=400,state='alive',health=3)]
    assert choose_hud_frame(rows,0,'low_health_alive') is rows[2]
