"""Pinned Valoscribe detectors adapted to the Americas broadcast, without telemetry."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np

from .hud_candidates import HudReader, NameReader, ultimate_candidate


def reading(value=None, score=None, reason=None, **extra):
    return {'value': value, 'score': score, 'confidence': None,
            'reason': reason if reason else None if value is not None else 'unreadable', **extra}


def ability_candidates(abilities):
    return {k: dict(charges=v.charges if v is not None else None, ability_id=None, confidence=None,
                    raw=v.model_dump() if v is not None else None, reason='slot_semantics_unverified')
            for k,v in abilities.items()}


class TextReader:
    """Reuse cached Paddle weights; no Tesseract executable or model download."""
    def __init__(self):
        self.names = NameReader(.85)

    def read(self, crops, *, numeric=False):
        canvas = np.zeros((len(crops) * 60, 360, 3), np.uint8)
        for i, crop in enumerate(crops):
            if crop.size:
                scale = min(340 / crop.shape[1], 40 / crop.shape[0])
                tile = cv2.resize(crop, None, fx=scale, fy=scale)
                canvas[i*60+10:i*60+10+tile.shape[0], 10:10+tile.shape[1]] = tile
        result = list(self.names.engine.predict(canvas))[0].json
        if callable(result):
            result = result()
        result = result.get('res', result)
        groups = [[] for _ in crops]
        for text, score, poly in zip(result.get('rec_texts', []), result.get('rec_scores', []), result.get('rec_polys', [])):
            ys = np.asarray(poly)[:, 1]
            index = int(ys.mean() // 60)
            if 0 <= index < len(groups) and ys.min() >= index*60 and ys.max() < (index+1)*60:
                groups[index].append((str(text).strip(), float(score)))
        result = []
        for i, v in enumerate(groups):
            if v and (len(v) == 1 or numeric or i >= 10) and min(s for _, s in v) >= .8:
                result.append(reading(' '.join(t for t, _ in v), min(s for _, s in v)))
            else:
                result.append(reading(reason='ambiguous_ocr', raw=v))
        return result


class FullReader:
    def __init__(self, dependency, layout, agents, ocr=True, ultimate_zero_model=None, armor_glyphs=False, weapon_assets=None, match_date=None, credits_interval_ms=0):
        import math
        if isinstance(credits_interval_ms, bool) or not math.isfinite(credits_interval_ms) or credits_interval_ms < 0:
            raise ValueError('Invalid credits sampling interval')
        self.credits_interval_ms = credits_interval_ms
        self.last_credits = -float('inf')
        self.hud = HudReader(dependency, layout)
        self.cropper = self.hud.cropper
        from valoscribe.detectors.template_health_detector import TemplateHealthDetector
        from valoscribe.detectors.template_armor_detector import TemplateArmorDetector
        from valoscribe.detectors.template_score_detector import TemplateScoreDetector
        from valoscribe.detectors.template_timer_detector import TemplateTimerDetector
        from valoscribe.detectors.template_spike_detector import TemplateSpikeDetector
        from valoscribe.detectors.template_credits_detector import TemplateCreditsDetector
        from valoscribe.detectors.template_agent_detector import TemplateAgentDetector
        from valoscribe.detectors.preround_ability_detector import PreroundAbilityDetector
        from valoscribe.detectors.preround_ultimate_detector import PreroundUltimateDetector
        from valoscribe.detectors.preround_credits_detector import PreroundCreditsDetector
        from valoscribe.detectors.killfeed_detector import KillfeedDetector
        self.health = TemplateHealthDetector(self.cropper, min_confidence=.85)
        self.armor = TemplateArmorDetector(self.cropper, min_confidence=.8)
        self.score = TemplateScoreDetector(self.cropper, min_confidence=.7)
        self.timer = TemplateTimerDetector(self.cropper, min_confidence=.85)
        self.spike = TemplateSpikeDetector(self.cropper, min_confidence=.8)
        self.dead = TemplateCreditsDetector(self.cropper, min_confidence=.85)
        self.pre_agent = TemplateAgentDetector(self.cropper)
        self.pre_abilities = PreroundAbilityDetector(self.cropper)
        self.pre_ultimate = PreroundUltimateDetector(self.cropper)
        self.pre_credits = PreroundCreditsDetector(self.cropper, min_confidence=.85)
        self.kill = KillfeedDetector(self.cropper, agents=agents, min_confidence=.8)
        self.spike_template = cv2.imread(str(Path(__file__).with_name('templates') / 'hud_americas2026/spike.png'), cv2.IMREAD_GRAYSCALE)
        if self.spike_template is None:
            raise ValueError('Americas spike template missing')
        self.text = TextReader() if ocr else None
        self.last_ocr = -1e12
        self.last_layout = None
        self.identity = {}
        self.cache = OrderedDict()
        self.credit_cache = OrderedDict()
        self.ultimate_zero = None
        from .hud_resource_display import ArmorDisplayPolicy
        from .recognition_review import sha
        self.armor_display_policy=ArmorDisplayPolicy(sha(layout))
        self.weapon_reader = None
        self.match_date = match_date
        if weapon_assets:
            from .hud_weapons import WeaponReader
            self.weapon_reader=WeaponReader(weapon_assets,sha(layout))
        self.armor_glyphs = None
        if armor_glyphs:
            from .hud_armor_digits import ArmorGlyphReader
            self.armor_glyphs = ArmorGlyphReader(dependency,sha(layout))
        if ultimate_zero_model:
            from .hud_resource_model import UltimateZeroReader
            self.ultimate_zero = UltimateZeroReader(ultimate_zero_model)

    def read_credits(self, crops, layout, pts):
        """Read every sampled ROI; only identical native pixels may reuse OCR."""
        results = [None] * len(crops)
        pending = {}
        for i, c in enumerate(crops):
            crop = c['credits']
            key = (layout, c['side'], crop.shape, str(crop.dtype), crop.tobytes())
            if key in self.credit_cache:
                results[i] = self.credit_cache[key]
            else:
                pending.setdefault(key, []).append(i)
        if pending:
            keys = list(pending)
            images = [crops[pending[k][0]]['credits'] for k in keys]
            images = [cv2.flip(im, 1) if k[1] == 'right' else im for k, im in zip(keys, images)]
            for k, value in zip(keys, self.text.read(images, numeric=True)):
                self.credit_cache[k] = value
                for i in pending[k]:results[i] = value
            while len(self.credit_cache) > 1024:self.credit_cache.popitem(last=False)
        return [{**r, 'observed_at_ms': pts, 'cache_policy': 'exact_native_pixels'} for r in results]

    def cached(self, key, crop, fn):
        # Exact bytes only. No perceptual reuse that could hide a digit change.
        key = (key, crop.shape, str(crop.dtype), hashlib.sha256(crop.tobytes()).digest())
        if key not in self.cache:
            self.cache[key] = fn()
            if len(self.cache) > 1024:
                self.cache.popitem(last=False)
        return self.cache[key]

    def header(self, frame):
        crop = self.cropper.crop_simple_region(frame, 'round_timer')
        # Upstream parsing accepts >100 s, but detect() subsequently rejects it.
        # Retain the parsed value (up to TimerInfo's 200 s) for phase validation.
        timer = self.cached('timer', crop, lambda: self.timer._match_timer_region(crop))
        clock = reading(timer[0], timer[1], raw_text=timer[2]) if timer and 0 <= timer[0] <= 200 else reading()
        score_crop = frame[:80, 780:1150]
        score = self.cached('score', score_crop, lambda: self.score.detect(frame))
        scores = reading([score.team1_score, score.team2_score], score.confidence) if score else reading()
        spike = self.cached('spike', crop, lambda: self.spike.detect(frame))
        # This broadcast renders its red planted icon below the clock, unlike
        # champs2025. Preserve the upstream result and the adapted score.
        area = frame[72:140, 915:1005]
        b, g, r = cv2.split(area)
        mask = ((r > 100) & (r.astype(float) > g*1.4) & (r.astype(float) > b*1.4)).astype(np.uint8)*255
        adapted = float(cv2.minMaxLoc(cv2.matchTemplate(mask, self.spike_template, cv2.TM_CCOEFF_NORMED))[1])
        spike_value = reading(True, adapted, source='americas2026_template', upstream_detected=bool(spike)) if adapted >= .8 else (
            reading(True, spike.confidence, source='valoscribe') if spike else reading(reason='spike_not_detected', adapted_score=adapted))
        return {'clock': clock, 'scores': scores,
                'spike': spike_value,
                'round_candidate': sum(scores['value']) + 1 if scores['value'] is not None else None}

    def read(self, frame, pts, force_ocr=False):
        if frame.shape[:2] != (1080, 1920):
            return {'video_ms': pts, 'layout': 'unsupported_resolution', 'header': {}, 'slots': [], 'killfeed': []}
        result = self.hud.read(frame)
        with self.cropper.frame_scope(frame):
            header = self.header(frame)
            active = result['layout_status'] == 'active_hud_candidate'
            pre_agents = []
            if not active:
                pre_agents = [self.pre_agent.detect(frame, i) for i in range(10)]
            preround = not active and sum(a is not None and a.confidence >= .8 for a in pre_agents) >= 6
            layout = 'active' if active else 'preround' if preround else 'unverified'
            crops = self.cropper.crop_player_info_preround(frame) if preround else self.cropper.crop_player_info(frame)
            do_ocr = self.text and layout != 'unverified' and (force_ocr or layout != self.last_layout or pts-self.last_ocr >= 10000)
            texts = None
            if do_ocr:
                texts = self.text.read([c['player_name'] for c in crops])
                self.last_ocr = pts
                self.identity = {i: {**texts[i], 'observed_at_ms': pts} for i in range(10)}
            if pts <= self.last_credits:
                self.last_credits = -float('inf')
            sample_credits = self.text and layout != 'unverified' and pts-self.last_credits >= self.credits_interval_ms
            money_texts = self.read_credits(crops, layout, pts) if sample_credits else None
            if sample_credits:
                self.last_credits = pts
            if layout != self.last_layout and not do_ocr:
                self.identity = {}
            self.last_layout = layout
            slots = []
            for i, c in enumerate(crops):
                raw = result['slots'][i]
                if preround:
                    a = pre_agents[i]
                    raw['agent'] = {'value': a.agent_name if a and a.confidence >= .8 else None,
                                    'score': a.confidence if a else None, 'confidence': None}
                    raw['card_status'] = 'preround_candidate'
                    raw['health_bar_evidence']['active_candidate'] = False
                name = self.identity.get(i, reading(reason='identity_unobserved'))
                raw['name'] = {**name, 'raw': []}
                hp = ar = dead = None
                if active:
                    hp = self.cached('hp', c['health'], lambda: self.health.detect(frame, i, c['side']))
                    ar = self.cached('armor', c['armor'], lambda: self.armor.detect(frame, i, c['side']))
                    dead = self.cached('dead', c['dead_credits'], lambda: self.dead.detect(frame, i, c['side']))
                raw['health'] = reading(hp.health, hp.confidence) if hp else reading()
                raw['armor'] = reading(ar.armor, ar.confidence) if ar else reading()
                raw['armor'] = self.armor_display_policy.apply(raw['armor'],c['armor'],phase=layout,
                    card_visible=raw.get('card_status')=='active_bar_candidate')
                if self.armor_glyphs is not None:
                    # Consume the native ROI with upright text and preserve its
                    # geometry independently of upstream mirroring transforms.
                    from .hud_information import native_regions
                    x,y,w,h=native_regions(self.hud.config,layout,i,frame.shape).get('armor',(0,0,0,0))
                    raw['armor']=self.armor_glyphs.refine(raw['armor'],frame[y:y+h,x:x+w],phase=layout,
                        card_visible=raw.get('card_status')=='active_bar_candidate')
                raw['death_card'] = bool(dead and dead.credits_visible)
                raw['death_card_score'] = dead.confidence if dead else None
                raw['credits'] = reading(reason='not_sampled_at_this_pts')
                if money_texts:
                    money = money_texts[i]
                    digits = (money['value'] or '').replace(',', '').replace(' ', '').lstrip('¤$¥€£©')
                    if re.fullmatch(r'\d{1,4}', digits) and int(digits) <= 9000:
                        raw['credits'] = reading(int(digits), money['score'], raw_text=money['value'], observed_at_ms=pts,
                                                 cache_policy='exact_native_pixels')
                    else:
                        raw['credits'] = reading(reason='unreadable_credits', raw_text=money['value'])
                if preround:
                    icon = self.pre_credits.detect(frame, i, c['side'])
                    raw['preround_credits_icon'] = icon.model_dump() if icon else None
                    abilities = self.pre_abilities.detect_player_abilities(frame, i, c['side'])
                    raw['abilities'] = ability_candidates(abilities)
                    try:
                        u = self.pre_ultimate.detect_ultimate(frame, i, c['side'])
                        raw['ultimate'] = ultimate_candidate(u[0].model_dump() if u else None, True)
                    except ValueError:
                        raw['ultimate'] = ultimate_candidate(None, False)
                if self.ultimate_zero is not None and layout == 'active':
                    from .hud_information import native_regions
                    from .hud_resource_model import refine_ultimate
                    x,y,w,h=native_regions(self.hud.config,layout,i,frame.shape)['ultimate']
                    raw['ultimate']=refine_ultimate(raw.get('ultimate',{}),frame[y:y+h,x:x+w],self.ultimate_zero)
                if self.weapon_reader:
                    from .hud_information import native_regions
                    x,y,w,h=native_regions(self.hud.config,layout,i,frame.shape).get('weapon_icon',(0,0,0,0))
                    raw['weapon']=self.weapon_reader.read(frame[y:y+h,x:x+w],side=c['side'],phase=layout,
                        card_visible=raw.get('card_status') in ('active_bar_candidate','preround_candidate'),match_date=self.match_date)
                # Template gaps may be filled by roster later, but not called visual matches.
                slots.append(raw)
            kills = []
            if active:
                for index, entry in enumerate(self.cropper.crop_killfeed(frame)):
                    values = self.cached(('kill', index), entry, lambda: self.kill._detect_entry(entry, index))
                    for _, value in values:
                        raw = value.model_dump()
                        raw['score'] = raw.pop('confidence')
                        raw.update(entry_index=index, confidence=None)
                        kills.append(raw)
            return {'video_ms': pts, 'layout': layout, 'header': header, 'slots': slots, 'killfeed': kills,
                    'ocr_sampled': bool(do_ocr), 'confidence': None}
