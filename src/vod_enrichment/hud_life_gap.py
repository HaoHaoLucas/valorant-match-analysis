"""Opt-in proxy-gap experiment: missing frames stay unknown and add no support."""
from copy import deepcopy
import math
from .hud_life_state import VisualLifeTracker


class GapTolerantLifeTracker(VisualLifeTracker):
    def __init__(self,policy=None,*,proxy_gap_ms=150):
        super().__init__(policy,allow_rule_proxy=True)
        if not math.isfinite(proxy_gap_ms) or not 0<proxy_gap_ms<=self.policy.max_gap_ms:
            raise ValueError('Proxy gap must be positive and within the input gap policy')
        self.proxy_gap_ms=proxy_gap_ms;self.support={}

    def observe(self,uid,agent,pts,raw,live,kill_evidence=False,identity_ok=True):
        if isinstance(raw.get('health',{}).get('value'),bool):
            raw=deepcopy(raw);raw['death_card']=False
        before=deepcopy(self.players.get(uid,{}));s=self.support.get(uid,{})
        result=super().observe(uid,agent,pts,raw,live,kill_evidence,identity_ok)
        if not uid or result.get('reason')=='duplicate_or_out_of_order_pts':return result
        p=self.players[uid];hp=raw.get('health',{}).get('value');bar=raw.get('health_bar_evidence',{}).get('active_candidate')
        visual=raw.get('card_visual',{})
        context=live and identity_ok and raw.get('special_state_unresolved') is not True
        eligible=context and not isinstance(hp,bool) and hp in (None,0) and bar is False and not (visual.get('accepted') and visual.get('calibration_id'))
        positive=eligible and raw.get('death_card') is True
        bridge=(eligible and not positive and before.get('chain',{} ) is not None and
            before.get('chain',{}).get('value')=='dead' and s.get('last_positive') is not None and
            pts-s['last_positive']<=self.proxy_gap_ms)
        if bridge:
            p['chain']=before['chain']
            s['previous_positive']=False;s['last_input']=pts;self.support[uid]=s
            result['reason']='short_proxy_gap_kept_internal'
        elif positive:
            first=p['chain']['first'] if p.get('chain') else None
            if first!=s.get('first') or first is None:s=dict(first=first,credit_ms=0)
            elif s.get('previous_positive'):
                s['credit_ms']=s.get('credit_ms',0)+pts-s['last_input']
            s.update(last_positive=pts,last_input=pts,previous_positive=True)
            self.support[uid]=s
            required=self.policy.cold_dead_ms if before.get('known') is None else self.policy.min_span_ms
            if result['value']=='dead' and s['credit_ms']<required-1e-5:
                # super() may pass its span gate; gaps cannot contribute elapsed support.
                for key in ('known','segment','change','confirmed_at','last_clear'):p[key]=before.get(key)
                result=dict(value='unknown',internal_state='transition',reason='waiting_for_observed_positive_support',
                    confirmed_at_ms=None,change_interval_ms=None,confidence=None)
        else:
            self.support.pop(uid,None)
        result.update(experimental_proxy_gap=True,proxy_gap_ms=self.proxy_gap_ms,
            observed_positive_support_ms=self.support.get(uid,{}).get('credit_ms',0))
        return result
