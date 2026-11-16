"""Field-level HUD observations with lossless native evidence and separate semantics.

This adapter accepts video-only FullReader candidates. It never loads replay,
human reference labels, source discovery, or an agent's hardcoded skill costs.
"""
from copy import deepcopy
import hashlib
import math
from pathlib import Path

import cv2

from .hud_slot_binding import SlotBindings
from .hud_full_state import LifeTracker
from .recognition_crops import hud_card
from .recognition_review import read,sha

VERSION='hud-information-1'


def native_regions(config,layout,index,shape):
    """Full-frame x/y/w/h. Source images are never mirrored or stretched."""
    if layout not in ('active','preround'):return {}
    width,height=config['native_size']
    if shape[:2]!=(height,width):return {}
    key='player_info_preround' if layout=='preround' else 'player_info'
    localkey='individual_player_info_preround' if layout=='preround' else 'individual_player_info'
    base=config['regions'][key];right=index>=5
    x=width-base['x']-base['width'] if right else base['x']
    y=base['y']+index%5*(base['individual_height']+base['offset'])
    out={'card':[x,y,base['width'],base['individual_height']]}
    local=config['regions'][localkey]
    for field in local:
        # Upstream visual ability counts swap slots 1/3 on the right. Preserve
        # this physical display ordering without claiming an ability identity.
        configured={'ability_1':'ability_3','ability_3':'ability_1'}.get(field,field) if right else field
        r=local[configured];rx=base['width']-r['x']-r['width'] if right else r['x']
        out[field]=[x+rx,y+r['y'],r['width'],r['height']]
    if layout=='active':
        rx=base['width']-310 if right else 60
        out['health_bar']=[x+rx,y+37,250,7]
    if 'weapon' in out:
        wx,wy,ww,wh=out['weapon']
        out['weapon_icon']=[wx,wy-5,ww,32] if layout=='active' else [wx,wy,ww,wh]
    for field,(rx,ry,rw,rh) in out.items():
        if min(rx,ry)<0 or min(rw,rh)<=0 or rx+rw>width or ry+rh>height:
            raise ValueError(f'Invalid HUD region: {field}')
    return out


class NativeEvidence:
    """Content-addressed lossless PNGs; descriptors keep frame PTS and geometry."""
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.cache={}

    def save(self,image,*,box,pts,asset_id,role,derived=False,transform=None):
        digest=hashlib.sha256(str((image.shape,str(image.dtype))).encode()+image.tobytes()).hexdigest()
        if digest not in self.cache:
            path=self.root/'pixels'/digest[:2]/(digest+'.png');path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                existing=cv2.imread(str(path))
                if existing is None or existing.shape!=image.shape or existing.tobytes()!=image.tobytes():
                    raise ValueError('Evidence blob drift')
            elif not cv2.imwrite(str(path),image):raise OSError(path)
            self.cache[digest]=dict(path=str(path.resolve()),image_sha256=sha(path),pixel_digest=digest)
        return dict(self.cache[digest],box_px=box,video_ms=pts,asset_id=asset_id,role=role,
            native=not derived,transform=transform)

    def capture(self,frame,regions,pts,asset_id,*,death_input=False):
        result={}
        for name,(x,y,w,h) in regions.items():
            result[name]=self.save(frame[y:y+h,x:x+w].copy(),box=[x,y,w,h],pts=pts,asset_id=asset_id,role=name)
        if death_input and 'card' in regions and 'player_name' in regions:
            x,y,w,h=regions['card'];nx,ny,nw,nh=regions['player_name']
            rgb,transform=hud_card(frame[y:y+h,x:x+w],[nx-x,ny-y,nw,nh])
            result['death_model_input']=self.save(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),box=regions['card'],pts=pts,
                asset_id=asset_id,role='death_model_input',derived=True,transform=transform)
        return result


def integer_candidate(reading,minimum,maximum):
    value=reading.get('value')
    if value is None:return None,reading.get('reason') or 'reader_returned_no_value'
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or int(value)!=value:
        return None,'invalid_numeric_candidate'
    if not minimum<=value<=maximum:return None,'numeric_candidate_out_of_range'
    return int(value),None


def field(value,reason,*,pts,asset_id,index,player_uid,crop,method,version,score=None,visual=None,temporal=None):
    return dict(value=value,status='unknown' if value is None else 'candidate',unknown_reason=reason if value is None else None,
        player_uid=player_uid,slot_index=index,video_ms=pts,asset_id=asset_id,crop=crop,
        reader_method=method,reader_version=version,raw_score=score,validation='not_independently_validated',
        model_version=version,
        visual=deepcopy(visual),temporal=deepcopy(temporal))


class HudInformation:
    def __init__(self,layout,roster,evidence_dir,*,reader=None,life_policy='visual',
                 exact_name_candidate=True,aliases=None,asset_id=None,round_uid=None,death_input=False,
                 semantic_config=None,game_version=None):
        if not asset_id:raise ValueError('Source asset_id is required')
        from .valoscribe_backend import lock_data
        self.layout_path=Path(layout);self.config=read(layout);self.layout_sha256=sha(layout)
        self.candidate_version='valoscribe:'+lock_data()['commit']
        self.reader=reader;self.evidence=NativeEvidence(evidence_dir);self.life_policy=life_policy
        self.aliases=aliases or {};self.asset_id=asset_id;self.round_uid=round_uid;self.last_pts=None
        self.bindings=SlotBindings(roster,allow_exact_name_only=exact_name_candidate)
        self.life=LifeTracker(policy=life_policy);self.death_input=death_input
        from .hud_resources import ResourceSemantics
        self.semantics=ResourceSemantics(semantic_config,self.layout_sha256,game_version) if semantic_config else None

    def read(self,frame,pts,*,force_ocr=False):
        if self.reader is None:raise ValueError('Live reading requires an explicit FullReader')
        return self.observe(frame,self.reader.read(frame,pts,force_ocr=force_ocr))

    def observe(self,frame,reading):
        if frame.ndim!=3 or frame.shape[2]!=3 or frame.dtype.name!='uint8':
            raise ValueError('Native uint8 BGR source frame required')
        pts=reading['video_ms']
        if isinstance(pts,bool) or not isinstance(pts,(int,float)) or not math.isfinite(pts) or pts<0:
            raise ValueError('Finite source PTS required')
        if self.last_pts is not None and pts<=self.last_pts:raise ValueError('Source PTS must strictly increase')
        self.last_pts=pts
        layout=reading.get('layout','unverified')
        if list(frame.shape[1::-1])!=self.config['native_size']:layout='unsupported_resolution'
        fresh=deepcopy(reading);fresh['layout']=layout
        for raw in fresh.get('slots',[]):
            name=raw.get('name',{})
            if name.get('observed_at_ms')!=pts:raw['name']={'value':None,'reason':'ocr_not_fresh'}
            elif name.get('value'):
                raw['name']['value']=self.aliases.get(name['value'].casefold(),{}).get('canonical',name['value'])
        assigned=self.bindings.observe(fresh)
        slots=[]
        for index in range(10):
            raw=reading.get('slots',[])[index] if index<len(reading.get('slots',[])) else {}
            regions=native_regions(self.config,layout,index,frame.shape)
            crops=self.evidence.capture(frame,regions,pts,self.asset_id,death_input=self.death_input and layout=='active')
            binding=assigned[index] if index<len(assigned) else None
            uid=binding['player_uid'] if binding else None
            visible=layout in ('active','preround')
            def make(value,reason,name,method,version='hud-field-adapter-1',score=None,visual=None,temporal=None):
                return field(value if visible else None,reason if visible else 'layout_unverified',pts=pts,asset_id=self.asset_id,
                    index=index,player_uid=uid,crop=crops.get(name),method=method,
                    version=self.candidate_version if version=='valoscribe-pinned-adapter-1' else version,score=score,visual=visual,temporal=temporal)
            fields={}
            fields['identity']=make(uid,'stable_identity_unresolved','player_name','video_name_agent_interval',
                version='hud-slot-binding-1',score=raw.get('name',{}).get('score'),visual=raw.get('name'),temporal=binding)
            numeric={}
            for name,maximum in [('health',100),('armor',50),('credits',9000)]:
                candidate=raw.get(name,{})
                value,reason=integer_candidate(candidate,0,maximum)
                # The current active HP/armor readers do not support buy HUD.
                if layout!='active' and name in ('health','armor'):value,reason=None,'numeric_reader_not_applicable_to_layout'
                numeric[name]=value
                fields[name]=make(value,reason,name,'template_digits' if name!='credits' else 'paddle_numeric_roi',
                    version='valoscribe-pinned-adapter-1' if name!='credits' else 'PP-OCRv5-mobile-en:cached-producer-weight-hash-unavailable',score=candidate.get('score'),visual=candidate)
                fields[name]['temporal']=dict(value=value,method='range_validation_only_no_history_fill',reason=reason,support_pts_ms=[pts])
                if candidate.get('display_policy'):
                    fields[name]['reader_method']=candidate['reading_method']
                    fields[name]['reader_version']=candidate['display_policy']['version']
                    fields[name]['semantic_config']=candidate['display_policy']
                if candidate.get('glyph_candidate'):
                    fields[name]['reader_method']=candidate['reading_method']
                    fields[name]['reader_version']=candidate['reader_version']
                    fields[name]['model_version']=candidate['reader_version']
            hp_read=raw.get('health',{})
            fields['health_readability']=make('readable_candidate' if numeric['health'] is not None else None,
                'no_numeric_read_does_not_establish_unreadability','health','numeric_reader_readability_candidate',
                visual=hp_read)
            bar=raw.get('health_bar_evidence',{})
            fields['health_bar']=make(bar.get('active_candidate') if layout=='active' else None,
                'bar_reader_not_applicable','health_bar','bar_geometry_and_glyph_presence',
                version=bar.get('version','unknown'),visual=bar)
            fields['health_bar']['supporting_crops']=[crops.get('health_bar'),crops.get('health')]
            geometry=None
            if layout=='active' and all(bar.get(k) is not None for k in ('run_width_px','run_start_px','vertical_contrast')):
                geometry=bar['run_width_px']>=4 and bar['run_start_px']<=6 and bar['vertical_contrast']>=.4
            fields['health_bar_geometry']=make(geometry,'geometry_measurements_unavailable','health_bar',
                'bar_geometry_without_numeric_glyph_gate',version=bar.get('version','unknown'),visual=bar)
            model=raw.get('card_visual',{})
            fields['card_state']=make(model.get('state'),'dedicated_card_classifier_unavailable','card','dedicated_card_classifier',
                version=model.get('model_version','unavailable'),score=model.get('score'),visual=model)
            fields['death_proxy']=make(raw.get('death_card') if layout=='active' else None,
                'proxy_not_applicable','dead_credits','economic_icon_proxy',version='valoscribe-pinned-adapter-1',
                score=raw.get('death_card_score'),visual=dict(economic_icon_proxy=raw.get('death_card')))
            temporal_raw=deepcopy(raw);temporal_raw['health']={**hp_read,'value':numeric['health']}
            life=self.life.observe(uid,binding.get('agent') if binding else raw.get('agent',{}).get('value'),pts,
                temporal_raw,layout=='active',identity_ok=binding is not None)
            fields['life']=make(None if life['value']=='unknown' else life['value'],life.get('reason'),'card','short_window_life_state',
                version=self.life_policy,score=dict(health=hp_read.get('score'),card=model.get('score'),economic_proxy=raw.get('death_card_score')),
                visual=dict(health=hp_read,health_bar=bar,card_visual=model,
                    economic_proxy=raw.get('death_card')),temporal=life)
            fields['health_life_conflict']=make(bool(numeric['health'] is not None and numeric['health']>0 and
                model.get('state')=='dead_visible') if layout=='active' else None,
                'layout_not_active','health','cross_field_evidence_comparison',
                visual=dict(positive_hp=numeric['health'] is not None and numeric['health']>0,card_candidate=model.get('state')))
            conflicts=[]
            if model.get('state')=='dead_visible':
                if numeric['health'] is not None and numeric['health']>0:conflicts.append('positive_hp_vs_dead_card')
                if bar.get('active_candidate') is True:conflicts.append('active_bar_vs_dead_card')
            fields['life_evidence_conflicts']=make(conflicts,None,'card','cross_field_candidate_diagnostics',
                visual=dict(conflicts=conflicts,card_accepted=model.get('accepted') is True))
            # Physical observations are independent from semantic resource names.
            agent=binding.get('agent') if binding else raw.get('agent',{}).get('value')
            profile,_=self.semantics.resolve(agent,layout,'left' if index<5 else 'right') if self.semantics else (None,None)
            for n in range(1,4):
                name=f'ability_{n}';ability=raw.get('abilities',{}).get(name,{})
                visual=ability.get('raw')
                count=ability.get('charges')
                if visual is None:count=None
                fields[name+'_visible_marks']=make(count,ability.get('reason') or 'visual_marks_unavailable',name,
                    'visual_mark_counter',version='valoscribe-pinned-adapter-1',visual=visual)
                fields[name+'_resource']=make(None,'agent_layout_slot_semantics_unverified',name,
                    'ability_semantic_interpreter',visual=dict(physical_slot=n,observed_marks=count),
                    temporal=dict(ability_id=None,remaining=None,active=None,cooldown_ms=None))
                if self.semantics:
                    value,reason,pin=self.semantics.ability(profile,n,count)
                    fields[name+'_resource']=make(value,reason,name,'ability_semantic_interpreter',visual=visual)
                    fields[name+'_resource']['semantic_config']=pin
                for suffix in ('icon','display_state','numeric_value'):
                    fields[name+'_'+suffix]=make(None,'field_reader_not_implemented',name,'visual_'+suffix+'_reader')
            ultimate=raw.get('ultimate',{})
            fields['ultimate_points']=make(ultimate.get('points'),ultimate.get('reason') or 'ring_points_unavailable',
                'ultimate','visual_ring_counter',visual=ultimate.get('raw'))
            fields['ultimate_required']=make(None,'required_cost_not_visually_verified','ultimate','ultimate_semantic_interpreter')
            fields['ultimate_ready']=make(ultimate.get('ready'),ultimate.get('reason') or 'ready_state_unavailable',
                'ultimate','visual_full_ring_candidate',visual=ultimate.get('raw'))
            if ultimate.get('zero_model') and ultimate.get('points')==0:
                for name in ('ultimate_points','ultimate_ready'):
                    fields[name]['reader_method']='ring_detector_plus_zero_state_resnet18_candidate'
                    fields[name]['reader_version']=ultimate['zero_model']['version']
                    fields[name]['model_version']=ultimate['zero_model']['version']
                    fields[name]['raw_score']=ultimate['zero_model']['scores']
                    fields[name]['visual']=dict(raw_ring=ultimate.get('raw'),zero_model=ultimate['zero_model'])
            if self.semantics:
                required,pin=self.semantics.required(profile)
                fields['ultimate_required']=make(required,'required_cost_version_unverified','ultimate','ultimate_semantic_interpreter')
                fields['ultimate_required']['semantic_config']=pin
            points,reason=integer_candidate({'value':ultimate.get('points')},0,20)
            fields['ultimate_points']['value']=points if visible else None
            if points is None:
                fields['ultimate_points']['status']='unknown'
                fields['ultimate_points']['unknown_reason']=reason if visible else 'layout_unverified'
            ready=ultimate.get('ready')
            if type(ready) is not bool:
                fields['ultimate_ready']['value']=None
                fields['ultimate_ready']['status']='unknown'
                fields['ultimate_ready']['unknown_reason']='ready_state_unavailable'
            required=fields['ultimate_required']['value']
            conflict=points is not None and required is not None and (points>required or
                (type(ready) is bool and ready!=(points==required)))
            fields['ultimate_conflict']=make(conflict,None,'ultimate','points_required_ready_comparison',
                visual=dict(points=points,required=required,ready=ready))
            fields['resource_change_events']=make(None,'resource_event_module_not_implemented','card','resource_event_interpreter')
            from .hud_weapons import WEAPON_IDS
            weapon=raw.get('weapon',{});value=weapon.get('value')
            if type(value) is not str or value not in WEAPON_IDS:value=None
            fields['weapon']=make(value,weapon.get('reason') or 'weapon_reader_unavailable','weapon',
                weapon.get('method','native_weapon_silhouette'),version=weapon.get('version','unavailable'),
                score=weapon.get('score'),visual=weapon)
            fields['weapon']['semantic_config']=weapon.get('config')
            if weapon.get('config',{}).get('roi')=='weapon_icon':
                fields['weapon']['crop']=crops.get('weapon_icon')
            fields['weapon_display_state']=make(weapon.get('display_state'),'weapon_reader_unavailable','weapon',
                'weapon_display_observation',version=weapon.get('version','unavailable'),visual=weapon)
            slots.append(dict(slot_index=index,screen_side='left' if index<5 else 'right',player_uid=uid,agent=agent,
                team_uid=binding.get('team_uid') if binding else None,card=crops.get('card'),crops=crops,fields=fields))
        return dict(schema_version=VERSION,asset_id=self.asset_id,round_uid=self.round_uid,video_ms=pts,
            layout=dict(value=layout,layout_sha256=self.layout_sha256),slots=slots,
            producer=dict(module_version=VERSION,base_readers=self.candidate_version),
            policy=dict(life=self.life_policy,field_semantics='visual_candidates_separate_from_meaning'),
            independent_acceptance=False)
