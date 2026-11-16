"""Side-card weapon silhouette candidates; Chamber weapons belong to skills."""
from pathlib import Path
import cv2
import numpy as np
from .recognition_review import read,sha

CONFIG=Path(__file__).with_name('hud_weapon_classes.json')
POLICY_PATH=Path(__file__).with_name('hud_weapon_reader_policy.json')
POLICY=read(POLICY_PATH)
VERSION=POLICY['version']
WEAPON_IDS=frozenset(x['id'] for x in read(CONFIG)['classes'])


def normalized(mask):
    y,x=np.where(mask>0)
    if not len(y):return None
    crop=mask[y.min():y.max()+1,x.min():x.max()+1]
    scale=min(96/crop.shape[1],32/crop.shape[0])
    w,h=max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale))
    result=np.zeros((36,100),np.uint8)
    result[(36-h)//2:(36-h)//2+h,(100-w)//2:(100-w)//2+w]=cv2.resize(crop,(w,h),interpolation=cv2.INTER_NEAREST)
    return result>0


def segment_weapon(binary):
    """Keep adjacent lateral fragments without adding pixels or chaining to text."""
    _,labels,stats,_=cv2.connectedComponentsWithStats(binary)
    if len(stats)<=1 or max(stats[1:,cv2.CC_STAT_AREA])<6:
        return None,dict(components=[],kept_labels=[])
    main=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    x,y,w,h,area=map(int,stats[main]);kept=[main];observations=[]
    settings=POLICY['component_merge']
    max_gap=max(settings['minimum_gap_px'],w*settings['maximum_gap_width_fraction'])
    for label in range(1,len(stats)):
        rx,ry,rw,rh,ra=map(int,stats[label])
        overlap=max(0,min(y+h,ry+rh)-max(y,ry))
        gap=max(0,max(x,rx)-min(x+w,rx+rw))
        # Compare every fragment only with the original body. This prevents a
        # sequence of white currency glyphs from extending a component chain.
        adjacent=(label!=main and ra>=settings['minimum_area_px'] and rh>=settings['minimum_height_px']
            and (rx+rw<=x or rx>=x+w) and gap<=max_gap
            and overlap/min(h,rh)>=settings['minimum_vertical_overlap'])
        if adjacent:kept.append(label)
        observations.append(dict(label=label,box_px=[rx,ry,rw,rh],area_px=ra,
            retained=label==main or adjacent,main=label==main))
    return np.isin(labels,kept).astype(np.uint8),dict(components=observations,kept_labels=kept)


def local_gray_score(query,alpha):
    """Render an official alpha or verified broadcast feature at subpixel phases."""
    h,w=query.shape
    if h<4 or w<4 or np.std(query)<1:return None
    template=cv2.resize(alpha,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    best=None
    for dy in (-.5,-.25,0,.25,.5):
        for dx in (-.5,-.25,0,.25,.5):
            rendered=cv2.warpAffine(template,np.float32([[1,0,dx],[0,1,dy]]),(w,h))
            scores=[]
            for x0,x1,y0,y1 in ((0,1,0,1),(0,.6,0,.5),(.35,1,.35,1)):
                a=query[int(h*y0):int(h*y1),int(w*x0):int(w*x1)].ravel()
                b=rendered[int(h*y0):int(h*y1),int(w*x0):int(w*x1)].ravel()
                if np.std(a)<1e-6 or np.std(b)<1e-6:break
                scores.append(float(np.corrcoef(a,b)[0,1]))
            if len(scores)!=3:continue
            score=sum(scores)/3
            if best is None or score>best['score']:best=dict(score=score,phase_px=[dx,dy],regions=scores)
    return best


def broadcast_feature(image,side):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    mask,_=segment_weapon(((gray>POLICY['query_gray_threshold'])&
        ((image.max(2).astype(int)-image.min(2).astype(int))<60)).astype(np.uint8))
    if mask is None:raise ValueError('Training template has no visible weapon')
    if side=='left':mask=cv2.flip(mask,1);gray=cv2.flip(gray,1)
    yy,xx=np.where(mask);crop=gray[yy.min():yy.max()+1,xx.min():xx.max()+1]
    low,high=np.percentile(crop,[10,95])
    if high-low<1:raise ValueError('Training template has no contrast')
    return np.clip((crop.astype(float)-low)/(high-low)*255,0,255).astype(np.uint8)


class WeaponReader:
    def __init__(self,assets,layout_sha256):
        self.config=read(CONFIG);self.layout_sha256=layout_sha256
        self.pin=dict(version=VERSION,classes_sha256=sha(CONFIG),assets_sha256=sha(assets),policy_sha256=sha(POLICY_PATH),
            calibration=POLICY['calibration'],independent_acceptance=False,roi='weapon_icon')
        self.templates={};self.alpha_templates={};self.broadcast_templates=[];self.class_info={x['id']:x for x in self.config['classes']}
        bank=read(assets)
        for asset in bank['assets']:
            key=asset['weapon_id']
            if key not in WEAPON_IDS:continue
            if sha(asset['path'])!=asset['sha256']:raise ValueError('Weapon asset drift')
            image=cv2.imread(asset['path'],cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim!=3 or image.shape[2]!=4:raise ValueError('RGBA weapon silhouette required')
            self.templates[key]=normalized((image[:,:,3]>127).astype(np.uint8))
            alpha=image[:,:,3];yy,xx=np.where(alpha>127)
            self.alpha_templates[key]=alpha[yy.min():yy.max()+1,xx.min():xx.max()+1]
        references={}
        for entry in bank.get('broadcast_templates',[]):
            if (entry.get('split')!='train' or entry.get('verified') is not True or entry.get('label_source')!='human_video'
                or entry.get('weapon_id') not in WEAPON_IDS or entry.get('side') not in ('left','right')):
                raise ValueError('Verified training broadcast template required')
            from .recognition_review import check_source
            check_source(entry['map_id'],'train',entry['round_num'])
            path=entry['reference_path']
            if path not in references:
                if sha(path)!=entry['reference_sha256']:raise ValueError('Human template reference drift')
                references[path]=read(path)['references']
            ref=next((r for r in references[path] if (r['asset_id'],r['video_ms'],r['slot_index'])==
                (entry['asset_id'],entry['video_ms'],entry['slot_index'])),None)
            label=(ref or {}).get('labels',{}).get('weapon',{})
            if (label.get('value')!=entry['weapon_id'] or label.get('verified') is not True or label.get('readable') is not True
                or label.get('validity')!='applicable' or label.get('reviewer_type')!='human' or label.get('label_source')!='human_video'
                or label.get('crop_sha256')!=entry['sha256'] or (ref or {}).get('split')!='train'):
                raise ValueError('Template does not match human training label')
            if sha(entry['path'])!=entry['sha256']:raise ValueError('Broadcast template pixels drift')
            image=cv2.imread(entry['path'])
            self.broadcast_templates.append(dict(weapon_id=entry['weapon_id'],gray=broadcast_feature(image,entry['side']),
                source_sha256=entry['sha256'],reference_sha256=entry['reference_sha256']))
        self.pin['human_broadcast_templates']=len(self.broadcast_templates)

    def read(self,image,*,side,phase,card_visible,match_date=None):
        result=dict(value=None,reason='weapon_icon_unreadable',display_state='unreadable',score=None,
            method='native_resolution_weapon_raster_match',version=VERSION,config=self.pin,ranking=[],semantics=self.config['semantics'])
        if (self.layout_sha256!='5eb7f8f6855314dae5c6cc7530b6b3ac4b7105146aa8fcdbcb6a4c86e96948eb'
                or phase not in ('active','preround') or side not in ('left','right') or not card_visible
                or image is None or image.ndim!=3 or not image.size):
            result.update(reason='weapon_card_layout_unsupported',display_state='unsupported_layout');return result
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        binary=((gray>POLICY['query_gray_threshold'])&((image.max(2).astype(int)-image.min(2).astype(int))<60)).astype(np.uint8)
        binary,segmentation=segment_weapon(binary)
        result['segmentation']=segmentation
        if binary is None:
            result.update(reason='weapon_icon_not_visible',display_state='not_displayed');return result
        # Native left icons point right; exported game icons point left.
        if side=='left':binary=cv2.flip(binary,1)
        yy,xx=np.where(binary);mask=binary[yy.min():yy.max()+1,xx.min():xx.max()+1]>0;ranking=[]
        h,w=mask.shape
        for weapon,alpha in self.alpha_templates.items():
            template=cv2.resize(alpha,(w,h),interpolation=cv2.INTER_AREA)>POLICY['template_alpha_threshold']
            ratio=min((alpha.shape[1]/alpha.shape[0])/(w/h),(w/h)/(alpha.shape[1]/alpha.shape[0]))
            score=float(np.logical_and(mask,template).sum()/max(1,np.logical_or(mask,template).sum())*ratio**POLICY['aspect_ratio_exponent'])
            ranking.append(dict(weapon_id=weapon,score=score))
        ranking.sort(key=lambda x:x['score'],reverse=True);result['ranking']=ranking
        if not ranking:return result
        best=ranking[0];result['score']=best['score']
        pair={'classic','bandit'}
        ambiguous=best['score']>=POLICY['minimum_score'] and len(ranking)>1 and best['score']-ranking[1]['score']<POLICY['minimum_margin']
        if ambiguous and {r['weapon_id'] for r in ranking[:2]}==pair:
            # Binary shape must first rule out Sheriff and all other classes.
            outside=max((r['score'] for r in ranking if r['weapon_id'] not in pair),default=0)
            if best['score']-outside>=POLICY['minimum_margin']:
                gray_query=cv2.flip(gray,1) if side=='left' else gray
                gray_query=gray_query[yy.min():yy.max()+1,xx.min():xx.max()+1]
                gray_ranking=[]
                for name in ('classic','bandit','sheriff','ghost','frenzy','shorty'):
                    if name not in self.alpha_templates:continue
                    score=local_gray_score(gray_query,self.alpha_templates[name])
                    if score:score=dict(score,template_source='official_icon')
                    for template in getattr(self,'broadcast_templates',[]):
                        if template['weapon_id']!=name:continue
                        candidate=local_gray_score(gray_query,template['gray'])
                        if candidate and (score is None or candidate['score']>score['score']):
                            score=dict(candidate,template_source='human_training_crop',source_sha256=template['source_sha256'])
                    if score:gray_ranking.append(dict(weapon_id=name,**score))
                gray_ranking.sort(key=lambda r:r['score'],reverse=True)
                members=[r for r in gray_ranking if r['weapon_id'] in pair]
                result['pair_verifier']=dict(ranking=gray_ranking,accepted=False,threshold=POLICY['minimum_margin'],
                    method='global_barrel_grip_gray_25_subpixel_variants',calibrated=False)
                if (len(members)==2 and gray_ranking[0]['weapon_id']==best['weapon_id']==members[0]['weapon_id']
                    and members[0]['score']>=POLICY['minimum_score'] and members[0]['score']-members[1]['score']>=POLICY['minimum_margin']):
                    result.update(value=best['weapon_id'],reason=None,display_state='recognized_candidate')
                    result['pair_verifier']['accepted']=True
                    return result
        if best['score']<POLICY['minimum_score'] or (len(ranking)>1 and best['score']-ranking[1]['score']<POLICY['minimum_margin']):
            result['reason']='weapon_shape_ambiguous_or_other_icon';return result
        introduced=self.class_info[best['weapon_id']].get('introduced_on')
        if introduced and (not match_date or match_date<introduced):
            result.update(reason='weapon_match_version_incompatible',display_state='version_incompatible');return result
        result.update(value=best['weapon_id'],reason=None,display_state='recognized_candidate')
        return result
