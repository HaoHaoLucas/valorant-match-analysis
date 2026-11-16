"""Conservative minimap shape proposals. Visibility alone never proves activation."""
from __future__ import annotations
import cv2
import numpy as np
from .vision import project


def proposals(frame, config):
    x,y,w,h=config['rect']
    roi=frame[y:y+h,x:x+w]
    hsv=cv2.cvtColor(roi,cv2.COLOR_BGR2HSV)
    # Team-colored wall strokes, independently of which agent cast them.
    mask=cv2.inRange(hsv,np.array([72,65,100]),np.array([98,255,255]))
    mask|=cv2.inRange(hsv,np.array([0,140,100]),np.array([10,255,255]))
    mask|=cv2.inRange(hsv,np.array([170,140,100]),np.array([179,255,255]))
    lines=cv2.HoughLinesP(mask,1,np.pi/180,threshold=35,minLineLength=45,maxLineGap=8)
    found=[]
    if lines is not None:
        for line in sorted(lines[:,0,:].tolist(),key=lambda p:-np.hypot(p[2]-p[0],p[3]-p[1])):
            a,b=line[:2],line[2:]
            points=project([[a[0]+x,a[1]+y],[b[0]+x,b[1]+y]],config['homography'])
            if points is None:continue
            center=np.mean(points,axis=0).tolist()
            if any(np.linalg.norm(np.array(center)-p['center'])<2 for p in found):continue
            found.append({'category':'wall','geometry':{'kind':'polyline','points':points},
                          'center':center,'method':'observed','score':.45})
    gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    circles=cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,1.0,22,param1=100,param2=24,minRadius=10,maxRadius=28)
    if circles is not None:
        for cx,cy,radius in circles[0]:
            cx,cy,radius=map(float,(cx,cy,radius))
            a,b=int(cx),int(cy)
            if b<5 or a<5 or b+5>=h or a+5>=w:continue
            # Player portraits and mixed/overlapped circles remain unclassified.
            if float(gray[b-4:b+5,a-4:a+5].std())>35:continue
            points=project([[cx+x,cy+y],[cx+radius+x,cy+y]],config['homography'])
            if points is None:continue
            r=float(np.linalg.norm(np.array(points[1])-points[0]))
            if not 1.5<r<8:continue
            found.append({'category':'smoke','geometry':{'kind':'circle','center':points[0],'radius':r},
                          'center':points[0],'method':'inferred','score':.3})
    return found


def track_shapes(samples, *, asset_id, frame_ms, error_ms):
    """Local tracking with finite observation validity and no implied end-of-effect."""
    tracks=[]
    for sample in samples:
        used=set()
        for prop in sample['shapes']:
            possible=[(float(np.linalg.norm(np.array(t['_center'])-prop['center'])),i) for i,t in enumerate(tracks)
                      if i not in used and t['category']==prop['category'] and sample['action_ms']-t['_last']<=450]
            near=min(possible,default=(999,None))
            if near[0]<3:
                index=near[1];track=tracks[index]
            else:
                index=len(tracks)
                track={'id':f"visual-{prop['category']}-{int(sample['video_ms'])}-{len(tracks)}",
                       'category':prop['category'],'ability_id':None,'player_id':None,'cast_id':None,
                       'deployed_ms':None,'activation_state':'unknown','active_intervals':[],
                       'observed_intervals':[],'geometry_frames':[],'evidence':[],
                       'quality':{'status':'candidate','method':prop['method'],'score':prop['score'],
                                  'time_error_ms':error_ms+200+frame_ms,'spatial_error_percent':None,
                                  'reason':'Visible shape proposal; skill identity and activation require review'}}
                tracks.append(track)
            used.add(index)
            evidence={'asset_id':asset_id,'video_ms':sample['video_ms'],'frame_ms':frame_ms}
            at=sample['action_ms'];until=at+200
            if track['observed_intervals'] and at-track['observed_intervals'][-1]['end_ms']<=20:
                track['observed_intervals'][-1]['end_ms']=until
            else:track['observed_intervals'].append({'start_ms':at,'end_ms':until})
            frames=track['geometry_frames']
            if frames and frames[-1]['valid_until_ms']>at:frames[-1]['valid_until_ms']=at
            # Keep movement as keyframes. Each geometry expires across an occlusion.
            if frames and at-frames[-1]['action_ms']<1000 and at-frames[-1]['valid_until_ms']<=20 and near[0]<.3:
                frames[-1]['valid_until_ms']=until
            else:
                frames.append({'action_ms':at,'valid_until_ms':until,'geometry':prop['geometry'],
                               'evidence':evidence,'quality':track['quality'].copy()})
            if not track['evidence']:track['evidence'].append(evidence)
            track['_center']=prop['center'];track['_last']=at
    # Transient single-frame strokes are logged in scan cache, not exposed as skill instances.
    result=[]
    for track in tracks:
        track.pop('_center');track.pop('_last')
        if sum(i['end_ms']-i['start_ms'] for i in track['observed_intervals'])>=500:result.append(track)
    return result
