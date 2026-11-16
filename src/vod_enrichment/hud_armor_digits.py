"""Opt-in native armor glyph candidate. No labels, replay, or source IDs at inference."""
from copy import deepcopy
from pathlib import Path
import cv2
import numpy as np
from .recognition_review import sha

VERSION='armor-segmented-glyphs-1'
LAYOUT_SHA256='5eb7f8f6855314dae5c6cc7530b6b3ac4b7105146aa8fcdbcb6a4c86e96948eb'


class ArmorGlyphReader:
    def __init__(self, dependency, layout_sha256):
        self.layout_sha256=layout_sha256
        directory=Path(dependency)/'src/valoscribe/templates/health_digits'
        self.templates={};self.pins={}
        for digit in range(10):
            path=directory/f'{digit}.png';image=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if image is None:raise ValueError('Missing pinned digit template')
            yy,xx=np.where(image>127)
            self.templates[str(digit)]=image[yy.min():yy.max()+1,xx.min():xx.max()+1]
            self.pins[str(digit)]=sha(path)

    def refine(self, base, image, *, phase, card_visible):
        result=deepcopy(base)
        if (self.layout_sha256!=LAYOUT_SHA256 or phase!='active' or not card_visible
                or image.shape!=(32,40,3) or image.dtype!=np.uint8):return result
        # Exclude the shield outline. Both sides preserve upright text in the
        # native crop; right-side pixels must not be mirrored for this reader.
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)[7:25,7:33]
        binary=(gray>180).astype(np.uint8)
        _,_,stats,_=cv2.connectedComponentsWithStats(binary)
        boxes=[(int(x),int(y),int(w),int(h)) for x,y,w,h,area in stats[1:]
               if h>=5 and area>=5]
        if not 1<=len(boxes)<=2:return result  # A blank crop is not numeric zero.
        boxes.sort()
        if any(not(3<=w<=10 and 7<=h<=14) for x,y,w,h in boxes):return result
        if len(boxes)==2 and (abs(boxes[0][1]-boxes[1][1])>2 or
                not 0<=boxes[1][0]-boxes[0][0]-boxes[0][2]<=5):return result
        digits=[];observations=[]
        for x,y,w,h in boxes:
            glyph=np.clip((gray[y:y+h,x:x+w].astype(float)-100)/155,0,1)
            ranking=[]
            for digit,template in self.templates.items():
                resized=cv2.resize(glyph,(template.shape[1],template.shape[0]),interpolation=cv2.INTER_CUBIC)
                score=float(np.corrcoef(resized.ravel(),template.ravel())[0,1])
                if np.isfinite(score):ranking.append((score,digit))
            if not ranking:return result
            ranking.sort(reverse=True);digits.append(ranking[0][1])
            observations.append(dict(box_px=[x+7,y+7,w,h],ranking=[dict(digit=d,score=s) for s,d in ranking]))
        value=int(''.join(digits))
        if not 0<=value<=50:return result
        result.update(value=value,score=None,reason=None,reading_method='native_segmented_armor_glyphs',
            reader_version=VERSION,original_numeric_reading=deepcopy(base),
            glyph_candidate=dict(version=VERSION,templates_sha256=self.pins,observations=observations,
                confidence_policy='uncalibrated_argmax_development_only',accepted=False))
        return result
