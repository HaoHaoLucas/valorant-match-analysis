"""Read the broadcast round label / action clock without trusting website ordering."""
from __future__ import annotations

import re
import cv2


class HeaderReader:
    def __init__(self):
        from paddleocr import PaddleOCR
        self.engine=PaddleOCR(lang='en',device='cpu',enable_mkldnn=False,use_doc_orientation_classify=False,
            use_doc_unwarping=False,use_textline_orientation=False,
            text_detection_model_name='PP-OCRv5_mobile_det',text_recognition_model_name='en_PP-OCRv5_mobile_rec')

    def read(self,frame):
        if frame.shape[:2] != (1080, 1920):
            frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR)
        image=cv2.resize(frame[5:72,780:1150],None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
        result=list(self.engine.predict(image))[0].json['res']
        text=' '.join(t for t,s in zip(result['rec_texts'],result['rec_scores']) if s>=.8).upper()
        rnd=re.search(r'ROUND\s+(\d{1,2})(?![\d:])\b',text)
        clock=re.search(r'(\d):([0-5]\d)',text)
        scores={}
        for value,score,polygon in zip(result['rec_texts'],result['rec_scores'],result['rec_polys']):
            if score<.8 or not re.fullmatch(r'\d{1,2}',value):continue
            x=sum(p[0] for p in polygon)/len(polygon)
            if x<230:scores['left']=int(value)
            elif x>850:scores['right']=int(value)
        number=int(rnd[1]) if rnd else None
        if ('OVERTIME' in text or 'ROUND' in text) and len(scores)==2:
            number=scores['left']+scores['right']+1
        return {'round_num':number,'scores':scores,
                'clock_seconds':int(clock[1])*60+int(clock[2]) if clock else None,'text':text}
