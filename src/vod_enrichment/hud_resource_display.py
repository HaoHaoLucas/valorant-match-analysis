"""Broadcast display semantics explicitly confirmed by the human reviewer."""
from copy import deepcopy
from pathlib import Path
import cv2
from .recognition_review import read,sha


class ArmorDisplayPolicy:
    def __init__(self,layout_sha256):
        path=Path(__file__).with_name('hud_resource_display_policy.json')
        self.config=read(path);self.layout_sha256=layout_sha256
        self.pin=dict(version=self.config['version'],sha256=sha(path),sources=self.config['sources'])

    def apply(self,base,crop,*,phase,card_visible):
        result=deepcopy(base)
        if base.get('value') is not None:return result
        if self.layout_sha256!=self.config['layout_sha256'] or phase!=self.config['phase'] or not card_visible:return result
        if crop.shape!=(32,40,3):return result
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        if gray.max()>=self.config['blank_max_gray']:return result
        result.update(value=0,reason=None,score=None,reading_method='blank_armor_display_means_zero',
            display_policy=self.pin,visual_observation=dict(kind='blank_no_numeric_glyph',max_gray=int(gray.max())),
            original_numeric_reading=deepcopy(base))
        return result
