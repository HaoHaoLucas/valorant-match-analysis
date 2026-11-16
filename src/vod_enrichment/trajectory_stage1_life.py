"""Explicit experimental v1 integration; online observations remain immutable."""
from copy import deepcopy
from pathlib import Path

from .hud_life_state import VisualLifeTracker
from .hud_life_offline import backfill


class CardLife:
    def __init__(self, options, layout, device):
        import torch
        import torchvision
        from .trajectory_stage1 import read, pin
        self.torch = torch
        self.device = device if device != '0' else 'cuda:0'
        folder = Path(options['candidate'])
        candidate = read(folder/'candidate.json')
        if pin(folder/'best.pt')['sha256'] != candidate['weights_sha256']:
            raise ValueError('Life model weights changed')
        if pin(layout)['sha256'] != options['layout_sha256']:
            raise ValueError('Life model layout changed')
        self.layout = read(layout)
        self.model = torchvision.models.resnet18(weights=None)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, 2)
        self.model.load_state_dict(torch.load(folder/'best.pt', map_location='cpu', weights_only=True)['state_dict'])
        self.model.eval().to(self.device)
        self.mean = torch.tensor([.485,.456,.406])[:,None,None]
        self.std = torch.tensor([.229,.224,.225])[:,None,None]
        self.trackers = {}
        self.bindings = {}

    def observe(self, frame, reading, slots):
        from .hud_information import native_regions
        from .recognition_crops import hud_card
        torch = self.torch
        active = reading.get('layout') == 'active'
        current = {s['slot_index']: (s.get('player_uid'), (s.get('slot_binding') or {}).get('start_ms')) for s in slots}
        # Any slot discontinuity closes the affected temporal chains.
        for index in set(self.bindings) | set(current):
            if self.bindings.get(index) != current.get(index) or not active:
                old = self.bindings.get(index)
                if old:
                    self.trackers.pop(old[0], None)
                new = current.get(index)
                if new:
                    self.trackers.pop(new[0], None)
        self.bindings = current if active else {}
        scores = {}
        if active and slots:
            tensors = []
            for s in slots:
                b = native_regions(self.layout, 'active', s['slot_index'], frame.shape)
                x,y,w,h = b['card']; nx,ny,nw,nh = b['player_name']
                rgb,_ = hud_card(frame[y:y+h,x:x+w], [nx-x,ny-y,nw,nh])
                tensors.append((torch.from_numpy(rgb).permute(2,0,1).float()/255-self.mean)/self.std)
            with torch.inference_mode():
                values = self.model(torch.stack(tensors).to(self.device)).softmax(1).cpu().tolist()
            scores = {s['slot_index']: value for s,value in zip(slots,values)}
        for s in slots:
            s['legacy_online'] = deepcopy(s.get('temporal_evidence', {'value':'unknown'}))
            uid = s.get('player_uid')
            cue = deepcopy(s['raw'])
            cue.pop('card_visual', None)
            if s['slot_index'] in scores:
                prob = scores[s['slot_index']]
                state = ('alive_visible','dead_visible')[int(prob[1]>prob[0])]
                cue['card_visual'] = dict(state=state, accepted=True,
                    calibration_id='EXPERIMENT_ONLY_NOT_CALIBRATED')
                s['v1_visual'] = dict(state=state, scores=prob, calibrated=False)
            tracker = self.trackers.setdefault(uid, VisualLifeTracker()) if uid else VisualLifeTracker()
            result = tracker.observe(uid, None, reading['video_ms'], cue, active,
                identity_ok=s.get('identity_status')=='assigned')
            result['experimental_uncalibrated'] = True
            if result.get('reason') == 'calibrated_card_and_temporal_support':
                result['reason'] = 'experimental_argmax_and_shared_temporal_support'
            s['v1_online'] = result
            s.update(life_state=result['value'], temporal_evidence=deepcopy(result))


def offline_rows(rows):
    """Apply existing same-candidate backfill without overwriting online evidence."""
    clip = dict(observations=[dict(video_ms=r['video_ms'], slots=[dict(
        slot_index=s['slot_index'], player_uid=s.get('player_uid'),
        results={'v1': s['v1_online']}) for s in r['hud_life']['slots']]) for r in rows])
    revised, count = backfill(clip, 'v1')
    for row, obs in zip(rows, revised['observations']):
        for slot, result in zip(row['hud_life']['slots'], obs['slots']):
            offline = result['offline_results']['v1']
            slot['v1_offline'] = deepcopy(offline)
            slot.update(life_state=offline['value'], temporal_evidence=deepcopy(offline),
                        life_source='experimental_v1_offline')
    return count
