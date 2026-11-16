"""Native crop geometry and separate texture/ring evidence (OpenCV BGR input)."""
import math
import cv2
import numpy as np


def letterbox(image, size, fill=127):
    if image is None or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError('Nonempty three-channel image required')
    if type(size) is not int or size < 1:
        raise ValueError('Positive target size required')
    h, w = image.shape[:2]
    scale = min(size/w, size/h)
    nw, nh = max(1, round(w*scale)), max(1, round(h*scale))
    left, top = (size-nw)//2, (size-nh)//2
    out = np.full((size, size, 3), fill, dtype=np.uint8)
    out[top:top+nh, left:left+nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, dict(source_size=[w, h], output_size=size, scale_xy=[nw/w, nh/h],
                     padding=[left, top, size-nw-left, size-nh-top])


def agent_crop(frame, center, diameter, *, size=128, context=0.15, grayscale=False):
    """Preserve unprocessed native pixels and geometry, including clipped edges."""
    cx, cy = center
    if not all(math.isfinite(v) for v in (cx, cy, diameter, context)) or diameter <= 0 or context < 0:
        raise ValueError('Invalid crop geometry')
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError('BGR frame required')
    half = diameter*(1+2*context)/2
    x0, y0, x1, y1 = math.floor(cx-half), math.floor(cy-half), math.ceil(cx+half), math.ceil(cy+half)
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if ix0 >= ix1 or iy0 >= iy1:
        raise ValueError('Crop outside source frame')
    native = frame[iy0:iy1, ix0:ix1].copy()
    canvas = np.full((y1-y0, x1-x0, 3), 127, dtype=np.uint8)
    canvas[iy0-y0:iy1-y0, ix0-x0:ix1-x0] = native
    yy, xx = np.indices(canvas.shape[:2])
    radius = np.sqrt((xx+x0-cx)**2 + (yy+y0-cy)**2)/(diameter/2)
    # Inner region fades softly before the colour ring.
    alpha = np.clip((0.82-radius)/0.12, 0, 1)[..., None]
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    if grayscale:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rgb = np.repeat(gray[..., None], 3, axis=2)
    texture = np.rint(rgb*alpha+127*(1-alpha)).astype(np.uint8)
    texture, transform = letterbox(texture, size)
    ring = []
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
    angle = (np.arctan2(yy+y0-cy, xx+x0-cx)+2*np.pi) % (2*np.pi)
    observed = (xx+x0 >= 0) & (xx+x0 < frame.shape[1]) & (yy+y0 >= 0) & (yy+y0 < frame.shape[0])
    annulus = (radius >= .82) & (radius <= 1.05)
    for sector in range(8):
        mask = annulus & (angle >= sector*np.pi/4) & (angle < (sector+1)*np.pi/4)
        visible = mask & observed & (hsv[..., 1] > 100) & (hsv[..., 2] > 100)
        pixels = hsv[visible]
        ring.append(dict(sector=sector, sample_pixels=int(mask.sum()), visible_pixels=len(pixels),
                         hsv_pixels=pixels.tolist()))
    return dict(native_bgr=native, texture_rgb=texture, ring=ring,
                metadata=dict(version='agent-crop-1', requested_box=[x0,y0,x1,y1],
                              native_box=[ix0,iy0,ix1,iy1], center=[cx,cy], diameter=diameter,
                              context=context, grayscale=grayscale, transform=transform))


def hud_card(image, name_box, *, size=224):
    """Mask the configured name region before retaining full-card colour/structure."""
    if image is None or image.ndim != 3:
        raise ValueError('Card image required')
    x, y, w, h = name_box
    if any(type(v) is not int for v in name_box) or min(x, y) < 0 or min(w, h) <= 0 or x+w > image.shape[1] or y+h > image.shape[0]:
        raise ValueError('Name mask outside card')
    masked = image.copy()
    masked[y:y+h, x:x+w] = 127
    output, transform = letterbox(cv2.cvtColor(masked, cv2.COLOR_BGR2RGB), size)
    return output, dict(version='hud-card-crop-1', name_box=list(name_box), transform=transform)
