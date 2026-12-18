import cv2
import numpy as np


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _enhance(img):
    """Light enhancement AFTER upscaling: conditional CLAHE + mild unsharp."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    if l.std() < 45:  # only if contrast is weak
        l = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(4, 4)).apply(l)
    out = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 1.0)
    return cv2.addWeighted(out, 1.4, blur, -0.4, 0)


def _square_crop(img, box, ctx, min_side=96):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = int(max(max(x2 - x1, y2 - y1) * ctx, min_side))
    side = min(side, H, W)
    x0 = int(min(max(cx - side / 2, 0), W - side))
    y0 = int(min(max(cy - side / 2, 0), H - side))
    return img[y0:y0 + side, x0:x0 + side], x0, y0, side


def make_predict_fn(yolo_model, conf=0.10, imgsz=640):
    """Wrap an ultralytics model: img -> [(x1,y1,x2,y2,conf,cls)]

    ``imgsz`` may be an int (the historical behaviour) or a zero-argument
    callable returning the current size, so callers can hand the live
    setting to the same already-loaded model instance.
    """
    def fn(img):
        size = int(imgsz() if callable(imgsz) else imgsz)
        r = yolo_model.predict(img, conf=conf, imgsz=size, verbose=False)[0]
        return [(*b.xyxy[0].tolist(), float(b.conf[0]), int(b.cls[0]))
                for b in r.boxes]
    return fn


def refine_low_conf(img, dets, predict_fn, thr=0.60, target=640,
                    ctxs=(4, 6), min_gain=0.03, min_iou=0.25):
    """
    dets: [(x1,y1,x2,y2,conf,cls), ...]
    Returns the same list, but weak detections are replaced by a better
    one if the zoomed re-inference really improves confidence.
    """
    out = []
    for d in dets:
        x1, y1, x2, y2, conf, cls = d
        if conf >= thr:
            out.append(d)
            continue
        best = d
        for ctx in ctxs:
            crop, x0, y0, side = _square_crop(img, (x1, y1, x2, y2), ctx)
            scale = target / side
            up = cv2.resize(crop, (target, target), interpolation=cv2.INTER_CUBIC)
            for variant in (up, _enhance(up)):
                for p in predict_fn(variant):
                    px1, py1, px2, py2, pc, pcls = p
                    bx = (x0 + px1/scale, y0 + py1/scale,
                          x0 + px2/scale, y0 + py2/scale)
                    if _iou(bx, (x1, y1, x2, y2)) < min_iou:
                        continue
                    if pc > best[4] + min_gain:
                        best = (*bx, pc, pcls)
        out.append(best)
    return out
