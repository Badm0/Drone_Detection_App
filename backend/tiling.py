"""Optional tiled inference for frames where objects are small at full size.

The frame is split into a grid of overlapping square tiles and the shared
model is run once per tile.  Every box is mapped back into the original
coordinate space.  A box that touches an *interior* tile border is a partial
object -- the model only saw half of it -- so it is discarded; a box that
touches the outer image border is kept.  Surviving boxes are de-duplicated
with a greedy IoU pass so one object spanning several tiles is reported once.

``predict_fn`` receives a BGR crop and returns
``[(x1, y1, x2, y2, conf, cls), ...]`` in crop coordinates.
"""
from __future__ import annotations

from .refine import _iou


def _axis_starts(length: int, tile: int, step: int) -> list[int]:
    """Start offsets along one axis, always including a final full tile."""
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _tile_grid(width: int, height: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Return ``(x0, y0, tile_w, tile_h)`` for every tile covering the frame."""
    tile = max(1, int(tile))
    step = max(1, int(round(tile * (1.0 - float(overlap)))))
    xs = _axis_starts(width, tile, step)
    ys = _axis_starts(height, tile, step)
    return [
        (x, y, min(tile, width - x), min(tile, height - y))
        for x in xs
        for y in ys
    ]


def _cut_by_interior_border(box, tw: int, th: int, x0: int, y0: int,
                            width: int, height: int, eps: float = 1e-6) -> bool:
    """True when a box is clipped by a tile edge that is not the image edge."""
    px1, py1, px2, py2 = box
    if px1 <= eps and x0 > 0:
        return True
    if px2 >= tw - eps and x0 + tw < width:
        return True
    if py1 <= eps and y0 > 0:
        return True
    if py2 >= th - eps and y0 + th < height:
        return True
    return False


def _merge(detections: list[tuple], iou_threshold: float = 0.5) -> list[tuple]:
    """Greedy class-agnostic de-duplication, highest confidence first."""
    kept: list[tuple] = []
    for det in sorted(detections, key=lambda d: d[4], reverse=True):
        if all(_iou(det[:4], other[:4]) < iou_threshold for other in kept):
            kept.append(det)
    return kept


def tiled_predict(img: np.ndarray, predict_fn, tile: int = 640,
                  overlap: float = 0.2, merge_iou: float = 0.5) -> list[tuple]:
    """Run ``predict_fn`` on overlapping tiles and merge the results.

    Returns ``[(x1, y1, x2, y2, conf, cls), ...]`` in original-image
    coordinates, ordered by descending confidence.
    """
    height, width = img.shape[:2]
    overlap = min(max(float(overlap), 0.0), 0.9)
    detections: list[tuple] = []
    for x0, y0, tw, th in _tile_grid(width, height, tile, overlap):
        crop = img[y0:y0 + th, x0:x0 + tw]
        if crop.size == 0:
            continue
        for box in predict_fn(crop) or ():
            px1, py1, px2, py2, conf, cls = box
            if px2 <= px1 or py2 <= py1:
                continue
            if _cut_by_interior_border((px1, py1, px2, py2), tw, th, x0, y0, width, height):
                continue
            detections.append((
                float(min(max(x0 + px1, 0.0), width)),
                float(min(max(y0 + py1, 0.0), height)),
                float(min(max(x0 + px2, 0.0), width)),
                float(min(max(y0 + py2, 0.0), height)),
                float(conf),
                int(cls),
            ))
    return _merge(detections, merge_iou)
