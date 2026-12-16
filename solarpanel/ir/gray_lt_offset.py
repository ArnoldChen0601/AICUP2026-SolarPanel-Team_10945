"""Shift the left and top edges of gray IR ``solar_panel`` quadrilaterals outward by 0.2 or 0.1 px.

The shift sizes come from a leave-one-flight-out selection on Training (docs/method.md, section 7.3).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from solarpanel.common.palette import is_pseudo_colour
from solarpanel.geometry import mask_vertex, polygons


DELTA_SMALL = 0.2       # px, quadrilaterals with a short side < SMALL_SHORT_SIDE
DELTA_LARGE = 0.1       # px, the others
SMALL_SHORT_SIDE = 32.0  # px, shorter side of cv2.minAreaRect
BORDER_GUARD = 1.5      # px: an edge whose midpoint is closer than this to the frame border (x if steep, else y) stays
MAX_MOVE = 1.5          # px: a quadrilateral that would move a vertex farther stays


def offset_quad(points, size) -> tuple[list | None, dict]:
    """Move left edge lines by -d in x and top edge lines by -d in y; returns (ring, info), ring None if unchanged."""
    W, H = size
    p = np.asarray(points, float)
    if p.shape != (4, 2) or not mask_vertex.is_strictly_convex(p):
        return None, dict(status='not_quad', edges=0, small=False)
    short = float(min(cv2.minAreaRect(p.astype(np.float32))[1]))
    small = short < SMALL_SHORT_SIDE
    d = DELTA_SMALL if small else DELTA_LARGE
    lines, n = [], 0
    for e in range(4):
        a, t, _, _ = mask_vertex.edge_frame(p, e)
        side, steep = mask_vertex.edge_side(p, e)
        mid = (p[e] + p[(e + 1) % 4]) / 2
        border = ((steep and min(mid[0], W - mid[0]) < BORDER_GUARD)
                  or ((not steep) and min(mid[1], H - mid[1]) < BORDER_GUARD))
        if side in ('L', 'T') and not border:
            a = a + (np.array([-d, 0.0]) if side == 'L' else np.array([0.0, -d]))
            n += 1
        lines.append((a, t))
    info = dict(status='moved', edges=n, small=bool(small), short=short)
    if not n:
        return None, dict(info, status='no_edge')
    new = [polygons.line_intersection(lines[i - 1], lines[i]) for i in range(4)]
    if any(v is None for v in new):
        return None, dict(info, status='degenerate')
    new = np.array(new)
    if not mask_vertex.is_strictly_convex(new) or float(np.linalg.norm(new - p, axis=1).max()) > MAX_MOVE:
        return None, dict(info, status='guard')
    return polygons.output_ring(new, (W, H)), info


def apply(view, built: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Apply ``offset_quad`` to the ``solar_panel`` objects of the gray IR frames; returns (new dict, report)."""
    view = Path(view)
    out = dict(built)
    report = dict(frames=0, frames_changed=0, objects_moved=0, edges_moved=0, small_objects=0,
                  guard=0, not_quad=0, no_edge=0, max_move=0.0)
    for key in sorted(k for k in built if '/IR/' in k):
        if is_pseudo_colour(view / key):
            continue
        with Image.open(view / key) as image:
            size = image.size
        report['frames'] += 1
        objects, changed = [], False
        for o in built[key]:
            if o.get('label') != 'solar_panel':
                objects.append(o)
                continue
            new, info = offset_quad(o['points'], size)
            if new is None:
                if info['status'] in ('not_quad', 'no_edge', 'guard'):
                    report[info['status']] += 1
                objects.append(o)
                continue
            old = np.asarray(o['points'], float)
            report['objects_moved'] += 1
            report['edges_moved'] += info['edges']
            report['small_objects'] += int(info['small'])
            if np.asarray(new).shape == old.shape:
                report['max_move'] = max(report['max_move'], float(np.abs(np.asarray(new) - old).max()))
            objects.append(dict(o, points=new))
            changed = True
        if changed:
            out[key] = objects
            report['frames_changed'] += 1
    report['max_move'] = round(report['max_move'], 3)
    return out, report
