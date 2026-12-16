"""Refit the gray-frame local-peak model from Training and compare it with solarpanel/assets/hotspot_local_peak.json.

    python scripts/fit_hotspot_local_peak.py [--view inputs/view] [--output FILE]

Every Training IR polygon is one sample: the seven local-peak features of ``hotspot_relabel.feats`` on its frame's luma,
with the eight nearest polygons of the frame as neighbours; the target is ``hotspot``. The views linked into one track
(``tracks.module_tracks``, computed within each flight fold of ``hotspot_relabel.FLIGHT_FOLDS``) share one unit of
weight, a view in no track is a unit of its own, and the hotspot class is weighted to the same total as the other. The features go through
``hotspot_relabel.transform`` and a StandardScaler, then a scikit-learn LogisticRegression (C = 1) is fitted. The
relabel threshold ``hotspot_relabel.TAU`` is not refitted here.

Prints the largest difference to the shipped file and exits 1 above 1e-9. Writes nothing unless ``--output`` names a
file other than the shipped one, which then receives the refit in the shipped format. Needs scikit-learn, which the
pipeline itself does not use.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solarpanel.ir import hotspot_relabel as H  # noqa: E402
from solarpanel.common import tracks as common_tracks  # noqa: E402
from solarpanel.ir import state as ir_state  # noqa: E402
from solarpanel.common.data import luma  # noqa: E402
from solarpanel.common.paths import FULL_VIEW_ROOT  # noqa: E402


def training_table(view: Path):
    """Samples in the order fold -> scene -> polygon: (raw features, hotspot target, unit weight, flight group)."""
    with open(Path(view) / 'supplement' / 'train_groups.csv', newline='', encoding='utf-8') as handle:
        group = {r['frame_id'].replace('train_', ''): r['group'] for r in csv.DictReader(handle)}
    features, hot, units, groups = [], [], [], []
    for name, fold in H.FLIGHT_FOLDS.items():
        records = [dict(r, group=group[s]) for s in sorted(s for s, g in group.items() if g in fold) for r in ir_state._train_records(view, s)]
        tracks = common_tracks.module_tracks(records)
        unit_of = {i: f'{name}:t{j}' for j, t in enumerate(tracks) for i in t}
        by_scene: dict[str, list[int]] = {}
        for i, r in enumerate(records):
            by_scene.setdefault(r['image_id'], []).append(i)
        raw = np.zeros((len(records), 7))
        for scene, idx in by_scene.items():
            gray = luma(np.asarray(Image.open(Path(view) / 'train/IR/image' / f'train_{scene}.jpg').convert('RGB'))).astype(np.float32)
            polys = [records[i]['points'] for i in idx]
            raw[idx] = H.feats(gray, polys, H.neighbours(polys))
        features.append(raw)
        hot += [r['state_target'] for r in records]
        units += [unit_of.get(i, f'{name}:v{i}') for i in range(len(records))]
        groups += [r['group'] for r in records]
    _, inverse, count = np.unique(np.array(units), return_inverse=True, return_counts=True)
    return np.vstack(features), np.array(hot), 1.0 / count[inverse], np.array(groups)


def fit(view: Path) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    raw, y, w, groups = training_table(view)
    X = H.transform(raw)
    scaler = StandardScaler().fit(X)
    weights = w.copy()
    weights[y == 1] *= weights[y == 0].sum() / weights[y == 1].sum()
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(scaler.transform(X), y, sample_weight=weights)
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), coef=clf.coef_.tolist(), intercept=clf.intercept_.tolist(),
                samples=int(len(y)), hotspots=int(y.sum()), groups=sorted(set(groups.tolist())),
                features=['p99-med', 'p99-p90', 'smoothed max-med', 'peak area fraction', 'p99-neighbour med', 'med-neighbour med', 'f1-neighbour f1'])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--view', type=Path, default=FULL_VIEW_ROOT)
    parser.add_argument('--output', type=Path, help='also write the refit to this file (not the shipped one)')
    args = parser.parse_args()
    if args.output and args.output.exists() and args.output.samefile(H.ASSET):
        parser.error('--output must not be the shipped file')
    model = fit(args.view)
    stored = json.loads(H.ASSET.read_text(encoding='utf-8'))
    worst = max(float(np.max(np.abs(np.asarray(model[k], float) - np.asarray(stored[k], float)))) for k in ('mean', 'scale', 'coef', 'intercept'))
    print(f'samples {model["samples"]}, hotspots {model["hotspots"]}; largest difference to {H.ASSET}: {worst:.3e}')
    if args.output:
        args.output.write_text(json.dumps(model, indent=1) + '\n', encoding='utf-8')
        print('wrote', args.output)
    raise SystemExit(0 if worst <= 1e-9 else 1)


if __name__ == '__main__':
    main()
