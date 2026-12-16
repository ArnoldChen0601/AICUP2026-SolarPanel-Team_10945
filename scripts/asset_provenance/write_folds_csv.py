"""Verified destructive rebuild of ZIP-derived data and a single grouped CV map."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Dataset'
OUT = ROOT / 'runs/mainline_grouped_cv_s20260927'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def grouped_folds(rows, fold_count=5, seed=20260927):
    """One greedy grouped assignment using label/count balance, never model scores."""
    import numpy as np
    rng = np.random.default_rng(seed)
    strata = sorted({r['anomaly_stratum'] for r in rows})
    keys = sorted({r['component_id'] for r in rows})
    vectors = {}
    for key in keys:
        group = [r for r in rows if r['component_id'] == key]
        vectors[key] = np.array([len(group),
            *[sum(r['anomaly_stratum'] == s for r in group) for s in strata],
            sum(int(r['eo_crack']) for r in group),
            sum(int(r['ir_hotspot']) for r in group)], dtype=float)
    target = np.stack(list(vectors.values())).sum(0) / fold_count
    target = np.maximum(target, 1.0)
    tie = {k: float(rng.random()) for k in keys}
    order = sorted(keys, key=lambda k: (-float(np.linalg.norm(vectors[k]/target)),tie[k]))
    loads = np.zeros((fold_count,len(target))); assignment = {}
    for key in order:
        v = vectors[key]
        costs = (((loads+v-target)/target)**2 - ((loads-target)/target)**2).sum(1)
        chosen = min(rng.permutation(fold_count).tolist(), key=lambda f: costs[f])
        assignment[key] = chosen; loads[chosen] += v
    return np.array([assignment[r['component_id']] for r in rows],dtype=int)


def rebuild(out=OUT):

    archive = out / 'dataset_rebuild'
    if (archive / 'completed.json').exists():
        raise FileExistsError('Completed dataset rebuild must not be repeated')
    archive.mkdir(parents=True, exist_ok=True)
    official = DATA / 'official_training'
    cv = DATA / 'solar_panel_grouped_cv'
    if official.exists() or cv.exists():
        raise FileExistsError('Fresh extraction/CV paths already exist; inspect before repair')
    old = [DATA / 'solar_panel_dupaware', DATA / 'solar_panel_split']
    for p in old:
        if not p.is_dir() or p.is_symlink():
            raise ValueError(f'Expected real derived directory: {p}')
    manifest = list(csv.DictReader((old[0] / 'manifest.csv').open()))
    edges = list(csv.DictReader((old[0] / 'duplicate_edges.csv').open()))
    assert len(manifest) == 1046 and len(edges) == 1524
    for p in old:
        for f in p.iterdir():
            if f.is_file():
                dest = archive / p.name / f.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
                assert sha(dest) == sha(f)
    zip_path = DATA / '9_16_train_set.zip'
    verified = []
    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() is not None:
            raise ValueError('ZIP CRC verification failed')
        for info in z.infolist():
            path = PurePosixPath(info.filename)
            if path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe ZIP member')
            if info.external_attr >> 16 & 0o170000 == 0o120000:
                raise ValueError('ZIP symlink not permitted')
        members = {name: hashlib.sha256(z.read(name)).hexdigest()
                   for name in z.namelist() if '/train/' in name and not name.endswith('/')}
        assert len(members) == 4184
        for p in old:
            count = 0
            for split in ('train', 'test'):
                for f in (p / split).rglob('*'):
                    if f.is_dir(): continue
                    if f.is_symlink(): raise ValueError(f'Unexpected symlink {f}')
                    relative = f.relative_to(p / split).as_posix()
                    member = '9_16_train_set/train/' + relative
                    if member not in members or sha(f) != members[member]:
                        raise ValueError(f'Non-reconstructible file; do not delete: {f}')
                    count += 1
            assert count == 4184
            verified.append({'path': str(p), 'verified_files': count})
        write_json(archive / 'before_deletion.json', {
            'zip_sha256': sha(zip_path), 'authorized_removals': verified,
            'zip_member_sha256': members,
            'metadata_archived': True,
            'contract_sha256': sha(ROOT / 'docs/mainline_grouped_cv_contract.md')})
        # Only these two paths, with every scene file verified reconstructible.
        for p in old:
            shutil.rmtree(p)
        official.mkdir()
        z.extractall(official)
    source = official / '9_16_train_set' / 'train'
    for member, digest in members.items():
        if sha(official / member) != digest:
            raise ValueError(f'Extraction hash mismatch: {member}')
    rows = sorted(manifest, key=lambda r: r['scene_id'])
    parent = {r['scene_id']: r['scene_id'] for r in rows}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for edge in edges:
        a,b = find(edge['scene_a']), find(edge['scene_b'])
        parent[max(a,b)] = min(a,b)
    components = {r['scene_id']: find(r['scene_id']) for r in rows}
    assert len(set(components.values())) == 758
    for row in rows:
        peers = {r['component_id'] for r in rows if components[r['scene_id']] == components[row['scene_id']]}
        assert peers == {row['component_id']}
    folds = grouped_folds(rows)
    cv.mkdir()
    assignments = []
    for row, fold in zip(rows, folds):
        row = dict(row)
        row['previous_split'] = row.pop('split')
        row['outer_fold'] = str(int(fold))
        assignments.append(row)
    write_csv(cv / 'folds.csv', assignments)
    shutil.copy2(archive / 'solar_panel_dupaware/duplicate_edges.csv', cv / 'duplicate_edges.csv')
    scene_fold = {r['scene_id']: int(r['outer_fold']) for r in assignments}
    assert all(scene_fold[e['scene_a']] == scene_fold[e['scene_b']] for e in edges)
    summaries = []
    for fold in range(5):
        fold_root = cv / f'fold_{fold}'
        fold_rows = []
        for row in assignments:
            item = dict(row); item['split'] = 'test' if int(row['outer_fold']) == fold else 'train'
            fold_rows.append(item)
            for modality in ('EO','IR'):
                for kind, extension in (('image','.jpg'),('label','.json')):
                    src = source / modality / kind / f"train_{row['scene_id']}{extension}"
                    dst = fold_root / item['split'] / modality / kind / src.name
                    dst.parent.mkdir(parents=True, exist_ok=True); dst.symlink_to(src)
        write_csv(fold_root / 'manifest.csv', fold_rows)
        (fold_root / 'duplicate_edges.csv').symlink_to(cv / 'duplicate_edges.csv')
        fit = {r['component_id'] for r in fold_rows if r['split']=='train'}
        query = {r['component_id'] for r in fold_rows if r['split']=='test'}
        assert not fit & query
        held = [r for r in fold_rows if r['split']=='test']
        summary = {'fold':fold,'train_scenes':1046-len(held),'evaluation_scenes':len(held),
                   'evaluation_components':len(query),'anomaly_strata':dict(Counter(r['anomaly_stratum'] for r in held)),
                   'eo_crack':sum(int(r['eo_crack']) for r in held),
                   'ir_hotspot':sum(int(r['ir_hotspot']) for r in held),
                   'component_overlap':0,'manifest_sha256':sha(fold_root/'manifest.csv')}
        write_json(fold_root / 'summary.json', summary); summaries.append(summary)
    report={'zip_sha256':sha(zip_path),'fresh_extracted_files':4184,'scenes':1046,
            'components':758,'cross_fold_duplicate_edges':0,'seed':20260927,
            'splitter':'single deterministic component-greedy balance, 5 folds',
            'folds_sha256':sha(cv/'folds.csv'),'folds':summaries,
            'removed':verified,'historical_split_metadata':str(archive),
            'official_source':str(source),'evidence':'historically selection-exposed internal CV'}
    write_json(cv / 'summary.json', report); write_json(archive / 'completed.json', report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUT)
    args=parser.parse_args(); rebuild(args.output_dir)
