"""Extract the official archives in inputs/official/ and link the input view inputs/view/ to their folders."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
import zlib
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solarpanel.common.paths import (EVALUATION_KIT_ROOT, EVALUATION_KIT_ZIP, FOLDS_CSV, FULL_VIEW_ROOT,  # noqa: E402
                              OFFICIAL_TESTING_ZIP, OFFICIAL_ZIP, SUPPLEMENT_ROOT, SUPPLEMENT_ZIP, TESTING_SET_ROOT,
                              TRAINING_IMAGES_ROOT, TRAINING_SET_ROOT)


def sync_archive(archive_path: Path, prefix: str, destination: Path, expected: int) -> None:
    """Extract the files under ``prefix`` into ``destination``, rewriting only those whose size or CRC-32 differs."""
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f'ZIP CRC check failed: {archive_path}')
        members = [i for i in archive.infolist() if i.filename.startswith(prefix) and not i.filename.endswith('/')]
        if len(members) != expected:
            raise ValueError(f'Expected {expected} files under {prefix} in {archive_path}, found {len(members)}')
        written = unchanged = 0
        for info in members:
            relative = PurePosixPath(info.filename[len(prefix):])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError(f'Unsafe ZIP member {info.filename}')
            target = destination / relative
            if (target.is_file() and target.stat().st_size == info.file_size
                    and zlib.crc32(target.read_bytes()) == info.CRC):
                unchanged += 1
                continue
            if target.exists():
                print(f'WARNING: {target} differs from {archive_path.name}; replacing it with the archive content')
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, open(target, 'wb') as out:
                shutil.copyfileobj(source, out)
            written += 1
    print(f'{archive_path.name}: {written} written, {unchanged} already identical in {destination}')


def prepare_supplement() -> None:
    if SUPPLEMENT_ZIP.is_file():
        sync_archive(SUPPLEMENT_ZIP, 'SolarDefectDataset_supplement/', SUPPLEMENT_ROOT, 2)


def prepare_evaluation_kit() -> None:
    if EVALUATION_KIT_ZIP.is_file():
        sync_archive(EVALUATION_KIT_ZIP, 'author-kit_1012/', EVALUATION_KIT_ROOT, 4)
    elif not EVALUATION_KIT_ROOT.is_dir():
        raise SystemExit(f'Evaluation kit not found: {EVALUATION_KIT_ZIP}\n'
                         'Place the organizer evaluation kit (evaluation_kit.zip) in inputs/official/; '
                         'see docs/reproduction.md.')


def require_train_groups() -> None:
    groups = SUPPLEMENT_ROOT / 'train_groups.csv'
    if not groups.is_file():
        raise SystemExit(f'Missing {groups}\n'
                         'The pipeline (gray IR local-peak rule) reads this file. Place the organizer supplement '
                         f'archive at {SUPPLEMENT_ZIP} and run this script again; see docs/reproduction.md.')


def require_folds_csv() -> None:
    if not FOLDS_CSV.is_file():
        raise SystemExit(f'Required asset missing: {FOLDS_CSV}\n'
                         'It is shipped with the package (solarpanel/assets/folds.csv); restore it from a '
                         'fresh checkout. See docs/reproduction.md.')


def ensure_link(link: Path, target: Path) -> bool:
    """Make ``link`` a relative symlink to ``target``; returns True when this call creates or replaces it."""
    relative = os.path.relpath(target, link.parent)
    if link.is_symlink():
        if os.readlink(link) == relative:
            return False
        link.unlink()
    elif link.exists():
        raise SystemExit(f'{link} exists and is not a symbolic link; move it away and run this script again')
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(relative)
    return True


def link_full_view() -> None:
    FULL_VIEW_ROOT.mkdir(parents=True, exist_ok=True)
    targets = (('train', TRAINING_IMAGES_ROOT), ('test', TESTING_SET_ROOT / 'test'), ('supplement', SUPPLEMENT_ROOT))
    changed = [name for name, target in targets if target.is_dir() and ensure_link(FULL_VIEW_ROOT / name, target)]
    if changed:
        print(f'{FULL_VIEW_ROOT}: linked {", ".join(changed)}')


def prepare_official() -> None:
    require_folds_csv()
    # 4186 = 1,046 scenes x (EO, IR) x (image, label) + 2 top-level files; 1392 = 696 scenes x (EO, IR) images
    if OFFICIAL_ZIP.is_file():
        sync_archive(OFFICIAL_ZIP, '9_16_train_set/', TRAINING_SET_ROOT, 4186)
    elif not TRAINING_IMAGES_ROOT.is_dir():
        raise SystemExit(f'Training ZIP not found: {OFFICIAL_ZIP}\n'
                         'Place the official Training archive (9_16_train_set.zip) in inputs/official/; '
                         'see docs/reproduction.md.')
    testing = TESTING_SET_ROOT / 'test'
    if OFFICIAL_TESTING_ZIP.is_file():
        sync_archive(OFFICIAL_TESTING_ZIP, '9_30_test_set/', TESTING_SET_ROOT, 1392)
    elif not testing.is_dir():
        raise SystemExit(f'Testing ZIP not found: {OFFICIAL_TESTING_ZIP}\n'
                         'Place the official Testing archive (9_30_test_set.zip) in inputs/official/; '
                         'see docs/reproduction.md.')


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    prepare_official()
    prepare_supplement()
    prepare_evaluation_kit()
    link_full_view()
    require_train_groups()


if __name__ == '__main__':
    main()
