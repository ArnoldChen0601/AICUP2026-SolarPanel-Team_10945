"""Project locations and the offline set-up of the torchvision, Ultralytics and BERTScore weights."""
from __future__ import annotations

import hashlib
import os
import shutil
import warnings
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUTS_ROOT = PROJECT_ROOT / 'inputs'
OFFICIAL_ROOT = INPUTS_ROOT / 'official'
OFFICIAL_ZIP = OFFICIAL_ROOT / '9_16_train_set.zip'
OFFICIAL_TESTING_ZIP = OFFICIAL_ROOT / '9_30_test_set.zip'
SUPPLEMENT_ZIP = OFFICIAL_ROOT / 'SolarDefectDataset_supplement.zip'
EVALUATION_KIT_ZIP = OFFICIAL_ROOT / 'evaluation_kit.zip'
TRAINING_SET_ROOT = OFFICIAL_ROOT / '9_16_train_set'
TRAINING_IMAGES_ROOT = TRAINING_SET_ROOT / 'train'
TESTING_SET_ROOT = OFFICIAL_ROOT / '9_30_test_set'
SUPPLEMENT_ROOT = OFFICIAL_ROOT / 'SolarDefectDataset_supplement'
EVALUATION_KIT_ROOT = OFFICIAL_ROOT / 'evaluation_kit'
OFFICIAL_CHECKER = EVALUATION_KIT_ROOT / 'make_submission.py'
OFFICIAL_TEST_IMAGES = EVALUATION_KIT_ROOT / 'test_images.csv'
# Holds the links train/, test/, supplement/ (scripts/prepare_data.py), through which the pipeline reads the dataset.
FULL_VIEW_ROOT = INPUTS_ROOT / 'view'
PRETRAINED_ROOT = Path(os.environ.get('SOLARPANEL_PRETRAINED', INPUTS_ROOT / 'pretrained'))
OUTPUT_ROOT = Path(os.environ.get('SOLARPANEL_OUTPUT', PROJECT_ROOT / 'outputs'))
CACHE_ROOT = OUTPUT_ROOT / 'cache'
# Every Training scene with its near-duplicate group (component_id) and anomaly counts.
FOLDS_CSV = Path(__file__).resolve().parents[1] / 'assets/folds.csv'


def project_path(value) -> Path:
    """Absolute path of ``value``; a relative path is taken from the project root, not the working directory."""
    path = Path(value).expanduser()
    return Path(os.path.abspath(path if path.is_absolute() else PROJECT_ROOT / path))


DINOV2_DIR = PRETRAINED_ROOT / 'dinov2-small-ed25f3a'
BERT_DIR = PRETRAINED_ROOT / 'bert-base-chinese'
YOLO_INIT = PRETRAINED_ROOT / 'yolo26m-seg.pt'
YOLO_INIT_SHA256 = '16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5'
YOLO_PACKAGE_VERSION = '8.4.156'  # geometry/yolo.py trains only with this ultralytics version


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def configure_torch_pretrained() -> Path:
    import torch  # lazy: the scripts import this module without needing torch
    directory = PRETRAINED_ROOT / 'torchvision'
    if not (directory / 'checkpoints').is_dir():
        raise FileNotFoundError(f'Missing torchvision weights directory: {directory}')
    torch.hub.set_dir(str(directory))
    return directory


def configure_ultralytics_paths() -> None:
    """Make Ultralytics offline and use the output and pretrained roots; call before ultralytics is first imported."""
    directory = CACHE_ROOT / 'ultralytics/settings'
    directory.mkdir(parents=True, exist_ok=True)
    os.environ['YOLO_CONFIG_DIR'] = str(directory)
    os.environ['YOLO_OFFLINE'] = '1'
    import ultralytics.utils as utils  # reads YOLO_CONFIG_DIR and YOLO_OFFLINE at import
    if utils.ONLINE:
        warnings.warn('ultralytics was imported before solarpanel configured it: it may contact the network',
                      RuntimeWarning)
    utils.SETTINGS.update({'weights_dir': str(PRETRAINED_ROOT), 'runs_dir': str(OUTPUT_ROOT / 'ultralytics'),
                           'datasets_dir': str(CACHE_ROOT / 'ultralytics/datasets'), 'sync': False})
    utils.WEIGHTS_DIR = PRETRAINED_ROOT
    utils.RUNS_DIR = OUTPUT_ROOT / 'ultralytics'
    font = utils.USER_CONFIG_DIR / 'Arial.ttf'  # ultralytics downloads this font when it finds none
    if not font.is_file():
        import matplotlib
        shutil.copyfile(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf', font)
    if not (PRETRAINED_ROOT / 'yolo26n.pt').is_file():
        raise FileNotFoundError(
            'yolo26n.pt (used by the Ultralytics AMP check) is missing from the pretrained directory')


def check_bert_dir() -> None:
    if 't5' in str(BERT_DIR):
        raise SystemExit(f'The pretrained weights path {BERT_DIR} contains "t5", which bert_score would load as a T5 '
                         'model.  Move the project, or set SOLARPANEL_PRETRAINED to a path without "t5".')


def make_bert_scorer(**kwargs):
    """``BERTScorer`` on the local bert-base-chinese weights; defaults ``lang='zh'``, layer 8, no baseline rescaling."""
    check_bert_dir()
    from bert_score import BERTScorer  # lazy: imports transformers
    from bert_score.utils import model2layers
    if not (BERT_DIR / 'model.safetensors').is_file():
        raise FileNotFoundError(f'Missing BERTScore weights: {BERT_DIR}')
    kwargs.setdefault('lang', 'zh')
    kwargs.setdefault('rescale_with_baseline', False)
    kwargs['model_type'] = str(BERT_DIR)
    kwargs.setdefault('num_layers', model2layers['bert-base-chinese'])
    return BERTScorer(**kwargs)
