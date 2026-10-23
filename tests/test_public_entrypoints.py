"""Portable launcher, grid, and release-export checks without research files."""

import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from reproduction.config import METHODS, ROOT, parse_args
from scripts.train_forecasting import DATASETS, build_command


@pytest.mark.parametrize('dataset', DATASETS['web'] + DATASETS['general'])
@pytest.mark.parametrize('method', METHODS)
def test_training_launcher_routes_data_and_method(tmp_path, dataset, method):
    kind = 'web' if dataset in DATASETS['web'] else 'general'
    directory = tmp_path / 'data with spaces'
    directory.mkdir()
    command = build_command(['--data-type', kind, '--data-dir', str(directory),
                             '--dataset', dataset, '--method', method,
                             '--', '--no_use_gpu', '--save_predictions'])
    args = parse_args(command[2:])
    assert Path(args.canonical_root if kind == 'web' else args.root_path) == directory
    assert (args.retrieval_backend, args.retrieval_controller) == METHODS[method]
    assert args.is_training == 1 and not args.retrieval_only and not args.prepare_only
    assert args.save_predictions and not args.use_gpu


@pytest.mark.parametrize('external', [False, True])
def test_grid_preserves_bundled_default_or_explicit_root(tmp_path, external):
    command = [sys.executable, '-m', 'reproduction.sweep', '--suite', 'web',
               '--datasets', 'extended_wikipedia', '--horizons', '7', '--seeds', '42',
               '--methods', 'SHARP', '--output-root', str(tmp_path / 'runs')]
    if external:
        command += ['--data-root', str(tmp_path / 'external')]
    output = subprocess.check_output(command, cwd=ROOT, text=True)
    child = shlex.split(output.strip())
    args = parse_args(child[2:])
    if external:
        assert Path(args.canonical_root) == tmp_path / 'external/web_scale_datasets/processed'
    else:
        assert '--data_root' not in child
        if not Path('data/web_scale_datasets/processed').exists():
            assert Path(args.canonical_root) == ROOT / 'Datasets/paper_data'


def test_export_contains_only_manifest_files(tmp_path):
    destination = tmp_path / 'public copy'
    command = [sys.executable, str(ROOT / 'scripts/export_public.py'), '--output', str(destination)]
    summary = json.loads(subprocess.check_output(command, text=True))
    expected = set((ROOT / 'PUBLIC_FILES.txt').read_text().splitlines())
    actual = {p.relative_to(destination).as_posix() for p in destination.rglob('*') if p.is_file()}
    assert actual == expected and summary['files'] == len(expected)
    assert not (destination / '.git').exists()
    assert subprocess.run(command, capture_output=True).returncode != 0
