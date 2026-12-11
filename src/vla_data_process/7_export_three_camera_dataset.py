#!/usr/bin/env python3
"""Export one annotated ALOHA phase as a three-camera, single-task LeRobot v3 dataset."""
import argparse
from contextlib import contextmanager
import fcntl
from importlib import import_module
import json
import logging
from pathlib import Path

from three_camera_preflight import plan_export

exporter = import_module('4_export_lingbot_dataset')
DEFAULT_CONFIG = Path(__file__).resolve().parent / 'configs/export_three_camera.json'


def read_config(path):
    path = path.expanduser().resolve()
    config = json.loads(path.read_text(encoding='utf-8'))
    required = {'input', 'output', 'instruction'}
    optional = {'phase', 'val_ratio', 'seed', 'horizon', 'hint_layout', 'box_frames',
                'release_point_mode', 'training_root'}
    if not isinstance(config, dict) or not required <= config.keys():
        raise ValueError(f'Config must include: {", ".join(sorted(required))}')
    unknown = config.keys() - required - optional
    if unknown:
        raise ValueError(f'Unknown config keys: {", ".join(sorted(unknown))}')

    def resolve_path(key):
        value = config[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{key} must be a non-empty path')
        return (path.parent / Path(value).expanduser()).resolve()

    def choose(key, default, choices):
        value = config.get(key, default)
        if value not in choices:
            raise ValueError(f'{key} must be one of: {", ".join(choices)}')
        return value

    def integer(key, default, minimum=None):
        value = config.get(key, default)
        if type(value) is not int or (minimum is not None and value < minimum):
            raise ValueError(f'{key} must be an integer' + (f' >= {minimum}' if minimum is not None else ''))
        return value

    phase = choose('phase', 'pickup', ('pickup', 'release'))
    instruction = config['instruction']
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('instruction must be a non-empty task string')
    ratio = config.get('val_ratio', 0.1)
    if type(ratio) not in (float, int) or not 0 <= ratio < 1:
        raise ValueError('val_ratio must be a number in [0, 1)')
    args = argparse.Namespace(
        input=resolve_path('input'), output=resolve_path('output'),
        training_root=resolve_path('training_root') if config.get('training_root') is not None else None,
        val_ratio=ratio, seed=integer('seed', 42), horizon=integer('horizon', 50, 1),
        hint_layout=choose('hint_layout', 'reference_panel', ('reference_panel', 'native')),
        pickup_box_mode='first_n_frames', box_frames=integer('box_frames', 1, 1),
        release_point_mode=choose('release_point_mode', 'persistent', ('first_frame', 'persistent')),
        overwrite=False,
    )
    profile = exporter.ExportProfile(f'aloha_{phase}_rgb3', (phase,), (instruction.strip(),), False)
    return args, profile


def preview(args, profile):
    """Use the real preflight without creating a lock, staging directory or output."""
    exporter.check_paths(args.input, args.output)
    _, splits, _ = plan_export(args, profile)
    for split, rows in splits.items():
        frames = sum(row['info']['total_frames'] for row in rows)
        print(f'{split}: {len(rows)} episodes | {frames} frames')
        for row in rows:
            print(f"  {row['relative']}  ({row['info']['total_frames']} frames)")


@contextmanager
def read_processed_data(source, phase):
    """Cooperate with run_pipeline/review without creating anything on a read-only input."""
    root = source.parent if source.name == phase else source
    try:
        lock = (root / '.pipeline.lock').open('rb')
    except FileNotFoundError:
        yield
        return
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f'Source is being processed or reviewed: {root}; retry after it finishes') from exc
        yield


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='Export JSON (paths relative to this file)')
    parser.add_argument('--dry-run', action='store_true', help='Check source data and preview selections/skips; write nothing')
    cli = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    try:
        args, profile = read_config(cli.config)
        print(f'Input: {args.input}\nOutput: {args.output}\nPhase: {profile.phases[0]} | task[0]: {profile.tasks[0]}', flush=True)
        print('Cameras: ' + ', '.join(profile.camera_names), flush=True)
        with read_processed_data(args.input, profile.phases[0]):
            if cli.dry_run:
                preview(args, profile)
            else:
                exporter.export(args, profile, plan=plan_export)
                print(f'Input check report: {args.output / "preflight_report.json"}', flush=True)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Export error: {exc}\n')


if __name__ == '__main__':
    main()
