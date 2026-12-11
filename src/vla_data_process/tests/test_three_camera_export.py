"""Offline contract tests for the single-phase RGB and legacy paired RGB-D exports."""
from importlib import import_module
import fcntl
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
import pytest
import yaml

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
cli = import_module('7_export_three_camera_dataset')
exp = cli.exporter


def png(image):
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    return {'bytes': buf.getvalue(), 'path': None}


def episode(dataset, group, *, phase='pickup', rgbd=False, value=0):
    root = dataset / phase / group / 'take-01'
    n, w, h = 4, 32, 24
    features, arrays = {}, {}
    for key in exp.DATA_COLUMNS:
        size = 2 if key == 'base_action' else (14 if key in ('action', 'observation.state',
                                                              'observation.velocity', 'observation.effort') else 1)
        dtype = ('float32' if size > 1 or key == 'timestamp' else
                 ('float64' if key == 'recording.elapsed_time' else 'int64'))
        features[key] = {'dtype': dtype, 'shape': [size], 'names': exp.JOINT_NAMES if size == 14 else None}
        if size > 1:
            arrays[key] = pa.array([[float(value + i)] * size for i in range(n)], type=pa.list_(pa.float32(), size))
        else:
            values = np.arange(n)/50 if dtype.startswith('float') else np.arange(n)
            arrays[key] = pa.array(values, type=pa.type_for_alias(dtype))
    image_type = pa.struct([('bytes', pa.binary()), ('path', pa.string())])
    for cam in exp.CAMERAS if rgbd else exp.CAMERAS[:3]:
        features[cam] = {'dtype': 'image', 'shape': [h, w, 3], 'names': ['height', 'width', 'channels']}
        arrays[cam] = pa.array([png(Image.new('RGB', (w, h), (20, 60+i, 40))) for i in range(n)], type=image_type)
    if rgbd:
        features[exp.DEPTH_FEATURE] = {'dtype': 'depth', 'shape': [h, w], 'encoding': 'png16', 'source_dtype': 'uint16'}
        depth = png(Image.fromarray(np.full((h, w), 1234, np.uint16)))
        arrays[exp.DEPTH_FEATURE] = pa.array([depth]*n, type=image_type)
        exp.write_json(root/'raw/meta/realsense.json', {'test': True})
    source = {'phase': phase, 'source_episode': f'/recordings/{group}/take-01',
              'source_frame_range': [0, n] if phase == 'pickup' else [n, 2*n]}
    ann = {'phase': phase, 'camera': exp.CAMERAS[0], 'reference_frame': 0, 'source': source,
           'image_size': [w, h], 'target': 'toy', f'{phase}_identity_verification': {'same_held_object': True}}
    ann.update({'bbox_xyxy': [5, 5, 19, 17]} if phase == 'pickup' else {'point_xy': [14, 13]})
    exp.write_json(root/'split_complete.json', {'frames': n})
    exp.write_json(root/'annotation.json', ann)
    exp.write_json(root/'provenance.json', source)
    exp.write_json(root/'raw/meta/info.json', {'features': features, 'total_frames': n, 'fps': 50})
    parquet = root/'raw/data/chunk-000/episode_000000.parquet'
    parquet.parent.mkdir(parents=True)
    pq.write_table(pa.table(arrays), parquet)
    return parquet


def config(tmp_path, **overrides):
    settings = {'input': '../processed_data/pickup', 'output': '../training/result',
                'instruction': 'Lift the marked item.', **overrides}
    path = tmp_path/'configs/export.json'
    exp.write_json(path, settings)
    return path


@pytest.mark.parametrize('layout', ['native', 'reference_panel'])
def test_three_camera_dataset(tmp_path, layout, monkeypatch):
    # One group has no RealSense fields at all, the other includes both streams.
    dataset = tmp_path/'processed_data'
    files = {'A': episode(dataset, 'A', value=10), 'B': episode(dataset, 'B', rgbd=True, value=100)}
    instruction = '抓取红框中的物体。'
    path = config(tmp_path, instruction=instruction, hint_layout=layout, box_frames=2,
                  training_root='/deployed/pickup_v1')
    monkeypatch.chdir(tmp_path.parent)  # Relative paths are resolved against the config, not cwd.
    cli.main(['--config', str(path), '--dry-run'])
    assert not (tmp_path/'training').exists()
    cli.main(['--config', str(path)])
    args, profile = cli.read_config(path)
    report = exp.read_json(args.output/'validation.json')
    assert report['passed'] and report['splits']['train']['episodes'] == report['splits']['val']['episodes'] == 1
    for split in ('train', 'val'):
        root = args.output/split
        info = exp.read_json(root/'meta/info.json')
        tasks = pd.read_parquet(root/'meta/tasks.parquet')
        assert info['codebase_version'] == 'v3.0' and info['total_tasks'] == 1 and info['fps'] == 50
        assert tasks.index.tolist() == [instruction] and tasks.task_index.tolist() == [0]
        assert pq.read_table(root/'meta/episodes/chunk-000/file-000.parquet')['tasks'].to_pylist() == [[instruction]]
        assert not (root/'meta/realsense.json').exists()
        row, = exp.read_json(root/'meta/source_manifest.json')
        assert 'realsense' not in row
        raw = pq.read_table(files[Path(row['source']).parts[1]])
        table = pq.read_table(root/row['data_path'])
        assert set(table.column_names) == set(info['features']) == set(exp.DATA_COLUMNS + exp.CAMERAS[:3])
        assert set(exp.read_json(root/'meta/stats.json')) == set(table.column_names)
        assert len(table) == 4 and table['task_index'].to_pylist() == [0]*4
        for key in ['action', 'observation.state', 'timestamp', *exp.CAMERAS[1:3]]:
            assert table[key].equals(raw[key])
        for i, cell in enumerate(table[exp.CAMERAS[0]].to_pylist()):
            with Image.open(io.BytesIO(cell['bytes'])) as im:
                assert im.size == ((64, 24) if layout == 'reference_panel' else (32, 24))
                def red(x):
                    r, g, b = im.getpixel((x, 6))
                    return r > 180 and g < 80 and b < 80
                if layout == 'reference_panel':
                    assert red(12)  # The fixed reference keeps the mark after frame 1.
                assert red(im.width-32+12) == (i < 2)
    norm = exp.read_json(args.output/'assets/norm_stats'/f'{profile.name}.json')
    train_actions = pq.read_table(args.output/'train/data/chunk-000/file-000.parquet')['action'].to_pylist()
    assert norm['count'] == 4 and norm['action_vector_count'] == 200
    assert norm['norm_stats']['observation.state.arm.position']['mean'][0] == np.mean(train_actions, axis=0)[0]
    train = yaml.safe_load((args.output/'configs/train.yaml').read_text())
    robot = yaml.safe_load((args.output/f'configs/robot_configs/{profile.name}.yaml').read_text())
    assert train['data']['cameras'] == exp.CAMERA_NAMES[:3]
    assert train['data']['train_path'] == '/deployed/pickup_v1/train'
    assert [next(iter(image.values()))['origin_keys'] for image in robot['images']] == exp.CAMERAS[:3]


def test_single_task_changes_invalidate_export(tmp_path):
    episode(tmp_path/'processed_data', 'A')
    path = config(tmp_path, val_ratio=0)
    args, profile = cli.read_config(path)
    cli.main(['--config', str(path)])
    marker = args.output/'export_manifest.json'
    original = marker.read_bytes()
    cli.main(['--config', str(path)])
    backup = args.output.with_name('result.previous')
    assert not backup.exists() and not (args.output/'val').exists() and marker.read_bytes() == original
    config(tmp_path, val_ratio=0, instruction='Another task.')
    cli.main(['--config', str(path)])
    assert (backup/marker.name).read_bytes() == original
    assert exp.read_json(marker)['tasks'] == ['Another task.']
    last = exp.read_json(marker)['fingerprint']
    config(tmp_path, val_ratio=0, instruction='Another task.', box_frames=3)
    cli.main(['--config', str(path)])
    assert exp.read_json(marker)['fingerprint'] != last


def test_release_from_root_and_legacy_pair(tmp_path):
    root = tmp_path/'processed_data'
    episode(root, 'A', phase='release', rgbd=True)
    path = config(tmp_path, input='../processed_data', phase='release', instruction='Place here.', val_ratio=0)
    cli.main(['--config', str(path)])
    args, _ = cli.read_config(path)
    assert exp.read_json(args.output/'original_episode_ids.json') == {'train': ['release/A/take-01'], 'val': []}
    assert pd.read_parquet(args.output/'train/meta/tasks.parquet').task_index.tolist() == [0]
    # The old API still requires pairs and exports four RGB streams and PNG16 depth.
    with pytest.raises(ValueError, match='selected phase'):
        exp.discover(root)
    episode(root, 'A', rgbd=True)
    target = tmp_path/'paired'
    legacy = exp.parser().parse_args(['--input', str(root), '--output', str(target), '--val-ratio', '0'])
    assert exp.export(legacy)['passed']
    assert set(exp.read_json(target/'train/meta/info.json')['features']) == set(exp.COLUMNS)
    assert (target/'train/meta/realsense.json').is_file()
    assert pd.read_parquet(target/'train/meta/tasks.parquet').index.tolist() == exp.TASKS


@pytest.mark.parametrize('overrides', [{'instruction': '  '}, {'box_frames': 0}, {'box_frames': True},
                                      {'box_frames': 1.5}, {'hint_layout': 'unknown'}, {'val_ratio': 1},
                                      {'unknown': 7}])
def test_invalid_config(tmp_path, overrides):
    with pytest.raises(ValueError):
        cli.read_config(config(tmp_path, **overrides))


def test_rejects_overlapping_or_unmanaged_output(tmp_path):
    episode(tmp_path/'processed_data', 'A')
    path = config(tmp_path, val_ratio=0, output='../processed_data/pickup/export')
    args, profile = cli.read_config(path)
    with pytest.raises(ValueError, match='separate'):
        exp.export(args, profile)
    assert not args.output.exists()
    path = config(tmp_path, val_ratio=0)
    args, profile = cli.read_config(path)
    args.output.mkdir(parents=True)
    with pytest.raises(ValueError, match='unmanaged'):
        exp.export(args, profile)
    assert not list(args.output.iterdir())


def test_report_and_export_only_usable_episodes(tmp_path, caplog, capsys):
    root = tmp_path/'processed_data'
    for name in ('good1', 'good2', 'missing', 'unfinished', 'bad_box', 'bad_json', 'unverified', 'bad_parquet'):
        episode(root, name)
    def take(name):
        return root/'pickup'/name/'take-01'
    (take('missing')/'annotation.json').unlink()
    exp.write_json(take('missing')/'pickup_report.json', [{'status': 'failed', 'error': 'wrong banana'}])
    (take('unfinished')/'split_complete.json').unlink()
    ann = exp.read_json(take('bad_box')/'annotation.json')
    exp.write_json(take('bad_box')/'annotation.json', dict(ann, bbox_xyxy=[0, 0, 1000, 1000]))
    (take('bad_json')/'provenance.json').write_text('{')
    ann = exp.read_json(take('unverified')/'annotation.json')
    exp.write_json(take('unverified')/'annotation.json', dict(ann, pickup_identity_verification={'same_held_object': False}))
    next(take('bad_parquet').rglob('*.parquet')).write_bytes(b'not parquet')
    (root/'pickup/review_comparisons/other/take-01').mkdir(parents=True)
    (root/'pickup/empty/take-02').mkdir(parents=True)
    # Display videos and RealSense are not inputs for three-camera training.
    path = config(tmp_path)
    base = ['--config', str(path)]
    cli.main(base + ['--dry-run'])
    assert '9 candidates | 2 accepted | 7 skipped' in capsys.readouterr().out
    assert 'SKIP pickup/missing/take-01: ValueError: Missing: annotation.json' in caplog.text
    assert not (tmp_path/'training').exists()

    cli.main(base)
    args, profile = cli.read_config(path)
    report = exp.read_json(args.output/'preflight_report.json')
    assert (report['total'], report['accepted'], report['skipped_count']) == (9, 2, 7)
    assert report['splits'] == {'train': 1, 'val': 1}
    rejected = {r['episode']: r['reason'] for r in report['skipped']}
    assert len(rejected) == 7 and 'split_complete.json' in rejected['pickup/empty/take-02']
    assert 'Invalid pickup bbox' in rejected['pickup/bad_box/take-01']
    assert 'last pickup error: wrong banana' in rejected['pickup/missing/take-01']
    parts = exp.read_json(args.output/'original_episode_ids.json')
    assert set(parts['train'] + parts['val']) == {'pickup/good1/take-01', 'pickup/good2/take-01'}
    assert exp.read_json(args.output/'assets/norm_stats'/f'{profile.name}.json')['count'] == 4
    assert not (take('missing')/'annotation.json').exists()


def test_payload_errors_and_format_outlier_do_not_discard_good_takes(tmp_path):
    dataset = tmp_path/'processed_data'
    for name in ('00-outlier', 'A', 'B', 'bad_wrist', 'nan_action', 'missing_column', 'wrong_length'):
        file = episode(dataset, name)
        info = dataset/'pickup'/name/'take-01/raw/meta/info.json'
        table = pq.read_table(file)
        if name == '00-outlier':
            exp.write_json(info, dict(exp.read_json(info), fps=25))
        elif name == 'bad_wrist':
            cam = exp.CAMERAS[2]
            cells = table[cam].to_pylist()
            cells[2] = {'bytes': b'broken frame', 'path': None}
            pq.write_table(exp.replace(table, cam, cells), file)
        elif name == 'nan_action':
            values = table['action'].to_pylist()
            values[1][2] = float('nan')
            pq.write_table(exp.replace(table, 'action', values), file)
        elif name == 'missing_column':
            pq.write_table(table.drop([exp.CAMERAS[1]]), file)
        elif name == 'wrong_length':
            pq.write_table(table.slice(0, 3), file)
    path = config(tmp_path)
    cli.main(['--config', str(path)])
    root = cli.read_config(path)[0].output
    report = exp.read_json(root/'preflight_report.json')
    reasons = {s['episode'].split('/')[1]: s['reason'] for s in report['skipped']}
    assert report['accepted'] == 2
    assert 'frame 2' in reasons['bad_wrist'] and 'action' in reasons['nan_action']
    assert 'Parquet column' in reasons['missing_column'] and 'rows' in reasons['wrong_length']
    assert 'FPS' in reasons['00-outlier']


def test_skips_refresh_on_reuse_repairs_rejoin_and_all_invalid_preserves_export(tmp_path):
    ds = tmp_path/'processed_data'
    episode(ds, 'A')
    path = config(tmp_path)
    base = ['--config', str(path)]
    cli.main(base)  # one healthy recording remains: train only even with val_ratio > 0
    output = cli.read_config(path)[0].output
    old_manifest = (output/'export_manifest.json').read_bytes()
    episode(ds, 'B')
    annotation = ds/'pickup/B/take-01/annotation.json'
    saved = annotation.read_bytes()
    annotation.unlink()
    cli.main(base)
    assert (output/'export_manifest.json').read_bytes() == old_manifest
    assert not (output.parent/'result.previous').exists()
    assert exp.read_json(output/'preflight_report.json')['skipped_count'] == 1
    annotation.write_bytes(saved)
    cli.main(base)
    assert exp.read_json(output/'preflight_report.json')['accepted'] == 2
    assert (output/'val/meta/info.json').is_file()
    assert (output.parent/'result.previous/export_manifest.json').read_bytes() == old_manifest
    manifest = (output/'export_manifest.json').read_bytes()
    for ann in ds.rglob('annotation.json'):
        ann.unlink()
    with pytest.raises(SystemExit) as exc:
        cli.main(base)
    assert exc.value.code == 1
    assert (output/'export_manifest.json').read_bytes() == manifest
    assert exp.read_json(output/'preflight_report.json')['accepted'] == 2


def test_external_wrist_image_participates_in_export_fingerprint(tmp_path):
    file = episode(tmp_path/'processed_data', 'A')
    raw = file.parents[2]
    external = raw/'wrist.png'
    table = pq.read_table(file)
    cam = exp.CAMERAS[2]
    cells = table[cam].to_pylist()
    external.write_bytes(cells[0]['bytes'])
    cells[0] = {'bytes': None, 'path': 'wrist.png'}
    pq.write_table(exp.replace(table, cam, cells), file)
    path = config(tmp_path, val_ratio=0)
    output = cli.read_config(path)[0].output
    cli.main(['--config', str(path)])
    original = exp.read_json(output/'export_manifest.json')['fingerprint']
    Image.new('RGB', (32, 24), 'red').save(external)
    cli.main(['--config', str(path)])
    assert exp.read_json(output/'export_manifest.json')['fingerprint'] != original


def test_locked_source_is_not_mistaken_for_bad_episodes(tmp_path):
    ds = tmp_path/'processed_data'
    episode(ds, 'A')
    path = config(tmp_path)
    with (ds/'.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SystemExit) as exc:
            cli.main(['--config', str(path)])
        assert exc.value.code == 1 and not (tmp_path/'training').exists()
