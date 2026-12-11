"""Simple review: in-place corrections, unchanged good data, and video comparisons."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import aloha_pipeline as pipeline


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, BASE/filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


review = load('simple_review', '6_review_annotations.py')
selector = load('training_selector', '5_export_training_dataset.py')
exporter = selector.load_exporter()


@pytest.fixture
def dataset(tmp_path):
    output = tmp_path/'processed'
    for phase in ('pickup', 'release'):
        root = output/phase/'demo/take-01'
        root.mkdir(parents=True)
        source = {'phase': phase, 'source_episode': '/original/demo/take-01',
                  'source_frame_range': [0, 5] if phase == 'pickup' else [5, 10]}
        ann = {'phase': phase, 'camera': pipeline.CAMERA, 'reference_frame': 0, 'source': source,
               'image_size': [100, 80], 'target': 'old target', 'object_name': 'toy',
               f'{phase}_identity_verification': {'same_held_object': True},
               'bbox_xyxy': [10, 10, 20, 20], 'point_xy': [50, 50]}
        pipeline.write_json(root/'annotation.json', ann)
        pipeline.write_json(root/'episode.json', {'target': 'old target'})
        pipeline.write_json(root/'provenance.json', source)
        pipeline.write_json(root/'split_complete.json', {'split_policy_version': 2})
        features = {key: {'names': exporter.JOINT_NAMES} for key in ('action', 'observation.state')}
        features.update({key: {'dtype': 'image', 'shape': [80, 100, 3]} for key in exporter.CAMERAS})
        features[exporter.DEPTH_FEATURE] = {'dtype': 'depth', 'shape': [80, 100], 'encoding': 'png16',
                                          'source_dtype': 'uint16'}
        for key in exporter.COLUMNS:
            features.setdefault(key, {})
        pipeline.write_json(root/'raw/meta/info.json', {'features': features})
        pipeline.write_json(root/'raw/meta/tasks.jsonl', {'task': 'old task'})
        (root/'raw/data/chunk-000').mkdir(parents=True)
        (root/'raw/data/chunk-000/episode.parquet').write_bytes(b'unchanged recording')
        (root/'visualization.mp4').write_bytes(b'old video')
    return output


@pytest.fixture
def args(dataset):
    return SimpleNamespace(input=dataset, episode=None, camera=pipeline.CAMERA,
                           samples=8, min_confidence=.75, fresh_vlm=True)


def snapshot(root):
    return {str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
            for phase in ('pickup', 'release') for path in (root/phase).rglob('*') if path.is_file()}


def install_fakes(monkeypatch, wrong='release', repair_passes=True):
    calls = []
    def inspect(root, phase, args, audit):
        ann = pipeline.read_json(root/'annotation.json')
        if phase == wrong and not (repair_passes and ann.get('fixed')):
            return ['实际物体与框内物体不一致']
        return []
    def process(ep, args):
        root = ep.root
        calls.append(root)
        assert args.fresh_vlm is True
        assert '实际物体与框内物体不一致' in args.review_feedback
        ann = pipeline.read_json(root/'annotation.json')
        ann.update(target='actual toy', fixed=True, bbox_xyxy=[30, 20, 50, 40], point_xy=[60, 60])
        pipeline.write_json(root/'annotation.json', ann)
        pipeline.write_json(root/'episode.json', {'target': 'actual toy'})
        pipeline.write_json(root/'raw/meta/tasks.jsonl', {'task': 'corrected task'})
        (root/'visualization.mp4').write_bytes(b'new video')
    monkeypatch.setattr(review, 'inspect_annotation', inspect)
    monkeypatch.setattr(pipeline, 'Episode', lambda root, camera: SimpleNamespace(root=root))
    monkeypatch.setattr(pipeline, 'process_pickup', process)
    monkeypatch.setattr(pipeline, 'process_release', process)
    monkeypatch.setattr(review, 'build_index', lambda output: None)
    return calls


def test_correct_data_is_not_rewritten(dataset, args, monkeypatch):
    before = snapshot(dataset)
    calls = install_fakes(monkeypatch, wrong=None)
    assert review.run(args) == 0
    assert calls == [] and snapshot(dataset) == before
    assert pipeline.read_json(dataset/'review_errors.json') == []
    assert not (dataset/'review_comparisons').exists()


def test_wrong_data_corrected_in_place_and_exporter_uses_it(dataset, args, monkeypatch):
    calls = install_fakes(monkeypatch)
    original_pickup = (dataset/'pickup/demo/take-01/annotation.json').read_bytes()
    assert review.run(args) == 0
    assert calls == [dataset/'release/demo/take-01']
    records = pipeline.read_json(dataset/'review_errors.json')
    assert len(records) == 1 and records[0]['corrected'] is True
    assert (dataset/records[0]['before_video']).read_bytes() == b'old video'
    assert (dataset/records[0]['after_video']).read_bytes() == b'new video'
    assert (calls[0]/'visualization.mp4').read_bytes() == b'new video'
    assert (dataset/'pickup/demo/take-01/annotation.json').read_bytes() == original_pickup
    # Script 5 loads this exporter. Existing discovery reads current annotations,
    # and does not discover comparison videos as extra episodes.
    exported = exporter.discover(dataset)
    assert len(exported) == 2
    assert next(item for item in exported if item['phase'] == 'release')['annotation']['point_xy'] == [60, 60]
    assert review.run(args) == 0  # Now correct: no new records or writes.
    assert len(pipeline.read_json(dataset/'review_errors.json')) == 1
    assert len(calls) == 1


def test_bad_correction_restores_original_but_keeps_both_videos(dataset, args, monkeypatch):
    calls = install_fakes(monkeypatch, repair_passes=False)
    before = snapshot(dataset)
    assert review.run(args) == 1
    assert snapshot(dataset) == before
    record = pipeline.read_json(dataset/'review_errors.json')[0]
    assert record['corrected'] is False and '修正后仍未通过' in record['error']
    assert (dataset/record['before_video']).read_bytes() == b'old video'
    assert (dataset/record['after_video']).read_bytes() == b'new video'
    assert len(calls) == 1  # No retry state machine.


def test_processing_error_restores_partial_outputs(dataset, args, monkeypatch):
    install_fakes(monkeypatch)
    before = snapshot(dataset)
    def fail(ep, args):
        (ep.root/'visualization.mp4').write_bytes(b'partial video')
        (ep.root/'target_mask.png').write_bytes(b'partial mask')
        raise RuntimeError('detector unavailable')
    monkeypatch.setattr(pipeline, 'process_release', fail)
    assert review.run(args) == 1
    assert snapshot(dataset) == before
    record = pipeline.read_json(dataset/'review_errors.json')[0]
    assert not record['corrected'] and record['after_video'] is None
    assert (dataset/record['before_video']).read_bytes() == b'old video'


def test_pickup_fix_does_not_rewrite_correct_release(dataset, args, monkeypatch):
    calls = install_fakes(monkeypatch, wrong='pickup')
    before = (dataset/'release/demo/take-01/annotation.json').read_bytes()
    assert review.run(args) == 0
    assert calls == [dataset/'pickup/demo/take-01']
    assert (dataset/'release/demo/take-01/annotation.json').read_bytes() == before


class ImageEpisode:
    def __init__(self, root):
        self.root, self.camera, self.fps, self.n = root, pipeline.CAMERA, 10, 8
        self.table = SimpleNamespace(column_names=[self.camera, 'observation.images.cam_left_wrist'])
    def image(self, index, camera=None):
        return Image.new('RGB', (100, 80), 'red')


@pytest.fixture
def image_episode(tmp_path):
    ep = ImageEpisode(tmp_path)
    ann = {'phase': 'release', 'settled_frame': 7, 'settled_bbox_xyxy': [40, 40, 61, 61],
           'settled_contact_xy': [50., 50.], 'point_xy': [50., 50.], 'point_normalized': [.5, .625],
           'contact_mode': 'centroid', 'mapping': {}}
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[40:61, 40:61] = 255
    Image.fromarray(mask).save(tmp_path/'target_mask.png')
    pipeline.write_json(tmp_path/'annotation.json', ann)
    return ep, ann


def test_static_release_point_matches_future_position(image_episode, monkeypatch):
    ep, ann = image_episode
    monkeypatch.setattr(pipeline, 'verified_static_camera', lambda *args: {'method': 'verified static'})
    assert review.release_point(ep, ann) == []
    ann['point_xy'] = [80, 20]
    assert '首帧释放点未正确映射到物体最终放置位置' in review.release_point(ep, ann)


def test_moving_camera_rechecks_mapping(image_episode, monkeypatch):
    ep, ann = image_episode
    monkeypatch.setattr(pipeline, 'verified_static_camera', lambda *args: None)
    with pytest.raises(ValueError, match='缺少桌面坐标映射'):
        review.release_point(ep, ann)
    ann['mapping']['table_geometry'] = {'confirmed': True}
    ann['point_xy'], ann['point_normalized'] = [40, 50], [.4, .625]
    monkeypatch.setattr(pipeline, 'map_table_point', lambda *args: ([40, 50], {}))
    assert review.release_point(ep, ann) == []


def test_review_preserves_object_color_and_does_not_ask_vlm_to_guess_initial_point(image_episode, args, monkeypatch):
    ep, ann = image_episode
    monkeypatch.setattr(pipeline, 'Episode', lambda *args: ep)
    monkeypatch.setattr(pipeline, 'verified_static_camera', lambda *args: {'static': True})
    class FakeVLM:
        def __init__(self, args):
            pass
        def ask(self, images, indices, prompt, audit, name, extra_cameras):
            assert 0 in indices and ann['settled_frame'] in indices
            assert 'observation.images.cam_left_wrist' in extra_cameras
            assert 'initial-frame destination is checked separately' in prompt
            assert images.image(7, review.MARKED).getpixel((45, 45)) == (255, 0, 0)
            return {'same_object': True, 'box_correct': True, 'point_correct': True, 'confidence': .95}
    monkeypatch.setattr(pipeline, 'VLM', FakeVLM)
    assert review.inspect_annotation(ep.root, 'release', args, ep.root/'audit') == []
