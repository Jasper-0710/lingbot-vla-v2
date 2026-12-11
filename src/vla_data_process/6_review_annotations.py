#!/usr/bin/env python3
"""检查框内物体与实际抓放物体是否一致、释放点是否正确；原位纠错，保存前后视频。"""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import logging
from pathlib import Path
import shutil
import tempfile
import uuid

import numpy as np
from PIL import Image, ImageDraw

import aloha_pipeline as pipeline
from run_pipeline import SETTINGS, build_index

LOG = logging.getLogger('review')
# Only files modified by process_pickup/process_release/finalize_annotation.
# Recordings and action/state parquet files are never copied or rewritten.
GENERATED_FILES = (
    'annotation.json', 'episode.json', 'first_frame.png', 'first_frame_annotated.png',
    'visualization.mp4', 'settled_frame.png', 'settled_mask_contact.png', 'target_mask.png',
    'raw/meta/tasks.jsonl', 'raw/meta/episodes.jsonl',
)
MARKED = 'review.outline_only_main_camera'


def release_point(ep, ann):
    """Verify the point numerically against the mask and rechecked camera mapping.

    The VLM checks physical identity and the settled contact location; it does
    not guess the meaning of an empty destination pixel in the initial frame.
    """
    with Image.open(ep.root/'target_mask.png') as image:
        mask = np.asarray(image.convert('L')) > 0
    w, h = ep.image(0).size
    if mask.shape != (h, w) or not mask.any():
        raise ValueError('释放物体的分割区域为空或尺寸不正确')
    contact = pipeline.contact_point(mask, ann['contact_mode'])
    stored_contact = np.asarray(ann['settled_contact_xy'], dtype=float)
    point = np.asarray(ann['point_xy'], dtype=float)
    if any(value.shape != (2,) or not np.isfinite(value).all() for value in (stored_contact, point)):
        raise ValueError('释放点坐标无效')
    if not (0 <= point[0] < w and 0 <= point[1] < h):
        raise ValueError('首帧释放点超出图像范围')
    final = ep.image(ann['settled_frame'])
    static = pipeline.verified_static_camera(ep.image(0), final, contact, mask)
    if static is not None:
        expected = contact
    else:
        geometry = ann.get('mapping', {}).get('table_geometry')
        if not geometry:
            raise ValueError('相机并非已验证的固定视角，且缺少桌面坐标映射依据')
        expected, _ = pipeline.map_table_point(ep.image(0), final, contact, mask, geometry)
    errors = []
    if np.linalg.norm(stored_contact-contact) > 2:
        errors.append('落稳帧接触点不符合分割区域及接触点规则')
    if np.linalg.norm(point-np.asarray(expected)) > 2:
        errors.append('首帧释放点未正确映射到物体最终放置位置')
    normalized = np.asarray(ann.get('point_normalized', []), dtype=float)
    if normalized.shape != (2,) or not np.allclose(normalized, point/[w, h], atol=1e-6):
        errors.append('释放点的像素坐标与归一化坐标不一致')
    return errors


class ReviewImages:
    def __init__(self, ep, ann):
        self.ep, self.ann = ep, ann
        self.camera, self.fps = ep.camera, ep.fps

    def image(self, index, camera=None):
        if camera != MARKED:
            return self.ep.image(index, camera)
        image = self.ep.image(index).convert('RGB')
        reference = 0 if self.ann['phase'] == 'pickup' else self.ann['settled_frame']
        if index == reference:
            draw = ImageDraw.Draw(image)
            box = self.ann['bbox_xyxy'] if reference == 0 else self.ann['settled_bbox_xyxy']
            draw.rectangle(box, outline='red', width=2)
            if self.ann['phase'] == 'release':
                x, y = self.ann['settled_contact_xy']
                draw.line((x-6, y, x+6, y), fill='blue', width=1)
                draw.line((x, y-6, x, y+6), fill='blue', width=1)
        return image


def inspect_annotation(root, phase, args, audit):
    ep = pipeline.Episode(root, args.camera)
    ann = pipeline.read_json(root/'annotation.json')
    errors = []
    w, h = ep.image(0).size
    key = 'bbox_xyxy' if phase == 'pickup' else 'settled_bbox_xyxy'
    box = np.asarray(ann[key], dtype=float)
    if (box.shape != (4,) or not np.isfinite(box).all()
            or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
        return ['物体检测框坐标无效或超出图像范围']
    indices = pipeline.sample_indices(0, ep.n, args.samples)
    prompt = (
        'Check whether the red outline encloses the SAME physical object actually held by the gripper '
        'during this action, not a similar object that stayed on the table. Follow motion and wrist '
        'views. Use raw images for object appearance; the duplicate review view adds only an outline '
        'and possibly a tiny blue cross. Blue marks are annotations, NOT object colors. '
        'Do not trust previous object labels. '
    )
    fields = {'same_object': '实际抓放物体与检测框中的物体不一致', 'box_correct': '检测框的位置或范围不正确'}
    if phase == 'pickup':
        prompt += f'FRAME 0 bbox {ann[key]} must enclose the object subsequently grasped and lifted. '
    else:
        idx = ann['settled_frame']
        if type(idx) is not int or not 0 < idx < ep.n:
            return ['释放物体的落稳帧无效']
        indices = sorted(set(indices + [idx]))
        try:
            errors.extend(release_point(ep, ann))
        except (ValueError, KeyError, OSError) as exc:
            errors.append('释放点几何检查失败：'+str(exc))
        prompt += (
            f'The object HELD at FRAME 0 must be the object released and settled in bbox {ann[key]} '
            f'at FRAME {idx}. The blue cross at {ann["settled_contact_xy"]} is in this SETTLED frame. '
            f'Contact mode={ann["contact_mode"]}: centroid means the approximate center of the lying '
            'object footprint (it need not be the lowest visible pixel); bottom means the base of '
            'an upright object. Check this settled contact location and object pose. '
            'The initial-frame destination is checked separately by camera registration. '
            'An empty destination before placement is expected. Never replace the destination '
            'with the initial gripper position or the original pickup location. '
        )
        fields['point_correct'] = '释放接触点或接触点规则不符合实际放置物体'
    prompt += ('Return JSON: '+', '.join(f'"{name}":true/false' for name in fields)+
               ', "confidence":0..1, "reason":"specific evidence", '
               '"correction_hint":"how to correct errors". If uncertain, give low confidence.')
    wrists = [name for name in ep.table.column_names
              if name.startswith('observation.images.') and 'wrist' in name and name != ep.camera]
    verdict = pipeline.VLM(args).ask(ReviewImages(ep, ann), indices, prompt, audit, 'review',
                                    extra_cameras=wrists+[MARKED])
    if type(verdict.get('confidence')) not in (int, float):
        raise ValueError('复核模型未返回有效置信度')
    pipeline.confident(verdict, args.min_confidence)
    if any(type(verdict.get(name)) is not bool for name in fields):
        raise ValueError('复核模型未返回完整的布尔判断')
    for name, reason in fields.items():
        if not verdict[name]:
            errors.append(reason+'：'+str(verdict.get('reason', '')))
    if errors and verdict.get('correction_hint'):
        errors.append('修正建议：'+str(verdict['correction_hint']))
    return errors


def repair(root, phase, args, errors, comparison):
    """Modify this episode in place. Restore generated files if correction fails."""
    comparison.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root/'visualization.mp4', comparison/'before.mp4')
    pipeline.write_json(comparison/'before_annotation.json', pipeline.read_json(root/'annotation.json'))
    with tempfile.TemporaryDirectory(prefix='vla-review-backup-') as folder:
        backup = Path(folder)
        for name in GENERATED_FILES:
            if (root/name).exists():
                (backup/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root/name, backup/name)
        try:
            correction = copy.copy(args)
            correction.fresh_vlm = True
            correction.review_feedback = '\nFinal annotation review found these errors; re-identify and correct them:\n'+'\n'.join(errors)
            processor = pipeline.process_pickup if phase == 'pickup' else pipeline.process_release
            processor(pipeline.Episode(root, args.camera), correction)
            shutil.copy2(root/'visualization.mp4', comparison/'after.mp4')
            pipeline.write_json(comparison/'after_annotation.json', pipeline.read_json(root/'annotation.json'))
            remaining = inspect_annotation(root, phase, args, comparison/'check')
            if remaining:
                raise ValueError('修正后仍未通过：'+'；'.join(remaining))
        except BaseException:
            for name in GENERATED_FILES:
                if (backup/name).exists():
                    shutil.copy2(backup/name, root/name)
                else:
                    (root/name).unlink(missing_ok=True)
            raise


def run(args):
    output = args.input.resolve()
    if not all((output/phase).is_dir() for phase in ('pickup', 'release')):
        raise ValueError(f'不是包含 pickup/release 的处理结果目录：{output}')
    report_path = output/'review_errors.json'
    with (output/'.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = pipeline.read_json(report_path) if report_path.exists() else []
        if not isinstance(records, list):
            raise ValueError('review_errors.json 应为错误记录列表')
        selected = sorted({str(path.parent.relative_to(output/phase))
                           for phase in ('pickup', 'release')
                           for path in (output/phase).rglob('annotation.json')
                           if not args.episode or args.episode in str(path.parent.relative_to(output/phase))})
        if not selected:
            raise ValueError('没有找到待复核数据')
        failed, changed = False, False
        for relative in selected:
            for phase in ('pickup', 'release'):
                root = output/phase/relative
                LOG.info('复核 %s / %s', relative, phase)
                record = None
                try:
                    with tempfile.TemporaryDirectory(prefix='vla-review-') as folder:
                        errors = inspect_annotation(root, phase, args, Path(folder))
                        if not errors:
                            LOG.info('正确，保持不变：%s / %s', relative, phase)
                            continue
                        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
                        comparison = output/'review_comparisons'/relative/phase/stamp
                        record = {'episode': relative, 'phase': phase, 'errors': errors,
                                  'corrected': False, 'before_video': None, 'after_video': None}
                        records.append(record)
                        pipeline.write_json(report_path, records)
                        # Keep the visual evidence only for problematic episodes.
                        comparison.mkdir(parents=True)
                        shutil.copytree(folder, comparison/'review')
                    try:
                        repair(root, phase, args, errors, comparison)
                        record['corrected'] = True
                        changed = True
                        LOG.info('已原位修正：%s / %s', relative, phase)
                    finally:
                        for label in ('before', 'after'):
                            path = comparison/(label+'.mp4')
                            if path.exists():
                                record[label+'_video'] = str(path.relative_to(output))
                except (Exception, KeyboardInterrupt) as exc:
                    failed = True
                    if record is None:
                        record = {'episode': relative, 'phase': phase,
                                  'errors': ['复核执行失败，未判定标注是否错误'], 'corrected': False}
                        records.append(record)
                    record['error'] = str(exc) or '用户中断'
                    LOG.error('%s / %s：%s', relative, phase, record['error'])
                    pipeline.write_json(report_path, records)
                    if isinstance(exc, KeyboardInterrupt):
                        raise
                pipeline.write_json(report_path, records)
        pipeline.write_json(report_path, records)  # [] when everything is correct on the first run.
        if changed:
            build_index(output)
        LOG.info('结束；错误记录：%s', report_path)
        return int(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parent/'configs/pipeline_config.json')
    parser.add_argument('--input', type=Path, help='processed_data 目录；默认读取配置 output')
    parser.add_argument('--episode', help='只复核编号包含该字符串的数据')
    cli = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    try:
        cli.config = cli.config.expanduser().resolve()
        config = pipeline.read_json(cli.config)
        args = pipeline.parser('pickup').parse_args([])
        for name in SETTINGS & config.keys():
            setattr(args, name, config[name])
        args.input = (cli.input.expanduser() if cli.input else
                      cli.config.parent/Path(config.get('output', 'processed_data')).expanduser()).resolve()
        args.episode, args.fresh_vlm = cli.episode, True
        if args.samples < 2 or not 0 <= args.min_confidence <= 1:
            raise ValueError('samples 至少为 2，min_confidence 必须在 0～1 之间')
        return run(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as exc:
        LOG.error('%s', exc)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
