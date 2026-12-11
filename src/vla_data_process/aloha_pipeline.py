"""Shared implementation for numbered ALOHA post-processing commands.

All ranges are [start, end); all geometry uses full-resolution cam_high pixels.
Source recordings are never modified. Service responses and sampled frames are audited.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
import requests

LOG = logging.getLogger('aloha')
CAMERA = 'observation.images.cam_high'
VERSION = 1
TARGET_STYLE_VERSION = 2
SPLIT_POLICY_VERSION = 2
TARGET_RULE = '''Use the shortest unambiguous English target phrase, normally 2-8 words.
Keep only necessary category, color/shape and one simple location. Examples: "left banana",
"right banana", "green rectangular object on the right". If there are two similar objects,
left/right is enough; use an ordinal only when needed. Do not enumerate relationships to other
objects or describe actions/poses when a simple location already identifies the object.
Only add a landmark if color/shape/side/ordinal cannot distinguish it. Maximum 12 words.'''


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def write_jsonl(path, values):
    Path(path).write_text(''.join(json.dumps(v, ensure_ascii=False, allow_nan=False) + '\n' for v in values), encoding='utf-8')


class Episode:
    def __init__(self, root, camera=CAMERA):
        self.root = Path(root)
        self.info = read_json(self.root / 'raw/meta/info.json')
        files = sorted((self.root / 'raw/data').glob('*/*.parquet'))
        if len(files) != 1:
            raise ValueError(f'{root}: expected one parquet episode, found {len(files)}')
        self.table = pq.read_table(files[0])
        self.camera = camera
        self.fps = float(self.info['fps'])
        self.n = len(self.table)
        if self.n < 2 or camera not in self.table.column_names or self.fps <= 0:
            raise ValueError('Invalid episode length, fps, or camera')
        if len(set(self.table['episode_index'].to_pylist())) != 1:
            raise ValueError('Multiple episodes in a single source file are not supported')

    def image(self, index, camera=None):
        value = self.table[camera or self.camera][int(index)].as_py()
        if value.get('bytes') is not None:
            source = io.BytesIO(value['bytes'])
        else:
            source = Path(value['path'])
            if not source.is_absolute():
                source = self.root / 'raw' / source
        with Image.open(source) as im:
            return im.copy()


def sample_indices(start, end, count):
    return sorted(set(np.linspace(start, end - 1, min(count, end-start), dtype=int).tolist()))


class VLM:
    def __init__(self, args):
        self.args = args

    def ask(self, episode, indices, prompt, audit, name, extra_cameras=None):
        audit = Path(audit)
        audit.mkdir(parents=True, exist_ok=True)
        content = [{'type': 'text', 'text': prompt + '\nReturn one JSON object only. No markdown.'}]
        cameras=[episode.camera]+list(extra_cameras or [])
        thumb = Image.new('RGB', (320 * 4, 262 * math.ceil(len(indices)*len(cameras)/4)), 'white')
        draw = ImageDraw.Draw(thumb)
        j=0
        for idx in indices:
            for camera in cameras:
                im = episode.image(idx,camera).convert('RGB')
                w, h = im.size
                im.thumbnail((self.args.max_image_dim, self.args.max_image_dim))
                buf = io.BytesIO()
                im.save(buf, format='JPEG', quality=88)
                content.extend([
                    {'type': 'text', 'text': f'FRAME {idx}, camera={camera}, time={idx/episode.fps:.4f}s, original_size={w}x{h}'},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()}}
                ])
                im.thumbnail((320, 240))
                thumb.paste(im, (j % 4 * 320, j // 4 * 262 + 22))
                draw.text((j % 4 * 320 + 4, j // 4 * 262 + 4), f'frame {idx} {camera.split(".")[-1]}', fill='black')
                j+=1
        payload = {'model': self.args.model, 'messages': [{'role': 'user', 'content': content}],
                   'temperature': 0, 'max_tokens': 4096,
                   'chat_template_kwargs': {'enable_thinking': False}}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        cached = audit / f'{name}.json'
        if cached.exists() and not getattr(self.args, 'fresh_vlm', False):
            old = read_json(cached)
            if old.get('request_sha256') == digest:
                LOG.info('VLM cache hit: %s', name)
                return old['result']
            LOG.info('VLM cache miss (request changed): %s', name)
        thumb.save(audit / f'{name}.jpg')
        LOG.info('VLM request %s: %d frames', name, len(indices))
        response = requests.post(self.args.vlm_url.rstrip('/') + '/chat/completions',
                                 headers={'Authorization': f'Bearer {self.args.api_key}'},
                                 json=payload, timeout=(10, self.args.timeout))
        response.raise_for_status()
        raw = response.json()
        message = raw['choices'][0]['message'].get('content') or ''
        # Preserve even malformed replies for diagnosis.
        write_json(audit / f'{name}_response.json', raw)
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', message.strip())
        try:
            value = json.loads(text)
        except ValueError:
            value = json.loads(text[text.find('{'):text.rfind('}')+1])
        if not isinstance(value, dict):
            raise ValueError('VLM response must be a JSON object')
        write_json(cached, {'request_sha256': digest, 'model': self.args.model,
                           'prompt': prompt, 'frame_indices': indices, 'cameras':cameras, 'result': value})
        return value


def confident(value, minimum):
    c = value.get('confidence')
    if not isinstance(c, (float, int)) or not minimum <= c <= 1:
        raise ValueError(f'VLM confidence below {minimum}: {value}')


def frame_number(value, name, n):
    i = value.get(name)
    if type(i) is not int or not 0 <= i < n:
        raise ValueError(f'Invalid {name}: {i}')
    return i


def ask_observed_frames(vlm, ep, indices, prompt, audit, name, keys, min_confidence):
    """Retry invalid frame selections without inventing or rounding unseen frame IDs."""
    allowed = list(indices)
    constrained = (prompt + '\nAllowed FRAME IDs (absolute IDs, not positions in this list): '
                   + json.dumps(allowed)
                   + '\nEvery requested frame field must be an integer from this exact list. '
                   'Do not interpolate a frame ID between images.')
    for attempt in range(3):
        request_name = name if attempt == 0 else f'{name}_selection_retry_{attempt}'
        value = vlm.ask(ep, allowed, constrained, audit, request_name)
        confident(value, min_confidence)
        try:
            selected = [frame_number(value, key, ep.n) for key in keys]
            if any(frame not in allowed for frame in selected):
                raise ValueError(f'Selected frames {selected} are not all in the supplied FRAME IDs')
            if len(selected) == 2 and selected[0] >= selected[1]:
                raise ValueError('Pickup completion must precede placement start')
            return value
        except ValueError as exc:
            if attempt == 2:
                raise ValueError(f'{name}: invalid frame selection after 3 attempts: {exc}') from exc
            LOG.warning('%s: %s; requesting a corrected selection (%d/2)', name, exc, attempt+1)
            constrained += ('\nRejected response: ' + json.dumps(value)
                            + f'\nValidation error: {exc}. Re-examine the supplied images and select '
                            'only their absolute FRAME IDs. Keep the event definition unchanged. '
                            'If the event lies between samples, select the best observed candidate; '
                            'the next refinement will inspect neighboring frames.')


def english(value, key):
    text = value.get(key)
    if not isinstance(text, str) or not text.strip() or re.search(r'[\u3400-\u9fff]', text):
        raise ValueError(f'{key} must be an unambiguous English description')
    return text.strip()


SPLIT_PROMPT = '''Analyze the complete ALOHA pick-and-place sequence chronologically.
Identify TWO milestones, not just a single cut:
1. pickup_complete_frame: the initial successful grasp AND upward lift are complete; the object
is securely held clear of the original table at a raised carry pose. NOT gripper closure/lift onset.
A gripper may close and then pause ON or just above the table for several seconds BEFORE lifting.
That pre-lift pause is still PICKUP, never intermediate holding. Track the whole gripper/object
UPWARD trajectory until it stops rising into its raised carry pose. pickup_complete_frame is
at the END of that upward trajectory, not at first contact, closure, or the first airborne frame.
Check subsequent frames to make sure the initial upward lift is truly finished.
2. placement_start_frame: AFTER the holding interval, purposeful sustained motion toward the
final placement begins (transport toward the destination or lowering). This is BEFORE table
contact and gripper opening. Small oscillations, shaking, repositioning in the air and pauses
while holding the object belong to the INTERMEDIATE HOLD interval, not to purposeful placement.
The hold may last several seconds. Include the whole idle/shaking interval between milestones.
If there is no hold interval, placement starts immediately after pickup completion.
Choose both milestone IDs from the supplied frames; pickup_complete_frame < placement_start_frame.
We will divide the intermediate hold between pickup and release, so the pickup ending is natural.
Return {"pickup_complete_frame":integer, "placement_start_frame":integer, "confidence":0..1,
"object_name":"English category", "reason":"visual evidence distinguishing lift, idle shaking, and purposeful placement"}.
If a complete successful action is not visible, set confidence to 0.'''


def balanced_split(pickup_complete, placement_start, n, ratio=.5):
    """Frames after completion and before placement are shared without overlap or frame loss."""
    if not (0 <= pickup_complete < placement_start < n and 0 <= ratio <= 1):
        raise ValueError('Invalid pickup/hold/placement ordering or transition ratio')
    hold_start = pickup_complete + 1
    split = hold_start + int((placement_start-hold_start)*ratio + .5)
    if not 1 <= split < n-1:
        raise ValueError('Split would create an empty or unusable phase')
    return split


def later_settled_interval(states, cut, fps):
    """Detect a nearby quiet interval only when a proposed cut is in fast arm motion."""
    q = np.asarray(states,dtype=float)
    if q.ndim != 2 or not np.isfinite(q).all():
        return None
    n = len(q)
    radius = max(1,round(.2*fps))
    indices = np.arange(n)
    motion = np.linalg.norm(q[np.minimum(indices+radius,n-1)]-q[np.maximum(indices-radius,0)],axis=1)
    threshold = max(1e-6,float(np.quantile(motion,.95))*.15)
    if motion[cut] <= 1.5*threshold:
        return None
    end = min(n-max(2,round(.5*fps)),cut+round(2*fps))
    start = None
    for i in range(cut,end):
        if motion[i] <= threshold:
            if start is None:
                start=i
        elif start is not None:
            if i-start >= max(2,round(.2*fps)):
                return {'hold_frame_range':[start,i], 'original_split_frame':cut,
                        'motion_at_original_cut':float(motion[cut]),'quiet_threshold':threshold,
                        'method':'joint displacement over +/-0.2s; quiet interval within next 2s'}
            start=None
    # Require both ends: an unfinished low-motion tail may be the final released rest.
    return None


def check_cut_motion(ep, split, args, vlm, audit):
    if 'observation.state' not in ep.table.column_names:
        return None
    names=ep.info['features']['observation.state'].get('names')
    if not isinstance(names,list) or not names:
        return None
    indices=[i for i,name in enumerate(names) if 'gripper' not in str(name).lower()]
    if not indices:
        return None
    q=np.asarray(ep.table['observation.state'].to_pylist(),dtype=float)[:,indices]
    candidate=later_settled_interval(q,split,ep.fps)
    if candidate is None:
        return None
    lo,hi=candidate['hold_frame_range']
    candidate_cut=balanced_split(lo-1,hi,ep.n,args.transition_ratio)
    prompt=('Review this short interval in a pick-and-place recording. Joint motion indicates '
            'the arm has just settled after a fast movement and will move again afterward. '
            'Visually confirm that the target object is securely HELD by the gripper OFF the table '
            'throughout these frames, and has NOT yet been released. A pause with the object still '
            'on the original table or after release does not qualify. '
            'Return {"object_held_and_off_table":true/false,"before_release":true/false, '
            '"confidence":0..1,"reason":"visual evidence"}.')
    wrist_cameras=[name for name in ep.table.column_names if name.startswith('observation.images.') and 'wrist' in name and name != ep.camera]
    prompt += (' For each time, available wrist camera views supplement the main view. '
               'Inspect BOTH arms; one gripper may be empty while the OTHER holds the target. '
               'The target may be tiny or occluded in the main view, so use the active wrist view to confirm grasp.')
    evidence=vlm.ask(ep,sorted(set([lo,candidate_cut,hi-1])),prompt,audit,'hold_motion_review',extra_cameras=wrist_cameras)
    confident(evidence,args.min_confidence)
    if evidence.get('object_held_and_off_table') is not True or evidence.get('before_release') is not True:
        raise ValueError('Fast-motion split has no visually confirmed holding interval; review required')
    candidate.update(split_frame=candidate_cut,visual_confirmation=evidence)
    LOG.info('Moved fast-motion cut %d -> %d using confirmed hold [%d,%d)',split,candidate_cut,lo,hi)
    return candidate


def find_split(ep, args, audit):
    vlm = VLM(args)
    samples = sample_indices(0, ep.n, args.samples)
    value = ask_observed_frames(vlm,ep,samples,SPLIT_PROMPT,audit,'split_coarse',
                                ('pickup_complete_frame','placement_start_frame'),args.min_confidence)
    history = [value]
    milestones = {}
    for key in ('pickup_complete_frame','placement_start_frame'):
        frame = frame_number(value,key,ep.n)
        indices = samples
        for iteration in range(4):
            pos = indices.index(frame)
            lo = indices[max(0,pos-1)]
            hi = indices[min(len(indices)-1,pos+1)]+1
            dense = sample_indices(lo,hi,args.samples)
            prompt = (SPLIT_PROMPT + '\nGlobal evidence: '+json.dumps(history[0])
                      + f'\nRefine ONLY {key} within these local frames; retain the global event meaning. '
                      'For this refinement return {"frame_index":integer,"confidence":0..1,"reason":"visual evidence"}. '
                      'Choose a supplied frame ID.')
            refined = ask_observed_frames(vlm,ep,dense,prompt,audit,f'{key}_refine_{iteration}',
                                          ('frame_index',),args.min_confidence)
            frame = frame_number(refined,'frame_index',ep.n)
            history.append({'milestone':key,**refined})
            if hi-lo <= args.samples:
                break
            indices = dense
        milestones[key] = frame
    split = balanced_split(milestones['pickup_complete_frame'],milestones['placement_start_frame'],ep.n,args.transition_ratio)
    motion_check=check_cut_motion(ep,split,args,vlm,audit)
    visual_milestones=dict(milestones)
    if motion_check is not None:
        lo,hi=motion_check['hold_frame_range']
        milestones={'pickup_complete_frame':lo-1,'placement_start_frame':hi}
        split=motion_check['split_frame']
    history.append({'milestones':milestones, 'hold_frame_range':[milestones['pickup_complete_frame']+1,milestones['placement_start_frame']],
                    'pickup_hold_frames':split-milestones['pickup_complete_frame']-1,
                    'release_hold_frames':milestones['placement_start_frame']-split,
                    'transition_ratio':args.transition_ratio, 'split_frame':split,
                    'vlm_milestones':visual_milestones,'motion_check':motion_check})
    return split, history


def replace_column(table, name, values):
    field = table.schema.field(name)
    return table.set_column(table.schema.get_field_index(name), field, pa.array(values, type=field.type))


def slice_table(ep, start, end):
    table = ep.table.slice(start, end-start)
    n = len(table)
    for name in ('frame_index', 'index'):
        table = replace_column(table, name, np.arange(n))
    for name in ('episode_index', 'task_index'):
        table = replace_column(table, name, np.zeros(n, dtype=int))
    table = replace_column(table, 'timestamp', np.arange(n)/ep.fps)
    if 'recording.elapsed_time' in table.column_names:
        a = np.asarray(table['recording.elapsed_time'].to_pylist())
        table = replace_column(table, 'recording.elapsed_time', a-a[0])
    if 'recording.segment_index' in table.column_names:
        a = table['recording.segment_index'].to_pylist()
        # Preserve segment changes, with phase-local segment IDs.
        local = np.cumsum([0] + [int(a[i] != a[i-1]) for i in range(1, n)])
        table = replace_column(table, 'recording.segment_index', local)
    # Resolve external image references before moving the dataset; embedded bytes stay exact.
    for name, feature in ep.info['features'].items():
        if feature['dtype'] in ('image', 'depth'):
            vals = table[name].to_pylist()
            changed = False
            for val in vals:
                if val.get('bytes') is None:
                    p = Path(val['path'])
                    val['bytes'] = (p if p.is_absolute() else ep.root/'raw'/p).read_bytes()
                    changed = True
                if val.get('path') is not None:
                    val['path'] = None
                    changed = True
            if changed:
                table = replace_column(table, name, vals)
    return table


def compute_stats(ep, table, start):
    stats = {}
    n = len(table)
    for name, feature in ep.info['features'].items():
        if feature['dtype'] in ('image', 'depth'):
            # Exact streaming pixel/channel statistics; depth stays in native uint16 units.
            is_rgb = feature['dtype'] == 'image'
            total = total_sq = low = high = None
            pixels = 0
            for i in range(start, start+n):
                im = ep.image(i, name)
                arr = np.asarray(im.convert('RGB') if is_rgb else im, dtype=np.float64)
                arr = arr.reshape(-1, 3 if is_rgb else 1) / (255. if is_rgb else 1.)
                amin, amax = arr.min(0), arr.max(0)
                total = arr.sum(0) if total is None else total + arr.sum(0)
                total_sq = np.square(arr).sum(0) if total_sq is None else total_sq + np.square(arr).sum(0)
                low = amin if low is None else np.minimum(low, amin)
                high = amax if high is None else np.maximum(high, amax)
                pixels += len(arr)
            mean = total / pixels
            sd = np.sqrt(np.maximum(0, total_sq/pixels-mean**2))
            def shape(a):
                return a.reshape(-1, 1, 1).tolist() if is_rgb else a.tolist()
            stats[name] = dict(min=shape(low), max=shape(high), mean=shape(mean), std=shape(sd), count=[n])
        else:
            arr = np.asarray(table[name].to_pylist(), dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            stats[name] = {k: v.tolist() for k, v in dict(min=arr.min(0), max=arr.max(0), mean=arr.mean(0), std=arr.std(0)).items()}
            stats[name]['count'] = [n]
    return stats


def render_video(ep, path, start=0, end=None, overlay=None, preview_seconds=0, overlay_all_frames=False):
    end = ep.n if end is None else end
    first = ep.image(start).convert('RGB')
    w, h = first.size
    path = Path(path)
    tmp = path.with_name(path.stem + '.tmp.mp4')
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', f'{w}x{h}', '-r', str(ep.fps), '-i', '-', '-an', '-c:v', 'libx264',
           '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(tmp)]
    with tempfile.TemporaryFile() as stderr:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr)
        try:
            marked = overlay(first.copy()) if overlay else first
            for _ in range(round(preview_seconds * ep.fps)):
                proc.stdin.write(marked.tobytes())
            for i in range(start, end):
                frame = ep.image(i).convert('RGB')
                if overlay and (i == start or overlay_all_frames):
                    frame = overlay(frame)
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            code = proc.wait()
            if code:
                stderr.seek(0)
                raise RuntimeError(stderr.read().decode())
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def save_phase(ep, dest, phase, start, end, split_record, args):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=dest.name+'.tmp-', dir=dest.parent))
    try:
        raw = temp/'raw'
        (raw/'meta').mkdir(parents=True)
        (raw/'data/chunk-000').mkdir(parents=True)
        table = slice_table(ep, start, end)
        pq.write_table(table, raw/'data/chunk-000/episode_000000.parquet', compression='zstd')
        instruction = 'Pick up the target object.' if phase == 'pickup' else 'Place the held object at the target point.'
        info = dict(ep.info)
        info.update(total_episodes=1, total_frames=len(table), total_tasks=1, total_videos=0,
                    total_chunks=1, splits={'train':'0:1'}, video_path=None,
                    data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet')
        write_json(raw/'meta/info.json', info)
        write_jsonl(raw/'meta/tasks.jsonl', [{'task_index': 0, 'task': instruction}])
        segments = []
        if 'recording.segment_index' in table.column_names:
            seg = table['recording.segment_index'].to_pylist()
            segments = [{'segment_index':s, 'start_frame':i} for i,s in enumerate(seg) if i == 0 or s != seg[i-1]]
        write_jsonl(raw/'meta/episodes.jsonl', [{'episode_index':0, 'tasks':[instruction], 'length':len(table),
                    'segments': segments, 'recorded_duration_seconds':len(table)/ep.fps,
                    'duration_seconds':len(table)/ep.fps, 'end_reason':'phase_split', 'phase':phase}])
        LOG.info('Computing %s statistics (%d frames)', phase, len(table))
        write_jsonl(raw/'meta/episodes_stats.jsonl', [{'episode_index':0, 'stats':compute_stats(ep, table, start)}])
        if (ep.root/'raw/meta/realsense.json').exists():
            shutil.copy2(ep.root/'raw/meta/realsense.json', raw/'meta/realsense.json')
        provenance = {'source_episode': str(ep.root.resolve()), 'source_frame_range':[start,end],
                      'range_convention':'[start, end)', 'source_episode_index':ep.table['episode_index'][0].as_py(),
                      'source_timestamp_start':ep.table['timestamp'][start].as_py(), 'phase':phase,
                      'camera':ep.camera, 'split':split_record}
        write_json(temp/'provenance.json', provenance)
        write_json(temp/'episode.json', {'schema_version':VERSION, 'episode_id':f'{ep.root.parent.name}_{ep.root.name}_{phase}',
                   'phase':phase, 'frames':len(table), 'fps':ep.fps, 'native_episode_index':0,
                   'path':str(dest.resolve()), 'instruction':instruction, 'result':'completed', 'source':provenance})
        # Old annotations refer to different frames; keep them only as explicitly named provenance.
        original = temp/'source_metadata'
        original.mkdir()
        for name in ('episode.json', 'annotations.json', 'reference.png', 'placement_reference.png'):
            if (ep.root/name).exists():
                shutil.copy2(ep.root/name, original/name)
        ep.image(start).save(temp/'first_frame.png')
        render_video(ep, temp/'main.mp4', start, end)
        write_json(temp/'split_complete.json', {'version':VERSION, 'phase':phase, 'frames':len(table),
                   'source_frame_range':[start,end], 'split_frame':split_record['split_frame'],
                   'source_frames':split_record['source_frames'],
                   'source_signature':split_record['source_signature'],
                   'split_signature':split_record['split_signature'],
                   'split_policy_version':SPLIT_POLICY_VERSION, 'transition_ratio':args.transition_ratio})
        if dest.exists():
            shutil.rmtree(dest)
        temp.replace(dest)
        LOG.info('Split output ready: %s (%s, %d frames)', dest, phase, len(table))
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def detection_tools():
    name = 'aloha_detection_tools'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name('0_detect_and_seg_tools.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            # exec_module does not remove the entry we inserted.  Otherwise a
            # missing dependency (or interruption) poisons every later episode
            # with a half-initialized module lacking DetectionHandler.
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


def check_annotation_dependencies():
    """Import detection/segmentation tools without contacting any service."""
    try:
        detection_tools()
    except ImportError as exc:
        raise RuntimeError(
            f'检测/分割工具依赖加载失败：{exc}\n'
            f'当前 Python：{sys.executable}\n'
            '请在项目根目录、当前环境中执行：\n'
            f'  "{sys.executable}" -m pip install -r src/vla_data_process/requirements.txt\n'
            '安装后重新启动相同命令即可续跑；无需删除输出，也不要添加 --overwrite。'
        ) from exc


def detect_one(path, target, args):
    module = detection_tools()
    detector = module.DetectionHandler(base_url=args.detect_url,
                   config={'timeout':args.timeout, 'detect_model_name':args.detect_model, 'api_key':args.api_key})
    detections = detector.detect(path, target).detections
    if len(detections) != 1:
        raise ValueError(f'Ambiguous target {target!r}: {len(detections)} detections; refusing arbitrary selection')
    with Image.open(path) as im:
        w,h = im.size
    box = [round(v*s/1000) for v,s in zip(detections[0].bbox,[w,h,w,h])]
    box = [max(0,min(s-1,v)) for v,s in zip(box,[w,h,w,h])]
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError('Degenerate detection')
    return box


PICKUP_PROMPT = '''Analyze ONLY this pickup episode, using the result (object held/lifted at the
end) to trace the SAME physical object back to FRAME 0. Describe its identity and initial location.
The English target must describe its position in FRAME 0, not its final held
position. Do not confuse a banana with a similar yellow object. Check FRAME 0 is BEFORE the active
arm/gripper starts approaching/closing, and the target is visible and not already held.
Return {"target":"unambiguous English referring expression", "object_name":"English category",
"first_frame_before_motion":true/false, "target_visible_in_first_frame":true/false,
"confidence":0..1, "reason":"evidence tracing the object across time"}.''' + '\n' + TARGET_RULE

RELEASE_PROMPT = '''Analyze ONLY this release/placement episode chronologically. Determine which
object was held and then released. Select a supplied settled_frame where that SAME object rests
on the table AFTER fingers open, preferably after the gripper withdraws and the whole object is
visible. Describe the target at this final location in English. Confirm frame 0 is
before placement/opening. Choose contact_mode="bottom" for UPRIGHT bottles, cans, cups or tall
objects standing on a base; choose "centroid" for flat/lying objects including a lying bottle or
banana.
Return {"target":"English expression at final location", "object_name":"English category",
"settled_frame":integer, "first_frame_before_placement":true/false,
"object_released_and_settled":true/false, "contact_mode":"bottom" or "centroid",
"confidence":0..1, "reason":"identity, release, pose and table evidence"}.''' + '\n' + TARGET_RULE


def box_iou(a, b):
    intersection = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0, min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.


def concise_target(ep, index, box, description, args, object_name=None):
    """Shorten referring expressions, then verify unique detection of the SAME instance."""
    path = ep.root/('first_frame.png' if index == 0 else 'settled_frame.png')
    ep.image(index).save(path)
    prompt = (TARGET_RULE + f'\nIdentify the object inside original-pixel bbox {box} in FRAME {index}. '
              f'Prior identity evidence: {description!r}. This evidence may be verbose; simplify it. '
              f'Confirmed object identity: {object_name!r}. Keep this identity when simplifying. '
              'Preserve the established physical identity: a banana-shaped object is NOT necessarily a banana. '
              'Do not replace uncertain shape-based names with an unsupported category. '
              'Inspect other objects to ensure the short phrase identifies this instance uniquely. '
              'Return {"target":"short English phrase", "confidence":0..1}.')
    for attempt in range(3):
        value = VLM(args).ask(ep,[index],prompt,ep.root/'audit',f'concise_target_v{TARGET_STYLE_VERSION}_{attempt}')
        try:
            confident(value,args.min_confidence)
            target = english(value,'target')
            if len(target.split()) > 12:
                raise ValueError('Target exceeds 12 words; remove redundant relations')
            detected = detect_one(path,target,args)
            overlap = box_iou(box,detected)
            if overlap < .5:
                raise ValueError(f'Short target selected another object (bbox IoU={overlap:.3f})')
            return target, {'version':TARGET_STYLE_VERSION, 'reference_frame':index,
                            'verification_bbox_xyxy':detected, 'reference_bbox_iou':overlap}
        except ValueError as exc:
            if attempt == 2:
                # Preserve the already verified noun phrase if the model keeps replacing
                # a shape-based description with an unsupported category.
                head = re.split(r'\s+(?:lying|standing|on|below|above|to)\b|,',description, maxsplit=1)[0]
                head = re.sub(r'^the\s+','',head.strip(),flags=re.I)
                side = re.search(r'\bon\s+the\s+(?:far\s+)?(left|right)\b',description)
                candidate = head + (f' on the {side.group(1)}' if side else '')
                if candidate and len(candidate.split()) <= 12:
                    detected = detect_one(path,candidate,args)
                    overlap = box_iou(box,detected)
                    if overlap >= .5:
                        verification = {'version':TARGET_STYLE_VERSION,'reference_frame':index,
                                        'verification_bbox_xyxy':detected,'reference_bbox_iou':overlap,
                                        'method':'verified noun phrase with simple side'}
                        write_json(ep.root/'audit/concise_target_fallback.json',{'target':candidate,**verification})
                        return candidate,verification
                raise
            prompt += f'\nRejected phrase {value.get("target")!r}: {exc}. Correct it with only the minimum distinguishing detail.'


def refresh_target(ep, annotation, args):
    """Migrate existing annotations without changing split frames, bboxes, masks or points."""
    pickup = annotation['phase'] == 'pickup'
    idx = 0 if pickup else annotation['settled_frame']
    box = annotation['bbox_xyxy'] if pickup else annotation['settled_bbox_xyxy']
    target, verification = concise_target(ep,idx,box,annotation['target'],args,annotation['object_name'])
    annotation.update(target=target,target_style_version=TARGET_STYLE_VERSION,target_verification=verification)
    annotation['vlm'] = {**annotation['vlm'], 'target':target}
    overlay = overlay_box(box,target) if pickup else overlay_point(annotation['point_xy'],target)
    if not pickup:
        mask = np.asarray(Image.open(ep.root/'target_mask.png')) > 0
        canvas = np.array(ep.image(idx).convert('RGB'))
        canvas[mask] = (canvas[mask]*.55+np.array([0,180,255])*.45).astype(np.uint8)
        overlay_point(annotation['settled_contact_xy'],target)(Image.fromarray(canvas)).save(ep.root/'settled_mask_contact.png')
    finalize_annotation(ep,annotation,overlay,args)


def overlay_box(box, target):
    def draw(im):
        d = ImageDraw.Draw(im)
        d.rectangle(box, outline=(255,0,0), width=4)
        d.rectangle((0,0,im.width,24), fill='black')
        d.text((6,6), 'PICKUP: '+target, fill=(255,70,70))
        return im
    return draw


def overlay_point(point, target):
    def draw(im):
        d = ImageDraw.Draw(im)
        x,y = point
        d.ellipse((x-8,y-8,x+8,y+8), fill=(0,100,255), outline='white', width=2)
        d.line((x-15,y,x+15,y), fill=(0,100,255), width=2)
        d.line((x,y-15,x,y+15), fill=(0,100,255), width=2)
        d.rectangle((0,0,im.width,24), fill='black')
        d.text((6,6), 'RELEASE: '+target, fill=(60,150,255))
        return im
    return draw


def finalize_annotation(ep, value, overlay, args):
    point_mode = args.release_point_mode if value['phase'] == 'release' else 'first_frame'
    value.update(schema_version=VERSION, camera=ep.camera, image_size=list(ep.image(0).size),
                 coordinate_system='original image pixels; origin top-left; x right, y down',
                 reference_frame=0, source=read_json(ep.root/'provenance.json'),
                 visualization={'file':'visualization.mp4', 'preview_seconds':args.preview_seconds,
                 'preview_frames':round(args.preview_seconds*ep.fps),
                 'overlay_mode':point_mode,
                 'description':('Annotated first-frame hold, then the release point stays at the same first-frame pixel coordinates throughout the phase.'
                                if point_mode == 'persistent' else
                                'Annotated first-frame hold, followed by the original phase; first action frame is also annotated.')})
    overlay(ep.image(0).convert('RGB')).save(ep.root/'first_frame_annotated.png')
    render_video(ep, ep.root/'visualization.mp4', overlay=overlay, preview_seconds=args.preview_seconds,
                 overlay_all_frames=point_mode == 'persistent')
    LOG.info('Visualization ready: %s', ep.root/'visualization.mp4')
    instruction = (f"Pick up {value['target']}." if value['phase']=='pickup'
                   else f"Place the held {value['object_name']} at the marked point.")
    write_jsonl(ep.root/'raw/meta/tasks.jsonl', [{'task_index':0,'task':instruction}])
    episodes = [json.loads(line) for line in (ep.root/'raw/meta/episodes.jsonl').read_text().splitlines() if line.strip()]
    episodes[0]['tasks'] = [instruction]
    write_jsonl(ep.root/'raw/meta/episodes.jsonl', episodes)
    metadata = read_json(ep.root/'episode.json')
    metadata.update(instruction=instruction,target=value['target'],object=value['object_name'],annotation_file='annotation.json')
    write_json(ep.root/'episode.json',metadata)
    # Completion annotation is committed last so resume never skips unfinished video work.
    write_json(ep.root/'annotation.json', value)
    LOG.info('Annotation committed: %s', ep.root/'annotation.json')


def visualization_needs_refresh(annotation, args):
    expected = args.release_point_mode if annotation['phase'] == 'release' else 'first_frame'
    current = annotation.get('visualization', {})
    return (current.get('overlay_mode', 'first_frame') != expected
            or current.get('preview_seconds') != args.preview_seconds)


def refresh_visualization(ep, annotation, args):
    overlay = (overlay_point(annotation['point_xy'], annotation['target'])
               if annotation['phase'] == 'release' else
               overlay_box(annotation['bbox_xyxy'], annotation['target']))
    finalize_annotation(ep, annotation, overlay, args)


def process_pickup(ep, args):
    wrist_cameras=[name for name in ep.table.column_names if name.startswith('observation.images.') and 'wrist' in name and name != ep.camera]
    feedback = getattr(args, 'review_feedback', '')
    value = VLM(args).ask(ep, sample_indices(0,ep.n,args.samples), PICKUP_PROMPT + feedback,
                          ep.root/'audit', 'pickup_identity', extra_cameras=wrist_cameras if feedback else None)
    first = ep.root/'first_frame.png'
    ep.image(0).save(first)
    for attempt in range(3):
        try:
            confident(value,args.min_confidence)
            if value.get('first_frame_before_motion') is not True or value.get('target_visible_in_first_frame') is not True:
                raise ValueError('Pickup frame 0 is not a usable pre-action reference')
            target = english(value,'target')
            category = english(value,'object_name')
            box = detect_one(first,target,args)
            prompt=(f'Check pickup identity across time. FRAME 0 main-camera bbox {box} '
                    f'is described as {target!r}. Compare it with the object actually held at FRAME {ep.n-1}. '
                    'Use wrist views to see what is between the jaws; the other arm may be empty. '
                    'Is this initial bbox the SAME physical object that was picked up and lifted off the table? '
                    'Reject objects that remained on the table throughout. '
                    'Return {"same_held_object":true/false,"lifted_off_table":true/false, '
                    '"confidence":0..1,"reason":"visual identity evidence"}.')
            identity_check=VLM(args).ask(ep,[0,ep.n-1],prompt,ep.root/'audit',
                                        f'pickup_instance_check_{attempt}',extra_cameras=wrist_cameras)
            confident(identity_check,args.min_confidence)
            if identity_check.get('same_held_object') is not True or identity_check.get('lifted_off_table') is not True:
                raise ValueError('Selected detection is not the confirmed picked object: '+str(identity_check))
            break
        except ValueError as exc:
            if attempt == 2:
                raise
            history = read_json(ep.root/'provenance.json')['split']['history']
            hint = history[0].get('object_name','unknown')
            indices = sorted(set([0,ep.n//3,ep.n//2] + sample_indices(max(0,ep.n-round(ep.fps*1.5)),ep.n,6)))
            prompt = PICKUP_PROMPT + feedback + (
                f'\nThe initial analysis needs review: {exc}. '
                f'The full-sequence analysis suggested the category {hint!r}; treat this only '
                'as a hypothesis and verify it visually. These images emphasize the final held '
                'object and the initial scene. Trace the held object back to FRAME 0. '
                'For small objects examine color, shape and relationships carefully. '
                'Report low confidence honestly if the images still do not identify it.'
            )
            value = VLM(args).ask(ep,indices,prompt,ep.root/'audit',f'pickup_identity_retry_{attempt}',extra_cameras=wrist_cameras)
    w,h = ep.image(0).size
    annotation = {'phase':'pickup','target':target, 'object_name':category,
                  'bbox_xyxy':box, 'bbox_normalized':[v/s for v,s in zip(box,[w,h,w,h])],
                  'center_xy':[(box[0]+box[2])/2,(box[1]+box[3])/2], 'vlm':value,
                  'pickup_identity_verification':identity_check}
    refresh_target(ep,annotation,args)


def clean_mask(mask, box):
    if mask is None:
        raise ValueError('SAM returned no mask')
    mask = np.asarray(mask, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        raise ValueError('SAM returned an empty mask')
    x1,y1,x2,y2 = box
    # Match component to the detected instance; discard disconnected segmentation noise.
    scores = [int(np.sum(labels[y1:y2+1,x1:x2+1] == i)) for i in range(1,count)]
    idx = 1+int(np.argmax(scores))
    result = labels == idx
    if scores[idx-1] < 20 or scores[idx-1]/int(result.sum()) < 0.7:
        raise ValueError('SAM mask does not sufficiently overlap the target box')
    return result


def contact_point(mask, mode):
    y,x = np.nonzero(mask)
    if not len(x):
        raise ValueError('Empty mask')
    if mode == 'centroid':
        return np.array([x.mean(),y.mean()],dtype=float)
    if mode == 'bottom':
        # Bottom silhouette band estimates the base contact, not the bottle body center.
        threshold = y.max()-max(2, (y.max()-y.min())*.08)
        band = x[y >= threshold]
        cx = float(np.median(band))
        columns = np.unique(x[np.abs(x-cx) <= max(2,(x.max()-x.min())*.12)])
        lower_edge = [y[x == col].max() for col in columns]
        return np.array([cx,float(np.median(lower_edge))])
    raise ValueError(f'Unknown contact mode {mode}')


def polygon_mask(size, polygon):
    w,h = size
    p = np.asarray(polygon, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError('Invalid table polygon')
    if (p < 0).any() or (p[:,0] > w).any() or (p[:,1] > h).any():
        raise ValueError('Table polygon outside original image coordinates')
    out = np.zeros((h,w),dtype=np.uint8)
    p = np.clip(p,[0,0],[w-1,h-1])
    cv2.fillPoly(out,[np.round(p).astype(np.int32)],255)
    if (out>0).mean() < .05:
        raise ValueError('Table polygon too small')
    return out


def map_table_point(first, settled, point, mask, value):
    """Estimate settled -> first tabletop homography; reject unsupported extrapolation."""
    a = cv2.cvtColor(np.array(settled.convert('RGB')),cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(np.array(first.convert('RGB')),cv2.COLOR_RGB2GRAY)
    ma = polygon_mask(settled.size,value['table_polygon_settled'])
    mb = polygon_mask(first.size,value['table_polygon_first'])
    px,py = map(float,point)
    if not (0<=px<settled.width and 0<=py<settled.height) or ma[min(settled.height-1,round(py)),min(settled.width-1,round(px))] == 0:
        raise ValueError(f'Settled table polygon excludes known contact point ({px:.1f}, {py:.1f}); correct the actual tabletop boundary')
    exclusion = cv2.dilate(mask.astype(np.uint8),np.ones((31,31),np.uint8))
    ma[exclusion>0] = 0
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=.015)
    ka,da = sift.detectAndCompute(a,ma)
    kb,db = sift.detectAndCompute(b,mb)
    if da is None or db is None:
        raise ValueError('Insufficient table texture for frame registration')
    pairs = cv2.BFMatcher().knnMatch(da,db,k=2)
    good = [pair[0] for pair in pairs if len(pair)==2 and pair[0].distance < .7*pair[1].distance]
    # Enforce distinct reference features to avoid repeated texture dominating RANSAC.
    unique = {}
    for m in sorted(good,key=lambda m:m.distance):
        unique.setdefault(m.trainIdx,m)
    good = list(unique.values())
    if len(good)<12:
        raise ValueError(f'Only {len(good)} table feature matches')
    src = np.float32([ka[m.queryIdx].pt for m in good])
    dst = np.float32([kb[m.trainIdx].pt for m in good])
    H,inliers = cv2.findHomography(src,dst,cv2.RANSAC,2.0)
    if H is None or not np.isfinite(H).all():
        raise ValueError('Table homography estimation failed')
    ok = inliers.ravel().astype(bool)
    projected = cv2.perspectiveTransform(src[None],H)[0]
    error = float(np.median(np.linalg.norm(projected[ok]-dst[ok],axis=1)))
    if ok.sum()<12 or ok.mean()<.45 or error>1.5:
        raise ValueError(f'Unreliable registration: {ok.sum()} inliers, error={error}')
    hull = cv2.convexHull(src[ok])
    support_distance = cv2.pointPolygonTest(hull,tuple(map(float,point)),True)
    if support_distance < -40:
        raise ValueError('Placement lies too far outside matched table features')
    mapped = cv2.perspectiveTransform(np.float32(point).reshape(1,1,2),H)[0,0]
    w,h = first.size
    if not (0<=mapped[0]<w and 0<=mapped[1]<h) or mb[min(h-1,round(float(mapped[1]))),min(w-1,round(float(mapped[0])))] == 0:
        raise ValueError('Mapped release point is outside the first-frame table')
    # Reject highly distorted or folded solutions even if a small cluster fits.
    corners = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    warped = cv2.perspectiveTransform(corners[None],H)[0]
    ratio = cv2.contourArea(warped)/(w*h)
    if not cv2.isContourConvex(warped) or not .5<ratio<2:
        raise ValueError('Implausible table transformation')
    return mapped.tolist(), {'method':'SIFT + RANSAC tabletop homography', 'settled_to_first_homography':H.tolist(),
                            'matches':len(good), 'inliers':int(ok.sum()), 'inlier_ratio':float(ok.mean()),
                            'median_reprojection_error_px':error, 'support_distance_px':support_distance,
                            'inlier_coverage':float(cv2.contourArea(hull)/(w*h)),
                            'limitation':'Table-plane approximation. Mask centroid for lying objects is not a calibrated 3D contact point; raised surfaces may have parallax.'}


def verified_static_camera(first, settled, point, mask):
    """Use identity only when widely distributed visual correspondences verify a fixed view.

    With a static camera no table homography or depth correction is needed to transfer an
    image location between times. This is an observed condition, never an unchecked fallback.
    """
    w,h = first.size
    polygon = [[0,0],[w,0],[w,h],[0,h]]
    try:
        _, measured = map_table_point(first,settled,point,mask,
                     {'table_polygon_first':polygon,'table_polygon_settled':polygon})
    except ValueError:
        return None
    H = np.array(measured['settled_to_first_homography'])
    grid = np.float32([[x,y] for x in np.linspace(0,w-1,5) for y in np.linspace(0,h-1,5)])
    transformed = cv2.perspectiveTransform(grid[None],H)[0]
    displacement = float(np.linalg.norm(transformed-grid,axis=1).max())
    if (measured['inliers'] < 40 or measured['inlier_ratio'] < .65
            or measured['inlier_coverage'] < .25
            or measured['median_reprojection_error_px'] > .75 or displacement > 2.):
        return None
    measured.update(method='identity after visually verified static camera',
                    measured_background_homography=H.tolist(),
                    settled_to_first_homography=np.eye(3).tolist(),
                    max_estimated_view_displacement_px=displacement,
                    accepted_static_tolerance_px=2.)
    return measured


def process_release(ep,args):
    indices = sample_indices(0,ep.n,args.samples)
    wrist_cameras=[name for name in ep.table.column_names if name.startswith('observation.images.') and 'wrist' in name and name != ep.camera]
    sibling = ep.root.parent.parent.parent/'pickup'/ep.root.parent.name/ep.root.name/'annotation.json'
    known = None
    pickup_evidence = ''
    if sibling.exists():
        candidate=read_json(sibling)
        if candidate.get('source',{}).get('source_episode') == read_json(ep.root/'provenance.json')['source_episode']:
            known=candidate
            pickup_evidence=('\nThe independently verified pickup identity is '
                             +json.dumps({'object_name':known['object_name'],'initial_target':known['target']})
                             +'. Track this SAME physical object. Infer its NEW location from this release sequence; '
                             'do not reuse its old location and do not select a similar object that stayed on the table. '
                             'Preserve shape-based category uncertainty: a banana-shaped object is not necessarily a banana.')
    feedback = getattr(args, 'review_feedback', '')
    value = VLM(args).ask(ep,indices,RELEASE_PROMPT+pickup_evidence+feedback,ep.root/'audit','release_identity',
                          extra_cameras=wrist_cameras if feedback else None)
    confident(value,args.min_confidence)
    if value.get('first_frame_before_placement') is not True or value.get('object_released_and_settled') is not True:
        raise ValueError('Release episode lacks a confirmed pre-placement or settled reference')
    for attempt in range(3):
        target,category = english(value,'target'),english(value,'object_name')
        if known is not None:
            category=known['object_name']
        idx = frame_number(value,'settled_frame',ep.n)
        if idx not in indices or idx == 0:
            raise ValueError('Settled frame must be an observed frame after release begins')
        final = ep.image(idx).convert('RGB')
        path = ep.root/'settled_frame.png'
        final.save(path)
        try:
            box = detect_one(path,target,args)
            verification_prompt=(
                f'Check object identity across time. At FRAME {idx}, the selected detection is bbox {box} '
                f'in original main-camera pixels, described as {target!r}. '
                f'The expected held object identity is {category!r}. '
                'Compare FRAME 0 (object HELD) with the selected final detection. '
                'Use wrist views to identify the object actually between the jaws; the other arm may be empty. '
                'Is the selected final bbox the SAME physical object that was held, now released on the table? '
                'An object that remained on the table while another was being carried is a WRONG match. '
                'Return {"same_held_object":true/false,"released_on_table":true/false, '
                '"confidence":0..1,"reason":"visual identity evidence"}.')
            identity_check=VLM(args).ask(ep,[0,idx],verification_prompt,ep.root/'audit',
                                        f'release_instance_check_{attempt}',extra_cameras=wrist_cameras)
            confident(identity_check,args.min_confidence)
            if identity_check.get('same_held_object') is not True or identity_check.get('released_on_table') is not True:
                raise ValueError('Selected detection is not the confirmed released object: '+str(identity_check))
            break
        except ValueError as exc:
            if attempt == 2:
                raise
            # Ground the description again in a small set of clear reference images.
            # A detector mismatch is evidence against the wording, not permission to pick any box.
            indices = sorted(set([0,ep.n//2,idx,ep.n-1]))
            retry_prompt = RELEASE_PROMPT + pickup_evidence + feedback + (
                f'\nVerification feedback: detection of {target!r} failed: {exc}. '
                'Re-examine the held object in FRAME 0 and the actual final image. '
                'Compare objects that changed position with objects that stayed still. '
                'Describe shape, color and location precisely. Do not assume the object category '
                'from the previous answer; use an accurate visual description if the category is '
                'uncertain. Avoid unsupported relationships. This is a corrective visual review.'
            )
            value = VLM(args).ask(ep,indices,retry_prompt,ep.root/'audit',f'release_identity_retry_{attempt}',extra_cameras=wrist_cameras)
            confident(value,args.min_confidence)
            if value.get('first_frame_before_placement') is not True or value.get('object_released_and_settled') is not True:
                raise ValueError('Corrective review could not confirm a successful release')
    masks = detection_tools().segment(path,[box],target,final.size,base_url=args.segment_url,
                                      config={'timeout':args.timeout,'mask_format':'png_base64'})
    mask = clean_mask(masks[0],box)
    Image.fromarray(mask.astype(np.uint8)*255).save(ep.root/'target_mask.png')
    point = contact_point(mask,value['contact_mode'])
    w,h = final.size
    geometry_prompt = (
        f'Locate ONLY the physical TABLETOP supporting {target!r} in these two images. '
        f'Original dimensions {w}x{h}; origin top-left, x right, y down. '
        f'The object contact point in frame {idx} is {point.tolist()}. '
        'Trace the actual visible TOP surface boundary of that supporting table, excluding '
        'floor, table legs and other table planes. The settled polygon must contain the contact '
        'point. Do not return a generic half-image rectangle. Estimate the same table plane in '
        'frame 0 even if the gripper partly occludes it. Return original pixel coordinates, '
        'not normalized coordinates. Return {"table_polygon_first":[[x,y],...], '
        '"table_polygon_settled":[[x,y],...], "confidence":0..1, "reason":"boundary evidence"}.'
    )
    registration = verified_static_camera(ep.image(0),final,point,mask)
    if registration is not None:
        mapped = point.tolist()
    else:
        for attempt in range(3):
            name = 'table_geometry' if attempt == 0 else f'table_geometry_retry_{attempt}'
            geometry = VLM(args).ask(ep,[0,idx],geometry_prompt,ep.root/'audit',name)
            confident(geometry,args.min_confidence)
            try:
                mapped,registration = map_table_point(ep.image(0),final,point,mask,geometry)
                break
            except ValueError as exc:
                if attempt == 2:
                    raise
                geometry_prompt += ('\nYour previous geometry was rejected: '+str(exc)
                                    +'. Previous result: '+json.dumps(geometry)
                                    +'. Reinspect BOTH images and correct the boundary. '
                                    'The contact point must be geometrically INSIDE the settled polygon. '
                                    'Use the visible table edges; exclude floor and legs. Do not repeat a rejected polygon.')
        registration['table_geometry'] = geometry
    canvas = np.array(final)
    canvas[mask] = (canvas[mask]*.55+np.array([0,180,255])*.45).astype(np.uint8)
    overlay_point(point,target)(Image.fromarray(canvas)).save(ep.root/'settled_mask_contact.png')
    w,h = final.size
    annotation = {'phase':'release', 'target':target,'object_name':category,'point_xy':mapped,
                  'point_normalized':[mapped[0]/w,mapped[1]/h], 'settled_frame':idx,
                  'settled_bbox_xyxy':box, 'settled_contact_xy':point.tolist(),
                  'contact_mode':value['contact_mode'], 'mapping':registration, 'vlm':value,
                  'release_identity_verification':identity_check}
    refresh_target(ep,annotation,args)


def parser(phase):
    p = argparse.ArgumentParser(description={'split':'VLM拆分完整ALOHA episode，重建两个独立数据集',
                     'pickup':'从抓取结果回溯首帧英文目标及检测框', 'release':'从释放结果回溯首帧桌面放置点'}[phase])
    p.add_argument('--input',type=Path,default=Path('collection_data' if phase=='split' else f'processed_data/{phase}'))
    if phase=='split':
        p.add_argument('--output',type=Path,default=Path('processed_data'))
        p.add_argument('--transition-ratio',type=float,default=.5,help='持物过渡段分给 pickup 的比例，默认一半')
    p.add_argument('--episode',help='只处理路径中包含此字符串的episode')
    p.add_argument('--limit',type=int)
    p.add_argument('--overwrite',action='store_true',help='重建已完成的输出；VLM仍复用相同请求的缓存')
    if phase != 'split':
        p.add_argument('--refresh-targets',action='store_true',help='仅重新精简已有 target 并更新展示；不改变坐标和分段')
    p.add_argument('--vlm-url',default='http://192.168.10.20:8001/v1')
    p.add_argument('--model',default='DeepSeek-V4.1-Flash-1017')
    p.add_argument('--api-key',default=os.getenv('VLM_API_KEY','EMPTY'))
    p.add_argument('--camera',default=CAMERA)
    p.add_argument('--samples',type=int,default=20)
    p.add_argument('--max-image-dim',type=int,default=960)
    p.add_argument('--min-confidence',type=float,default=.75)
    p.add_argument('--timeout',type=float,default=300)
    p.add_argument('--detect-url',default='http://192.168.10.42:8008/v1')
    p.add_argument('--detect-model',default='lora-detect')
    p.add_argument('--segment-url',default='http://192.168.10.42:8100')
    p.add_argument('--preview-seconds',type=float,default=1.5)
    p.add_argument('--release-point-mode',choices=['first_frame','persistent'],default='persistent',
                   help='释放点显示：first_frame 仅首帧；persistent 整段保留；均保留首帧预览')
    return p


def episode_source_signature(root):
    """Cheap, stable fingerprint for resuming an unchanged recording.

    Include the LeRobot schema, source parquet file stats, and RealSense capture
    metadata. We intentionally avoid hashing multi-GB parquet files on every
    resume; size + nanosecond mtime changes invalidate the cached split.
    """
    root = Path(root)
    paths = [root/'raw/meta/info.json']
    paths.extend(sorted((root/'raw/data').rglob('*.parquet')))
    realsense = root/'raw/meta/realsense.json'
    if realsense.exists():
        paths.append(realsense)
    payload = [{'root':str(root.resolve())}]
    for path in paths:
        stat = path.stat()
        payload.append({'path':str(path.relative_to(root)), 'size':stat.st_size,
                        'mtime_ns':stat.st_mtime_ns, 'ctime_ns':stat.st_ctime_ns,
                        'inode':stat.st_ino})
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def split_request_signature(source_signature, args):
    settings = {
        'source_signature':source_signature,
        'split_policy_version':SPLIT_POLICY_VERSION,
        'transition_ratio':args.transition_ratio,
        'camera':args.camera,
        'model':args.model,
        'vlm_url':args.vlm_url,
        'samples':args.samples,
        'max_image_dim':args.max_image_dim,
        'min_confidence':args.min_confidence,
    }
    return hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()


def split_is_current(root, phase, start, end, split_frame, source_signature, split_signature):
    root = Path(root)
    marker = root/'split_complete.json'
    if not marker.exists():
        return False
    try:
        record = read_json(marker)
        info = read_json(root/'raw/meta/info.json')
        provenance = read_json(root/'provenance.json')
        data_files = sorted((root/'raw/data').rglob('*.parquet'))
        if len(data_files) != 1:
            return False
        rows = pq.ParquetFile(data_files[0]).metadata.num_rows
        return (
            record.get('split_policy_version') == SPLIT_POLICY_VERSION
            and record.get('phase') == phase
            and record.get('source_signature') == source_signature
            and record.get('split_signature') == split_signature
            and record.get('source_frame_range') == [start,end]
            and record.get('split_frame') == split_frame
            and record.get('source_frames') == provenance.get('split',{}).get('source_frames')
            and record.get('frames') == end-start == info.get('total_frames') == rows
            and provenance.get('phase') == phase
            and provenance.get('source_frame_range') == [start,end]
            and provenance.get('split',{}).get('source_signature') == source_signature
            and provenance.get('split',{}).get('split_signature') == split_signature
        )
    except (OSError,ValueError,KeyError,TypeError):
        return False


def legacy_phase_is_valid(root, phase, start, end, split_frame, source_frames,
                          source_root, source_ep, source_signature, split_signature,
                          transition_ratio):
    """Validate old split artifacts before adding resume signatures to them."""
    root = Path(root)
    try:
        marker = read_json(root/'split_complete.json')
        provenance = read_json(root/'provenance.json')
        info = read_json(root/'raw/meta/info.json')
        source_path = Path(provenance['source_episode']).resolve()
        expected_source = Path(source_root).resolve()
        expected_range = [start,end]
        expected_frames = end-start
        split_record = provenance['split']

        if source_path != expected_source:
            return False
        if marker.get('phase') != phase or provenance.get('phase') != phase:
            return False
        if marker.get('split_policy_version') != SPLIT_POLICY_VERSION:
            return False
        if split_record.get('split_policy_version') != SPLIT_POLICY_VERSION:
            return False
        if marker.get('transition_ratio') != transition_ratio:
            return False
        if split_record.get('transition_ratio') != transition_ratio:
            return False
        if marker.get('frames') != expected_frames or info.get('total_frames') != expected_frames:
            return False
        if provenance.get('source_frame_range') != expected_range:
            return False
        if split_record.get('split_frame') != split_frame or split_record.get('source_frames') != source_frames:
            return False
        if marker.get('split_frame',split_frame) != split_frame:
            return False
        if marker.get('source_frames',source_frames) != source_frames:
            return False
        if marker.get('source_frame_range',expected_range) != expected_range:
            return False
        if marker.get('source_signature') not in (None,source_signature):
            return False
        if marker.get('split_signature') not in (None,split_signature):
            return False
        if split_record.get('source_signature') not in (None,source_signature):
            return False
        if split_record.get('split_signature') not in (None,split_signature):
            return False
        if info.get('total_episodes') != 1 or not math.isclose(float(info['fps']),source_ep.fps):
            return False
        if int(provenance.get('source_episode_index')) != int(source_ep.table['episode_index'][0].as_py()):
            return False
        expected_timestamp = float(source_ep.table['timestamp'][start].as_py())
        if not math.isclose(float(provenance['source_timestamp_start']),expected_timestamp,
                            rel_tol=0,abs_tol=1e-6):
            return False

        data_files = sorted((root/'raw/data').rglob('*.parquet'))
        if len(data_files) != 1:
            return False
        table = pq.read_table(data_files[0])
        if len(table) != expected_frames:
            return False
        if any(name not in table.column_names for name in ('frame_index','index','episode_index','timestamp')):
            return False
        if table['frame_index'].to_pylist() != list(range(expected_frames)):
            return False
        if table['index'].to_pylist() != list(range(expected_frames)):
            return False
        if set(table['episode_index'].to_pylist()) != {0}:
            return False
        expected_timestamps = np.arange(expected_frames,dtype=float)/source_ep.fps
        if not np.allclose(np.asarray(table['timestamp'].to_numpy(),dtype=float),
                           expected_timestamps,rtol=0,atol=1e-5):
            return False

        # Check unchanged robot observations/actions against the exact source range.
        source_slice = source_ep.table.slice(start,expected_frames)
        for name in ('action','observation.state','observation.velocity','observation.effort','base_action'):
            if name in source_slice.column_names:
                if name not in table.column_names:
                    return False
                left = np.asarray(source_slice[name].to_pylist(),dtype=float)
                right = np.asarray(table[name].to_pylist(),dtype=float)
                if left.shape != right.shape or not np.array_equal(left,right,equal_nan=True):
                    return False

        episodes_path = root/'raw/meta/episodes.jsonl'
        episodes = [json.loads(line) for line in episodes_path.read_text(encoding='utf-8').splitlines()
                    if line.strip()]
        if len(episodes) != 1 or episodes[0].get('length') != expected_frames:
            return False
        if episodes[0].get('phase',phase) != phase:
            return False
        return True
    except Exception:
        return False


def adopt_legacy_split(root, destinations, split_cache, args, source_signature,
                       split_signature, source_ep):
    """Upgrade compatible v2 split markers without touching split data or annotations."""
    if not split_cache.exists():
        return None
    try:
        cached = read_json(split_cache)
        # A retry may encounter a partially adopted split. Continue only if any
        # signatures already written match the current source and request.
        if (cached.get('source_signature') not in (None,source_signature)
                or cached.get('split_signature') not in (None,split_signature)):
            return None
        split = cached.get('split_frame')
        source_frames = cached.get('source_frames')
        if (cached.get('split_policy_version') != SPLIT_POLICY_VERSION
                or cached.get('transition_ratio') != args.transition_ratio
                or not isinstance(split,int) or not isinstance(source_frames,int)
                or source_frames != source_ep.n or not 1 <= split < source_frames-1):
            return None

        record = dict(cached)
        record.update(source_signature=source_signature,split_signature=split_signature)
        ranges = {'pickup':(0,split),'release':(split,source_frames)}
        valid = {}
        for phase,(start,end) in ranges.items():
            valid[phase] = legacy_phase_is_valid(
                destinations[phase],phase,start,end,split,source_frames,root,source_ep,
                source_signature,split_signature,args.transition_ratio)

        # The audited cut remains usable if one phase was interrupted or corrupted;
        # only individually verified phases get their old markers upgraded.
        for phase,is_valid in valid.items():
            if not is_valid:
                continue
            destination = destinations[phase]
            marker_path = destination/'split_complete.json'
            marker = read_json(marker_path)
            marker.update({
                'source_frame_range':list(ranges[phase]),
                'split_frame':split,
                'source_frames':source_frames,
                'source_signature':source_signature,
                'split_signature':split_signature,
                'split_policy_version':SPLIT_POLICY_VERSION,
                'transition_ratio':args.transition_ratio,
            })
            provenance_path = destination/'provenance.json'
            provenance = read_json(provenance_path)
            provenance['split'] = record
            write_json(provenance_path,provenance)
            write_json(marker_path,marker)
            LOG.info('Adopted legacy %s split without rebuilding %s',phase,destination)
        write_json(split_cache,record)
        return record
    except Exception:
        LOG.warning('Legacy split cache did not pass validation: %s',split_cache,exc_info=True)
        return None


def main(phase, argv=None):
    args = parser(phase).parse_args(argv)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if phase == 'split' and not 0 <= args.transition_ratio <= 1:
        raise SystemExit('transition-ratio must be between 0 and 1')
    if args.samples<4 or args.max_image_dim<64 or not 0<args.min_confidence<=1 or args.preview_seconds<0 or (args.limit is not None and args.limit<1):
        raise SystemExit('Invalid sampling/confidence/preview/limit arguments')
    roots = sorted(p.parent.parent.parent for p in args.input.rglob('raw/meta/info.json'))
    if phase != 'split':
        roots = [p for p in roots if (p/'split_complete.json').exists()]
    if args.episode:
        roots = [p for p in roots if args.episode in str(p)]
    if args.limit:
        roots = roots[:args.limit]
    if not roots:
        raise SystemExit(f'No episodes found in {args.input}')
    if phase != 'split':
        check_annotation_dependencies()
    report = []
    for root in roots:
        LOG.info('%s %s',phase,root)
        try:
            if phase=='split':
                relative = root.relative_to(args.input)
                if not relative.parts:
                    relative = Path(root.parent.name)/root.name
                destinations = {kind:args.output/kind/relative for kind in ('pickup','release')}
                if any(d.resolve() == root.resolve() or root.resolve() in d.resolve().parents for d in destinations.values()):
                    raise ValueError('Output must be outside source episode')
                audit_dir = args.output/'audit'/relative
                split_cache = audit_dir/'split.json'
                source_signature = episode_source_signature(root)
                request_signature = split_request_signature(source_signature,args)
                record = None
                if not args.overwrite and split_cache.exists():
                    cached = read_json(split_cache)
                    if (cached.get('source_signature') == source_signature
                            and cached.get('split_signature') == request_signature
                            and cached.get('split_policy_version') == SPLIT_POLICY_VERSION
                            and cached.get('transition_ratio') == args.transition_ratio):
                        record = cached
                if record is None and not args.overwrite and split_cache.exists():
                    ep = Episode(root,args.camera)
                    record = adopt_legacy_split(root,destinations,split_cache,args,source_signature,
                                                request_signature,ep)
                if record is None and not args.overwrite:
                    # Recover the cut point from a completed phase marker if the
                    # audit split JSON was removed after a previous interruption.
                    for destination in destinations.values():
                        marker = destination/'split_complete.json'
                        if marker.exists():
                            cached = read_json(marker)
                            if (cached.get('source_signature') == source_signature
                                    and cached.get('split_signature') == request_signature
                                    and cached.get('split_policy_version') == SPLIT_POLICY_VERSION):
                                split = cached.get('split_frame')
                                source_frames = cached.get('source_frames')
                                if isinstance(split,int) and isinstance(source_frames,int):
                                    record = {'split_frame':split,'source_frames':source_frames,'history':[],
                                              'split_policy_version':SPLIT_POLICY_VERSION,
                                              'transition_ratio':args.transition_ratio,
                                              'source_signature':source_signature,
                                              'split_signature':request_signature}
                                    break
                if record is None:
                    ep = Episode(root,args.camera)
                    split,history = find_split(ep,args,audit_dir)
                    record = {'split_frame':split,'source_frames':ep.n,'history':history,
                              'split_policy_version':SPLIT_POLICY_VERSION,
                              'transition_ratio':args.transition_ratio,
                              'source_signature':source_signature,
                              'split_signature':request_signature}
                    write_json(split_cache,record)
                split = record['split_frame']
                source_frames = record['source_frames']
                phase_ranges = {'pickup':(0,split),'release':(split,source_frames)}
                current = {kind:split_is_current(destinations[kind],kind,*phase_ranges[kind],
                                                  split,source_signature,request_signature)
                           for kind in destinations}
                if all(current.values()):
                    report.append({'episode':str(root),'status':'skipped'})
                    continue
                ep = Episode(root,args.camera)
                for kind in ('pickup','release'):
                    if current[kind]:
                        LOG.info('Resume: keep completed %s output for %s',kind,root)
                        continue
                    start,end = phase_ranges[kind]
                    save_phase(ep,destinations[kind],kind,start,end,record,args)
            else:
                provenance = read_json(root/'provenance.json')
                if provenance['phase'] != phase:
                    raise ValueError(f'Expected {phase} dataset')
                if read_json(root/'split_complete.json').get('split_policy_version') != SPLIT_POLICY_VERSION:
                    raise ValueError('Split policy is outdated; run script 1 or run_pipeline.py first')
                if not args.overwrite and (root/'annotation.json').exists() and (root/'visualization.mp4').exists():
                    annotation = read_json(root/'annotation.json')
                    if not annotation.get(f'{phase}_identity_verification'):
                        (process_pickup if phase == 'pickup' else process_release)(Episode(root,args.camera),args)
                        report.append({'episode':str(root),'status':'identity_updated'})
                    elif args.refresh_targets or annotation.get('target_style_version') != TARGET_STYLE_VERSION:
                        refresh_target(Episode(root,args.camera),annotation,args)
                        report.append({'episode':str(root),'status':'target_updated'})
                    elif visualization_needs_refresh(annotation,args):
                        refresh_visualization(Episode(root,args.camera),annotation,args)
                        report.append({'episode':str(root),'status':'visualization_updated'})
                    else:
                        report.append({'episode':str(root),'status':'skipped'})
                    continue
                ep = Episode(root,args.camera)
                # Invalidate completion marker before rebuilding derived files.
                (root/'annotation.json').unlink(missing_ok=True)
                (process_pickup if phase=='pickup' else process_release)(ep,args)
            report.append({'episode':str(root),'status':'success'})
        except KeyboardInterrupt:
            report.append({'episode':str(root),'status':'interrupted',
                           'message':'Rerun run_pipeline.py to resume from completed episode markers.'})
            report_path = (args.output if phase=='split' else args.input)/f'{phase}_report.json'
            write_json(report_path,report)
            raise
        except Exception as exc:
            LOG.exception('Failed: %s',root)
            report.append({'episode':str(root),'status':'failed','error':str(exc)})
        report_path = (args.output if phase=='split' else args.input)/f'{phase}_report.json'
        write_json(report_path,report)
    report_path = (args.output if phase=='split' else args.input)/f'{phase}_report.json'
    write_json(report_path,report)
    LOG.info('Report: %s; %s',report_path, {s:sum(r['status']==s for r in report) for s in ['success','identity_updated','target_updated','visualization_updated','skipped','failed']})
    return int(any(r['status']=='failed' for r in report))
