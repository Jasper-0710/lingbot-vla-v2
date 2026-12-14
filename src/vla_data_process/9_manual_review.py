#!/usr/bin/env python3
"""Browser-based manual review of pickup boxes and release points, with resume."""
import argparse
import copy
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import math
from pathlib import Path
import re
import secrets
import shutil
import tempfile
from urllib.parse import parse_qs, urlparse
import uuid

import aloha_pipeline as pipeline
from run_pipeline import build_index

HERE = Path(__file__).resolve().parent
LOG = logging.getLogger('manual_review')
CLAIM_SECONDS = 15 * 60


class ClaimConflict(ValueError):
    """Another reviewer owns this item, or it was already completed."""


def reviewer_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{32}', value):
        raise ValueError('复核会话标识无效，请刷新页面')
    return value


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_coordinates(phase, value, size):
    if not isinstance(value, list) or len(value) != (4 if phase == 'pickup' else 2):
        raise ValueError('坐标数量错误')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
        raise ValueError('坐标必须是有限数字')
    w, h = size
    if phase == 'pickup':
        x1, y1, x2, y2 = value
        if not (0 <= x1 < x2 < w and 0 <= y1 < y2 < h):
            raise ValueError('框必须有面积且位于图像内')
    elif not (0 <= value[0] < w and 0 <= value[1] < h):
        raise ValueError('点必须位于图像内')
    return [round(v, 2) for v in value]


class ReviewStore:
    def __init__(self, output, camera, episode, preview_seconds):
        self.output = output.resolve()
        self.camera = camera
        self.preview_seconds = preview_seconds
        self.progress_path = self.output/'manual_review_progress.json'
        self.items = []
        for phase in ('pickup', 'release'):
            for path in sorted((self.output/phase).rglob('annotation.json')):
                relative = path.parent.relative_to(self.output/phase).as_posix()
                if not episode or episode in relative:
                    self.items.append({'id': f'{phase}/{relative}', 'episode': relative, 'phase': phase})
        if not self.items:
            raise ValueError('没有找到标注数据')
        self.by_id = {item['id']: item for item in self.items}

    def root(self, item_id):
        if item_id not in self.by_id:
            raise ValueError('未知条目')
        item = self.by_id[item_id]
        return self.output/item['phase']/item['episode']

    @contextmanager
    def lock(self, exclusive=False):
        with (self.output/'.pipeline.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            yield

    def progress(self):
        if not self.progress_path.exists():
            return {'version': 2, 'reviewed': {}, 'claims': {}}
        data = pipeline.read_json(self.progress_path)
        if not isinstance(data, dict) or not isinstance(data.get('reviewed'), dict):
            raise ValueError('manual_review_progress.json 格式错误')
        if not isinstance(data.get('claims', {}), dict):
            raise ValueError('manual_review_progress.json 占用记录格式错误')
        data.setdefault('claims', {})
        return data

    def _reviewed(self, progress, item_id):
        checked = progress['reviewed'].get(item_id, {})
        return checked if checked.get('fingerprint') == fingerprint(self.root(item_id)/'annotation.json') else None

    def _active_claim(self, progress, item_id):
        claim = progress['claims'].get(item_id, {})
        return claim if claim.get('expires_at', 0) > datetime.now(timezone.utc).timestamp() else None

    def list(self, reviewer):
        reviewer = reviewer_id(reviewer)
        progress = self.progress()
        rows = []
        for item in self.items:
            item_id = item['id']
            claim = self._active_claim(progress, item_id)
            reviewed = self._reviewed(progress, item_id)
            if ((reviewed and reviewed.get('reviewer') != reviewer)
                    or (claim and claim['reviewer'] != reviewer)):
                continue
            rows.append({**item, 'reviewed': bool(reviewed)})
        own = next((row['id'] for row in rows if
                    (claim := self._active_claim(progress, row['id'])) and claim['reviewer'] == reviewer), None)
        pending = next((row['id'] for row in rows if not row['reviewed']), None)
        return {'items': rows, 'resume_id': own or pending,
                'remaining': sum(not row['reviewed'] for row in rows)}

    def _require_claim(self, progress, item_id, reviewer):
        claim = self._active_claim(progress, item_id)
        if not claim or claim['reviewer'] != reviewer:
            raise ClaimConflict('此条复核占用已失效或已转交，请刷新列表')

    def claim(self, item_id, reviewer):
        reviewer = reviewer_id(reviewer)
        self.root(item_id)
        progress = self.progress()
        reviewed = self._reviewed(progress, item_id)
        if reviewed and reviewed.get('reviewer') != reviewer:
            raise ClaimConflict('此条已由其他人复核完成')
        claim = self._active_claim(progress, item_id)
        if claim and claim['reviewer'] != reviewer:
            raise ClaimConflict('此条正在由其他人复核')
        progress['claims'][item_id] = {'reviewer': reviewer,
                                       'expires_at': datetime.now(timezone.utc).timestamp()+CLAIM_SECONDS}
        pipeline.write_json(self.progress_path, progress)

    def heartbeat(self, item_id, reviewer):
        progress = self.progress()
        self._require_claim(progress, item_id, reviewer_id(reviewer))
        progress['claims'][item_id]['expires_at'] = datetime.now(timezone.utc).timestamp()+CLAIM_SECONDS
        pipeline.write_json(self.progress_path, progress)

    def release(self, item_id, reviewer):
        progress = self.progress()
        claim = progress['claims'].get(item_id)
        if claim and claim.get('reviewer') == reviewer_id(reviewer):
            del progress['claims'][item_id]
            pipeline.write_json(self.progress_path, progress)

    def item(self, item_id, reviewer):
        root = self.root(item_id)
        ann = pipeline.read_json(root/'annotation.json')
        ep = pipeline.Episode(root, ann.get('camera', self.camera))
        result = {'id': item_id, 'annotation': ann, 'frames': ep.n,
                  'fps': ep.fps, 'width': ep.image(0).width, 'height': ep.image(0).height,
                  'revision': fingerprint(root/'annotation.json')}
        self.claim(item_id, reviewer)
        return result

    def frame(self, item_id, which):
        root = self.root(item_id)
        ann = pipeline.read_json(root/'annotation.json')
        ep = pipeline.Episode(root, ann.get('camera', self.camera))
        image = ep.image(0 if which == 'first' else ep.n-1).convert('RGB')
        stream = io.BytesIO()
        image.save(stream, format='JPEG', quality=90)
        return stream.getvalue()

    def proposed(self, item_id, payload):
        root = self.root(item_id)
        ann_path = root/'annotation.json'
        if payload.get('revision') != fingerprint(ann_path):
            raise ValueError('标注已被其他进程修改，请刷新页面')
        ann = pipeline.read_json(ann_path)
        phase = self.by_id[item_id]['phase']
        if ann.get('phase') != phase:
            raise ValueError('标注阶段不匹配')
        size = ann['image_size']
        coordinates = validate_coordinates(phase, payload.get('coordinates'), size)
        updated = copy.deepcopy(ann)
        if phase == 'pickup':
            updated['bbox_xyxy'] = coordinates
            updated['bbox_normalized'] = [v/s for v, s in zip(coordinates, [*size, *size])]
            updated['center_xy'] = [(coordinates[0]+coordinates[2])/2, (coordinates[1]+coordinates[3])/2]
        else:
            updated['point_xy'] = coordinates
            updated['point_normalized'] = [coordinates[0]/size[0], coordinates[1]/size[1]]
        return ann, updated

    def render(self, item_id, ann, path):
        root = self.root(item_id)
        ep = pipeline.Episode(root, ann.get('camera', self.camera))
        phase = self.by_id[item_id]['phase']
        overlay = (pipeline.overlay_box(ann['bbox_xyxy'], ann['target']) if phase == 'pickup'
                   else pipeline.overlay_point(ann['point_xy'], ann['target']))
        viz = ann.get('visualization', {})
        preview_seconds = viz.get('preview_seconds', self.preview_seconds)
        mode = viz.get('overlay_mode', 'first_frame')
        pipeline.render_video(ep, path, overlay=overlay, preview_seconds=preview_seconds,
                              overlay_all_frames=phase == 'release' and mode == 'persistent')
        return overlay(ep.image(0).convert('RGB'))

    def mark_reviewed(self, item_id, reviewer):
        progress = self.progress()
        self._require_claim(progress, item_id, reviewer_id(reviewer))
        progress['reviewed'][item_id] = {'fingerprint': fingerprint(self.root(item_id)/'annotation.json'),
                                         'reviewed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                                         'reviewer': reviewer}
        progress['claims'].pop(item_id, None)
        pipeline.write_json(self.progress_path, progress)

    def save(self, item_id, payload):
        root = self.root(item_id)
        phase = self.by_id[item_id]['phase']
        with self.lock(exclusive=True):
            reviewer = reviewer_id(payload.get('reviewer'))
            self._require_claim(self.progress(), item_id, reviewer)
            before, after = self.proposed(item_id, payload)
            old = before['bbox_xyxy'] if phase == 'pickup' else before['point_xy']
            new = after['bbox_xyxy'] if phase == 'pickup' else after['point_xy']
            if old == new:
                self.mark_reviewed(item_id, reviewer)
                return {'changed': False, 'revision': fingerprint(root/'annotation.json')}
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'_'+uuid.uuid4().hex[:8]
            history_dir = self.output/'manual_review_history'/self.by_id[item_id]['episode']/phase/stamp
            with tempfile.TemporaryDirectory(prefix='manual-review-', dir=self.output) as temp:
                staging = Path(temp)
                frame = self.render(item_id, after, staging/'visualization.mp4')
                frame.save(staging/'first_frame_annotated.png')
                history_dir.mkdir(parents=True)
                pipeline.write_json(history_dir/'before_annotation.json', before)
                before_video = root/'visualization.mp4'
                if before_video.exists():
                    shutil.copy2(before_video, history_dir/'before.mp4')
                after.setdefault('manual_review_history', []).append({
                    'at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                    'before': old, 'after': new, 'reviewer': reviewer,
                    'comparison': str(history_dir.relative_to(self.output))})
                pipeline.write_json(staging/'annotation.json', after)
                backups = {}
                for name in ('annotation.json', 'first_frame_annotated.png', 'visualization.mp4'):
                    path = root/name
                    if path.exists():
                        backup = staging/(name+'.backup')
                        shutil.copy2(path, backup)
                        backups[name] = backup
                index_backups = {}
                for name in ('index.json', 'overview.jpg'):
                    path = self.output/name
                    if path.exists():
                        backup = staging/(name+'.backup')
                        shutil.copy2(path, backup)
                        index_backups[name] = backup
                try:
                    for name in ('first_frame_annotated.png', 'visualization.mp4', 'annotation.json'):
                        (staging/name).replace(root/name)
                    build_index(self.output)
                    shutil.copy2(root/'visualization.mp4', history_dir/'after.mp4')
                    pipeline.write_json(history_dir/'after_annotation.json', after)
                    self.mark_reviewed(item_id, reviewer)
                except BaseException:
                    for name, backup in backups.items():
                        shutil.copy2(backup, root/name)
                    for name in ('index.json', 'overview.jpg'):
                        if name in index_backups:
                            shutil.copy2(index_backups[name], self.output/name)
                        else:
                            (self.output/name).unlink(missing_ok=True)
                    shutil.rmtree(history_dir)
                    raise
            return {'changed': True, 'revision': fingerprint(root/'annotation.json')}


class Handler(BaseHTTPRequestHandler):
    store = None
    token = None
    previews = None

    def authorized(self):
        return secrets.compare_digest(parse_qs(urlparse(self.path).query).get('token', [''])[0], self.token)

    def respond(self, status, data, kind='application/json'):
        if kind == 'application/json':
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def video(self, path):
        if not path.is_file():
            raise ValueError('视频不存在')
        size = path.stat().st_size
        range_header = self.headers.get('Range', '')
        start, end = 0, size-1
        if range_header.startswith('bytes='):
            values = range_header[6:].split('-', 1)
            start = int(values[0] or 0)
            end = min(int(values[1]), size-1) if values[1] else size-1
            if start > end or start >= size:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
        self.send_response(HTTPStatus.PARTIAL_CONTENT if range_header else HTTPStatus.OK)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end-start+1))
        self.send_header('Cache-Control', 'no-store')
        if range_header:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        with path.open('rb') as stream:
            stream.seek(start)
            remaining = end-start+1
            while remaining:
                chunk = stream.read(min(1024*1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def route(self):
        if not self.authorized():
            self.respond(HTTPStatus.FORBIDDEN, {'error': '无效访问令牌'})
            return
        url = urlparse(self.path)
        query = parse_qs(url.query)
        item_id = query.get('id', [''])[0]
        reviewer = query.get('reviewer', [''])[0]
        if self.command == 'GET' and url.path == '/':
            self.respond(200, (HERE/'manual_review.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.command == 'GET' and url.path == '/api/list':
            with self.store.lock():
                self.respond(200, self.store.list(reviewer))
        elif self.command == 'GET' and url.path == '/api/item':
            with self.store.lock(exclusive=True):
                self.respond(200, self.store.item(item_id, reviewer))
        elif self.command == 'GET' and url.path in ('/api/first', '/api/last'):
            with self.store.lock():
                self.respond(200, self.store.frame(item_id, url.path.rsplit('/', 1)[1]), 'image/jpeg')
        elif self.command == 'GET' and url.path == '/api/video':
            self.video(self.store.root(item_id)/'visualization.mp4')
        elif self.command == 'GET' and url.path == '/api/preview':
            name = query.get('name', [''])[0]
            if name not in self.previews:
                raise ValueError('预览已失效，请重新生成')
            self.video(self.previews[name])
        elif self.command == 'POST' and url.path in (
                '/api/preview', '/api/save', '/api/reviewed', '/api/release', '/api/heartbeat'):
            length = int(self.headers.get('Content-Length', '0'))
            if length > 65536:
                raise ValueError('请求过大')
            payload = json.loads(self.rfile.read(length))
            item_id = payload.get('id', '')
            reviewer = reviewer_id(payload.get('reviewer'))
            if url.path == '/api/preview':
                with self.store.lock():
                    self.store._require_claim(self.store.progress(), item_id, reviewer)
                    _, after = self.store.proposed(item_id, payload)
                    name = uuid.uuid4().hex
                    path = Path(self.previews.directory)/f'{name}.mp4'
                    self.store.render(item_id, after, path)
                    self.previews[name] = path
                self.respond(200, {'name': name})
            elif url.path == '/api/save':
                self.respond(200, self.store.save(item_id, payload))
            elif url.path == '/api/reviewed':
                with self.store.lock(exclusive=True):
                    self.store._require_claim(self.store.progress(), item_id, reviewer)
                    before, after = self.store.proposed(item_id, payload)
                    if before != after:
                        raise ValueError('坐标有修改，请点击保存修改')
                    self.store.mark_reviewed(item_id, reviewer)
                self.respond(200, {'reviewed': True})
            elif url.path == '/api/heartbeat':
                with self.store.lock(exclusive=True):
                    self.store.heartbeat(item_id, reviewer)
                self.respond(200, {'active': True})
            else:
                with self.store.lock(exclusive=True):
                    self.store.release(item_id, reviewer)
                self.respond(200, {'released': True})
        else:
            self.respond(404, {'error': '路径不存在'})

    def do_GET(self):
        try:
            self.route()
        except ClaimConflict as exc:
            self.respond(409, {'error': str(exc)})
        except (ValueError, OSError, KeyError, json.JSONDecodeError, BlockingIOError) as exc:
            LOG.warning('%s', exc)
            self.respond(400, {'error': str(exc)})

    do_POST = do_GET


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'configs/pipeline_config.json')
    parser.add_argument('--input', type=Path, help='processed_data 目录')
    parser.add_argument('--episode', help='只显示路径包含此字符串的条目')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--token', help='可指定访问令牌；默认随机生成')
    cli = parser.parse_args(argv)
    config_path = cli.config.expanduser().resolve()
    config = pipeline.read_json(config_path)
    output = (cli.input.expanduser() if cli.input else config_path.parent/config.get('output', '../processed_data')).resolve()
    store = ReviewStore(output, config.get('camera', pipeline.CAMERA), cli.episode,
                        config.get('preview_seconds', 1.5))
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    with tempfile.TemporaryDirectory(prefix='vla-manual-preview-') as preview_dir:
        class Previews(dict):
            directory = preview_dir
        Handler.store = store
        Handler.token = cli.token or secrets.token_urlsafe(24)
        Handler.previews = Previews()
        server = ThreadingHTTPServer((cli.host, cli.port), Handler)
        print(f'打开 http://{cli.host}:{cli.port}/?token={Handler.token}', flush=True)
        print(f'数据目录：{output}；共 {len(store.items)} 条阶段数据', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()


if __name__ == '__main__':
    main()
