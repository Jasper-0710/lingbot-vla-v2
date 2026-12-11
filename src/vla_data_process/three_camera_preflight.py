"""Read-only input selection for the single-phase, three-RGB-camera exporter."""
from collections import Counter
from importlib import import_module
import hashlib
import io
import logging
import math
import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

exporter = import_module('4_export_lingbot_dataset')
LOG = logging.getLogger('training_export')


def _candidates(source, phase):
    # A half-written take can lack split_complete.json, or even raw/meta/info.json.
    if any((source / p).is_dir() for p in ('pickup', 'release')):
        source = source / phase
    if not source.is_dir() or (source.name in ('pickup', 'release') and source.name != phase):
        raise ValueError(f'No {phase} phase directory: {source}')

    def onerror(error):
        raise error

    roots = []
    for path, dirs, files in os.walk(source, onerror=onerror):
        root = Path(path)
        if (root.name.startswith('take-') or 'raw' in dirs or
                {'split_complete.json', 'annotation.json', 'provenance.json', 'episode.json'}.intersection(files)):
            roots.append(root)
            dirs.clear()  # An episode owns its raw data, audit history and previews.
        else:
            dirs[:] = [d for d in dirs if not d.startswith(('.', 'audit'))
                       and d not in ('review_comparisons', 'source_metadata')]
    return source, sorted(roots)


def _check_schema(schema, features, profile):
    for key in profile.columns:
        if schema.get_field_index(key) < 0:
            raise ValueError(f'Missing or duplicate Parquet column: {key}')
        dtype, feature = schema.field(key).type, features[key]
        if key in profile.cameras:
            if (not pa.types.is_struct(dtype) or dtype.get_field_index('bytes') < 0 or
                    dtype.get_field_index('path') < 0):
                raise ValueError(f'{key}: expected an image struct with bytes/path')
            if not all(type(d) is int and d > 0 for d in feature['shape']):
                raise ValueError(f'{key}: invalid RGB dimensions {feature["shape"]}')
            continue
        width = (14 if key in ('action', 'observation.state', 'observation.velocity', 'observation.effort')
                 else 2 if key == 'base_action' else 1)
        if feature['shape'] != [width]:
            raise ValueError(f'{key}: expected shape [{width}], got {feature["shape"]}')
        if width > 1:
            if not (pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype)):
                raise ValueError(f'{key}: expected a vector, got {dtype}')
            dtype = dtype.value_type
        expected_kind = pa.types.is_integer if key.endswith('index') else pa.types.is_floating
        if not expected_kind(dtype) or dtype != pa.from_numpy_dtype(np.dtype(feature['dtype'])):
            raise ValueError(f'{key}: incompatible Parquet type {dtype} / feature dtype {feature["dtype"]}')


def _check_frames(pf, record, profile):
    """Stream just the exported columns; never decode the full recording or RealSense at once."""
    features = record['info']['features']
    offset = 0
    external_hash = None
    for batch in pf.iter_batches(batch_size=32, columns=profile.columns):
        for key in exporter.DATA_COLUMNS:
            values = np.asarray(batch[key].to_pylist())
            width, = features[key]['shape']
            shape = (len(batch), width) if width > 1 else (len(batch),)
            if values.shape != shape or values.dtype.kind not in 'iuf' or not np.isfinite(values).all():
                raise ValueError(f'{key}: invalid numeric values or vector shape near frame {offset}')
        for key in profile.cameras:
            h, w, _ = features[key]['shape']
            for index, cell in enumerate(batch[key].to_pylist(), offset):
                if not isinstance(cell, dict) or (cell.get('bytes') is None and not cell.get('path')):
                    raise ValueError(f'{key} frame {index}: missing image payload')
                data = exporter.cell_bytes(cell, record['root'])
                if cell.get('bytes') is None:
                    # The existing Parquet fingerprint covers the path but not its contents.
                    if external_hash is None:
                        external_hash = hashlib.sha256()
                    external_hash.update(len(data).to_bytes(8, 'big'))
                    external_hash.update(data)
                try:
                    with Image.open(io.BytesIO(data)) as image:
                        if image.size != (w, h):
                            raise ValueError(f'{key} frame {index}: image size {image.size} != {(w, h)}')
                        image.load()  # Also detect truncated streams in the middle of the take.
                except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
                    raise ValueError(f'{key} frame {index}: unreadable image ({exc})') from exc
        offset += len(batch)
    if external_hash is not None:
        record['external_images_sha256'] = external_hash.hexdigest()


def _check_record(record, marker, profile):
    info, ann, phase = record['info'], record['annotation'], record['phase']
    if not isinstance(record['group'], str) or not record['group'].strip():
        raise ValueError('Missing source_episode recording identifier')
    if not isinstance(ann.get('target'), str) or not ann['target'].strip():
        raise ValueError('Missing annotation target')
    verified = ann[f'{phase}_identity_verification']
    result = 'lifted_off_table' if phase == 'pickup' else 'released_on_table'
    if verified.get(result, True) is not True:
        raise ValueError(f'Annotation verification did not confirm {result}')
    fps, n = info['fps'], info['total_frames']
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f'Invalid FPS: {fps}')
    span = record['provenance']['source_frame_range']
    start, end = span
    if (type(n) is not int or n <= 0 or type(start) is not int or type(end) is not int
            or start < 0 or end - start != n or marker['frames'] != n
            or marker.get('phase', phase) != phase or marker.get('source_frame_range', span) != span):
        raise ValueError('Inconsistent split marker, frame count or source_frame_range')
    features = info['features']
    with pq.ParquetFile(record['parquet']) as pf:
        if pf.metadata.num_rows != n:
            raise ValueError(f'Parquet has {pf.metadata.num_rows} rows, metadata says {n}')
        _check_schema(pf.schema_arrow, features, profile)
        h, w, _ = features[profile.cameras[0]]['shape']
        if ann['image_size'] != [w, h]:
            raise ValueError('Annotation image_size does not match the head camera')
        exporter.hint_coordinates(ann, (w, h))
        _check_frames(pf, record, profile)
    return fps, tuple((features[k]['dtype'], tuple(features[k]['shape'])) for k in profile.columns)


def _last_annotation_error(root, phase):
    path = root / f'{phase}_report.json'
    if path.is_file():
        try:
            rows = exporter.read_json(path)
        except (ValueError, FileNotFoundError):
            return None  # Historical report is optional, not a source of labels.
        if isinstance(rows, list):
            for row in reversed(rows):
                if isinstance(row, dict) and row.get('status') == 'failed' and row.get('error'):
                    return str(row['error'])
    return None


def plan_export(args, profile):
    """Return exactly the records/splits to export, plus a serializable rejection report."""
    phase, = profile.phases
    phase_dir, roots = _candidates(args.input.resolve(), phase)
    checked, skipped = [], []

    def reject(episode, reason):
        skipped.append({'episode': episode, 'reason': reason})
        LOG.warning('SKIP %s: %s', episode, reason)

    for i, root in enumerate(roots, 1):
        if i == 1 or i % 25 == 0 or i == len(roots):
            LOG.info('Preflight %d/%d: %s', i, len(roots), root.relative_to(phase_dir))
        episode = str(Path(phase) / root.relative_to(phase_dir))
        try:
            required = ('split_complete.json', 'annotation.json', 'provenance.json', 'raw/meta/info.json')
            missing = [name for name in required if not (root / name).is_file()]
            if missing:
                reason = 'Missing: ' + ', '.join(missing)
                if 'annotation.json' in missing:
                    last_error = _last_annotation_error(root, phase)
                    if last_error:
                        reason += f'; last {phase} error: {last_error}'
                raise ValueError(reason)
            marker = exporter.read_json(root / 'split_complete.json')
            record = exporter.read_episode(root, phase_dir, phase, profile)
            signature = _check_record(record, marker, profile)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError,
                FileNotFoundError, IsADirectoryError, NotADirectoryError) as exc:
            # Only source inspection is inside this boundary, never output writes or validation.
            reject(episode, f'{type(exc).__name__}: {exc}')
        except OSError as exc:
            if exc.errno is not None:  # Real filesystem/permission errors are not bad labels.
                raise
            reject(episode, f'Unreadable input: {exc}')  # e.g. invalid compressed Parquet page
        else:
            checked.append((record, signature))

    groups = Counter(r['group'] for r, _ in checked)
    # Use the largest compatible cohort, not the first take (which may be an outlier).
    formats = Counter(s for r, s in checked if groups[r['group']] == 1)
    common = formats.most_common(1)[0][0] if formats else None
    records = []
    for r, signature in checked:
        if groups[r['group']] > 1:
            reject(r['relative'], f'Duplicate source recording: {r["group"]}')
        elif signature != common:
            reject(r['relative'], 'FPS or feature shape/dtype differs from the largest compatible group')
        else:
            records.append(r)
    records.sort(key=lambda r: r['group'])
    report = {'input': str(phase_dir), 'phase': phase, 'total': len(roots), 'accepted': len(records),
              'skipped_count': len(skipped), 'skipped': sorted(skipped, key=lambda s: s['episode'])}
    print(f'Preflight: {len(roots)} candidates | {len(records)} accepted | {len(skipped)} skipped', flush=True)
    if not records:
        raise ValueError('No valid episodes to export; existing dataset was not replaced')
    ratio = args.val_ratio
    if len(records) == 1 and ratio:
        LOG.warning('Only one valid recording; exporting train only (no validation split)')
        ratio = 0
    splits = exporter.split_groups(records, ratio, args.seed)
    report['splits'] = {k: len(v) for k, v in splits.items()}
    return records, splits, report
