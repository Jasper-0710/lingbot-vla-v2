#!/usr/bin/env python3
"""Preview the three RGB columns of one episode exported by script 7, offline."""

import argparse
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile

from PIL import Image
import pyarrow.parquet as pq


CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
FFMPEG = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-n']
ENCODE = ['-an', '-c:v', 'libx264', '-threads', '2', '-preset', 'veryfast', '-crf', '18',
          '-pix_fmt', 'yuv420p', '-movflags', '+faststart']
REPO = Path(__file__).resolve().parents[2]


def write_camera(parquet, row, name, size, fps, out):
    key = f'observation.images.{name}'
    cmd = [*FFMPEG, '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size',
           f'{size[0]}x{size[1]}', '-framerate', str(fps), '-i', 'pipe:0', *ENCODE, str(out)]
    n = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for batch in parquet.iter_batches(columns=['episode_index', 'frame_index', key], batch_size=8):
            for frame in batch.to_pylist():
                if (frame['episode_index'], frame['frame_index']) != (row['episode_index'], n):
                    raise ValueError(f'{name}: unexpected episode or frame index at row {n}')
                with Image.open(io.BytesIO(frame[key]['bytes'])) as image:
                    if image.size != size:
                        raise ValueError(f'{name} frame {n}: {image.size} != {size}')
                    proc.stdin.write(image.convert('RGB').tobytes())
                n += 1
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    if n != row['length'] or n == 0:
        raise ValueError(f"{name}: expected {row['length']} frames, got {n}")


def preview(dataset, split, episode, output):
    root = dataset / split
    info = json.loads((root / 'meta/info.json').read_text())
    manifest = json.loads((root / 'meta/source_manifest.json').read_text())
    row = next((r for r in manifest if r['episode_index'] == episode), None)
    if row is None:
        raise ValueError(f'Episode {episode} not found in {split}; {len(manifest)} episodes available')
    fps = info['fps']
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f'Invalid fps: {fps}')
    if output.is_relative_to(dataset) or output.exists():
        raise ValueError(f'Choose a new preview directory outside the dataset: {output}')
    parquet = pq.ParquetFile(root / row['data_path'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'preview'
        stage.mkdir()
        inputs = []
        for name in CAMERAS:
            h, w, _ = info['features'][f'observation.images.{name}']['shape']
            path = stage / f'{name}.mp4'
            write_camera(parquet, row, name, (w, h), fps, path)
            inputs.extend(['-i', str(path)])
        # This montage approximates the default square loader resize. The separate
        # videos above retain the full field of view at the exported dimensions.
        filters = ';'.join(f'[{i}:v]scale=256:256:flags=bilinear,setsar=1[v{i}]' for i in range(3))
        subprocess.run([*FFMPEG, *inputs, '-filter_complex_threads', '1', '-filter_complex',
                        filters + ';[v0][v1][v2]hstack=inputs=3[v]', '-map', '[v]',
                        *ENCODE, str(stage / 'three_cameras.mp4')], check=True)
        stage.rename(output)
    print(f"{split}[{episode}] = {row['source']} | {row['length']} frames @ {fps} fps\n{output}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', type=Path, required=True, help='Export root containing train/ and optionally val/')
    ap.add_argument('--split', choices=('train', 'val'), default='train')
    ap.add_argument('--episode', type=int, default=0, help='Zero-based episode index within this split')
    ap.add_argument('--output', type=Path, help='New output directory (default: outputs/camera_previews/...)')
    args = ap.parse_args()
    ds = args.dataset.expanduser().resolve()
    out = args.output or REPO / 'outputs/camera_previews' / ds.name / f'{args.split}_{args.episode:06d}'
    try:
        preview(ds, args.split, args.episode, out.expanduser().resolve())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        ap.exit(1, f'Preview error: {exc}\n')
