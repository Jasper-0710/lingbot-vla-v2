#!/usr/bin/env python3
"""Convert a local LeRobot v2.1 dataset with embedded images to v3.0.

Run in the LingBot training environment (tested with LeRobot 0.4.2). The
source is read-only and the output must be a new directory. MP4-backed or
path-only image datasets are not supported. This script does not use the Hub.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.utils import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_FILE_SIZE_IN_MB,
    DEFAULT_DATA_PATH,
    DEFAULT_EPISODES_PATH,
    DEFAULT_VIDEO_FILE_SIZE_IN_MB,
    cast_stats_to_numpy,
    flatten_dict,
    get_hf_features_from_features,
    load_info,
    write_info,
    write_stats,
    write_tasks,
)


def indexed_jsonl(path, index_key):
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if any(type(row[index_key]) is not int for row in rows):
        raise ValueError(f"{path}: {index_key} values must be integers")
    rows.sort(key=lambda row: row[index_key])
    if any(row[index_key] != i for i, row in enumerate(rows)):
        raise ValueError(f"{path}: {index_key} values must be unique and contiguous, starting at 0")
    return rows


def group_episodes(source, info, episodes, target_bytes):
    group, size = [], 0
    for episode in episodes:
        ep_id = episode["episode_index"]
        relative = Path(info["data_path"].format(episode_index=ep_id, episode_chunk=ep_id // info["chunks_size"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe data_path in meta/info.json: {relative}")
        path = source / relative
        episode_size = path.stat().st_size
        # Keep each episode in one file. The target is approximate; a single
        # episode larger than the target gets its own shard.
        if group and size + episode_size > target_bytes:
            yield group
            group, size = [], 0
        group.append((episode, path))
        size += episode_size
    if group:
        yield group


def copy_episode(path, writer, episode, start, image_keys):
    ep_id, length = episode["episode_index"], episode["length"]
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != length:
        raise ValueError(f"{path}: frame count does not match meta/episodes.jsonl (expected {length})")
    schema = writer.schema
    source_schema = parquet.schema_arrow
    if len(source_schema) != len(schema) or {f.name: f.type for f in source_schema} != {
        f.name: f.type for f in schema
    }:
        raise ValueError(f"{path}: Parquet columns or types do not match meta/info.json")

    task_ids, offset = set(), 0
    for batch in parquet.iter_batches(batch_size=64):
        frames = np.arange(offset, offset + batch.num_rows, dtype=np.int64)
        if (
            not np.array_equal(batch.column("frame_index").to_numpy(zero_copy_only=False), frames)
            or not np.array_equal(batch.column("index").to_numpy(zero_copy_only=False), start + frames)
            or not (batch.column("episode_index").to_numpy(zero_copy_only=False) == ep_id).all()
        ):
            raise ValueError(f"{path}: noncontiguous frame/global index or unexpected episode_index")
        task_ids.update(pc.unique(batch.column("task_index")).to_pylist())
        for key in image_keys:
            image = batch.column(key)
            payload = image.field("bytes")
            if image.null_count or payload.null_count or pc.any(pc.equal(pc.binary_length(payload), 0)).as_py():
                raise ValueError(f"{path}: {key} is missing embedded image bytes")

        # Only repack the Parquet rows: do not decode images, cast actions, or
        # change frame/task IDs. The output schema supplies the HF Image metadata.
        writer.write_batch(pa.RecordBatch.from_arrays([batch.column(k) for k in schema.names], schema=schema))
        offset += batch.num_rows
    return task_ids


def write_data(source, staged, info, episodes, task_names, episode_stats, shard_mib):
    schema = get_hf_features_from_features(info["features"]).arrow_schema
    image_keys = [key for key, feature in info["features"].items() if feature["dtype"] == "image"]
    task_counts = Counter(dict.fromkeys(task_names, 0))
    frame_offset, records = 0, []
    for shard, group in enumerate(group_episodes(source, info, episodes, shard_mib * 2**20)):
        chunk_index, file_index = divmod(shard, DEFAULT_CHUNK_SIZE)
        relative = DEFAULT_DATA_PATH.format(chunk_index=chunk_index, file_index=file_index)
        path = staged / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        first, last = group[0][0]["episode_index"], group[-1][0]["episode_index"]
        print(f"Writing {relative}: episodes {first}–{last}", flush=True)
        with pq.ParquetWriter(path, schema, compression="zstd", use_dictionary=False) as writer:
            for episode, source_path in group:
                task_ids = copy_episode(source_path, writer, episode, frame_offset, image_keys)
                if any(task_id is None or not 0 <= task_id < len(task_names) for task_id in task_ids):
                    raise ValueError(f"{source_path}: task_index not found in meta/tasks.jsonl")
                labels = {task_names[i] for i in task_ids}
                if labels != set(episode["tasks"]):
                    raise ValueError(f"{source_path}: frame task labels disagree with meta/episodes.jsonl")
                task_counts.update(labels)

                # Assign the shard indices only after deciding which file holds
                # this episode. The upper frame bound is exclusive.
                next_offset = frame_offset + episode["length"]
                records.append({
                    **episode,
                    **flatten_dict({"stats": episode_stats[episode["episode_index"]]}),
                    "data/chunk_index": chunk_index,
                    "data/file_index": file_index,
                    "dataset_from_index": frame_offset,
                    "dataset_to_index": next_offset,
                    "meta/episodes/chunk_index": 0,
                    "meta/episodes/file_index": 0,
                })
                frame_offset = next_offset
    return records, task_counts


def require_new_output(output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists; choose a new directory: {output}")


def convert(source, output, shard_mib):
    source = source.expanduser().resolve(strict=True)
    output = output.expanduser()
    output = output.parent.resolve() / output.name
    require_new_output(output)
    if output.is_relative_to(source):
        raise ValueError("Output must not be inside the source dataset")

    info = load_info(source)
    if info["codebase_version"] != "v2.1":
        raise ValueError(f"Expected LeRobot v2.1, got {info['codebase_version']!r}")
    if info.get("video_path") or any(f["dtype"] == "video" for f in info["features"].values()):
        raise ValueError("This converter only supports embedded Parquet images, not MP4 videos")

    episodes = indexed_jsonl(source / "meta/episodes.jsonl", "episode_index")
    task_names = [row["task"] for row in indexed_jsonl(source / "meta/tasks.jsonl", "task_index")]
    stats = [row["stats"] for row in indexed_jsonl(source / "meta/episodes_stats.jsonl", "episode_index")]
    if not episodes or len(episodes) != info["total_episodes"] or len(stats) != len(episodes):
        raise ValueError("Episode counts in info.json, episodes.jsonl and episodes_stats.jsonl must match")
    if not task_names or len(task_names) != info["total_tasks"] or len(set(task_names)) != len(task_names):
        raise ValueError("Task names must be unique and agree with total_tasks in info.json")
    lengths = [ep["length"] for ep in episodes]
    if any(type(length) is not int or length <= 0 for length in lengths) or sum(lengths) != info["total_frames"]:
        raise ValueError("Episode lengths in episodes.jsonl must be positive and sum to total_frames")
    global_stats = aggregate_stats([cast_stats_to_numpy(row) for row in stats])

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.tmp-") as temp:
        staged = Path(temp) / "dataset"
        records, task_counts = write_data(source, staged, info, episodes, task_names, stats, shard_mib)

        ep_path = staged / DEFAULT_EPISODES_PATH.format(chunk_index=0, file_index=0)
        ep_path.parent.mkdir(parents=True, exist_ok=True)
        # Include optional v2.1 episode fields even when absent in the first row.
        keys = dict.fromkeys(key for record in records for key in record)
        episode_table = pa.Table.from_pylist([{key: record.get(key) for key in keys} for record in records])
        pq.write_table(episode_table, ep_path, compression="zstd")
        write_tasks(pd.DataFrame({"task_index": range(len(task_names))}, index=task_names), staged)
        write_stats(global_stats, staged)

        info.pop("total_chunks", None)
        info.pop("total_videos", None)
        info.update(
            codebase_version="v3.0",
            chunks_size=DEFAULT_CHUNK_SIZE,
            data_files_size_in_mb=shard_mib,
            video_files_size_in_mb=DEFAULT_VIDEO_FILE_SIZE_IN_MB,
            data_path=DEFAULT_DATA_PATH,
            video_path=None,
        )
        for feature in info["features"].values():
            feature["fps"] = info["fps"]
        write_info(info, staged)

        require_new_output(output)
        staged.rename(output)

    print(f"Done: {output} | {len(episodes)} episodes | {info['total_frames']} frames")
    print("Episodes per task (an episode may contain more than one task):")
    for task, count in task_counts.items():
        print(f"  {task}: {count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Local v2.1 dataset directory")
    parser.add_argument("--output", type=Path, required=True, help="New local v3.0 dataset directory")
    parser.add_argument(
        "--shard-mib",
        type=int,
        default=DEFAULT_DATA_FILE_SIZE_IN_MB,
        help="Approximate target shard size in MiB (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.shard_mib <= 0:
        parser.error("--shard-mib must be positive")
    try:
        convert(args.input, args.output, args.shard_mib)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Conversion failed: {exc}\n")


if __name__ == "__main__":
    main()
