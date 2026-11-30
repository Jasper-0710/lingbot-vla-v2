#!/usr/bin/env python3
"""Merge two labels into one in a local LeRobot v3.0 embedded-image dataset.

Use only after verifying that both labels describe the same task. This script
reads the input without modifying it and publishes a new, fully written copy.
"""

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.utils import load_info, load_stats, load_tasks, write_info, write_stats, write_tasks


def require_new_output(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output already exists: {path}")


def single_task_stat(name, count):
    if name == "count":
        return [count]
    if name in {"min", "max", "mean", "std"} or re.fullmatch(r"q\d+", name):
        return [0]
    raise ValueError(f"Unsupported task_index statistic: {name}")


def read_episodes(source, info, task_ids):
    tables, seen = [], set()
    by_shard = defaultdict(dict)
    task_counts, total_frames = Counter(), 0
    for path in sorted((source / "meta/episodes").glob("*/*.parquet")):
        table = pq.read_table(path)
        tables.append((path.relative_to(source), table))
        cols = ["episode_index", "length", "tasks", "data/chunk_index", "data/file_index"]
        for ep in table.select(cols).to_pylist():
            i, length, labels = ep["episode_index"], ep["length"], ep["tasks"]
            if i in seen or length <= 0 or not labels or not set(labels) <= task_ids.keys():
                raise ValueError(f"Invalid episode metadata: {ep}")
            seen.add(i)
            task_counts.update(set(labels))
            total_frames += length
            shard = Path(info["data_path"].format(
                chunk_index=ep["data/chunk_index"], file_index=ep["data/file_index"],
            ))
            if shard.is_absolute() or ".." in shard.parts:
                raise ValueError(f"Unsafe data path: {shard}")
            by_shard[shard][i] = (length, {task_ids[label] for label in labels})

    if not seen or seen != set(range(info["total_episodes"])) or total_frames != info["total_frames"]:
        raise ValueError("Episode IDs and frame counts must agree with meta/info.json")
    paths = {p.relative_to(source) for p in (source / "data").glob("*/*.parquet")}
    if paths != set(by_shard):
        raise ValueError("Episode metadata must reference exactly the Parquet shards under data/")
    return tables, by_shard, task_counts


def rewrite_shard(src, dst, episodes):
    parquet = pq.ParquetFile(src)
    schema = parquet.schema_arrow
    task_col = schema.get_field_index("task_index")
    if task_col < 0 or not pa.types.is_integer(schema.field(task_col).type):
        raise ValueError(f"{src}: expected an integer task_index column")
    counts, labels = Counter(), defaultdict(set)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(dst, schema, compression="zstd") as writer:
        for batch in parquet.iter_batches(batch_size=64):
            for i, task_id in zip(batch.column("episode_index").to_pylist(), batch.column(task_col).to_pylist()):
                if i not in episodes or task_id not in episodes[i][1]:
                    raise ValueError(f"{src}: unexpected episode_index={i}, task_index={task_id}")
                counts[i] += 1
                labels[i].add(task_id)
            # Keep the original schema (including HF Image metadata) and reuse
            # every non-task column without decoding or re-encoding the JPEGs.
            cols = list(batch.columns)
            cols[task_col] = pa.repeat(pa.scalar(0, type=schema.field(task_col).type), batch.num_rows)
            writer.write_batch(pa.RecordBatch.from_arrays(cols, schema=schema))
    for i, (length, expected) in episodes.items():
        if counts[i] != length or labels[i] != expected:
            raise ValueError(f"{src}: frame count or task IDs disagree with episode {i}")


def merge_tasks(source, output, old, new, expected_source):
    source = source.expanduser().resolve(strict=True)
    output = output.expanduser()
    output = output.parent.resolve() / output.name
    require_new_output(output)
    if output.is_relative_to(source):
        raise ValueError("Output must not be inside the source dataset")

    info = load_info(source)
    if info["codebase_version"] != "v3.0":
        raise ValueError("Expected a LeRobot v3.0 dataset")
    if info.get("video_path") or any(f["dtype"] == "video" for f in info["features"].values()):
        raise ValueError("This script only supports embedded-image datasets, not video-backed ones")
    tasks = load_tasks(source)
    if (old == new or len(tasks) != 2 or set(tasks.index) != {old, new}
            or info["total_tasks"] != 2 or tasks["task_index"].tolist() != [0, 1]):
        raise ValueError(f"Expected exactly two tasks ({old!r}, {new!r}) with dense IDs, got {list(tasks.index)}")
    task_ids = tasks["task_index"].to_dict()
    tables, by_shard, counts = read_episodes(source, info, task_ids)
    if expected_source is not None and counts[old] != expected_source:
        raise ValueError(f"Expected {expected_source} episodes tagged {old!r}, found {counts[old]}")

    stats = load_stats(source)
    if stats is not None and "task_index" in stats:
        stats["task_index"] = {s: single_task_stat(s, info["total_frames"]) for s in stats["task_index"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    input_size = sum((source / path).stat().st_size for path in by_shard)
    if disk_usage(output.parent).free < input_size:
        raise OSError(f"Not enough free space for a second copy (input data is {input_size / 2**30:.2f} GiB)")
    print(f"Merging {counts[old]} episodes tagged {old!r} into {new!r}", flush=True)

    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.tmp-") as temp:
        staged = Path(temp) / "dataset"
        for j, (path, episodes) in enumerate(sorted(by_shard.items()), 1):
            print(f"[{j}/{len(by_shard)}] {path}", flush=True)
            rewrite_shard(source / path, staged / path, episodes)
        for path, table in tables:
            idx = table.schema.get_field_index("tasks")
            field = table.schema.field(idx)
            table = table.set_column(idx, field, pa.array([[new]] * len(table), type=field.type))
            for field in table.schema:
                if field.name.startswith("stats/task_index/"):
                    stat = field.name.rsplit("/", 1)[1]
                    values = [single_task_stat(stat, length) for length in table["length"].to_pylist()]
                    table = table.set_column(
                        table.schema.get_field_index(field.name), field, pa.array(values, type=field.type),
                    )
            dst = staged / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, dst, compression="zstd")
        write_tasks(pd.DataFrame({"task_index": [0]}, index=[new]), staged)
        write_info({**info, "total_tasks": 1}, staged)
        if stats is not None:
            write_stats(stats, staged)
        require_new_output(output)
        staged.rename(output)

    print(f"Done: {output} | {info['total_episodes']} episodes | {info['total_frames']} frames | task 0: {new}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from-task", required=True)
    parser.add_argument("--to-task", required=True)
    parser.add_argument("--expect-source-episodes", type=int, help="Abort if the source label has a different count")
    args = parser.parse_args()
    if args.expect_source_episodes is not None and args.expect_source_episodes <= 0:
        parser.error("--expect-source-episodes must be positive")
    try:
        merge_tasks(args.input, args.output, args.from_task, args.to_task, args.expect_source_episodes)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Relabel failed: {exc}\n")


if __name__ == "__main__":
    main()
