#!/usr/bin/env python3
"""Select a processed pickup/release dataset and export a LeRobot RGB-D train set."""
import importlib.util
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
EXPORTER_PATH = BASE/'4_export_lingbot_dataset.py'


def load_exporter():
    spec = importlib.util.spec_from_file_location('vla_data_process_exporter', EXPORTER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load exporter: {EXPORTER_PATH}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def configured_input():
    config_path = BASE/'configs/pipeline_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    path = Path(config.get('output','processed_data')).expanduser()
    return (path if path.is_absolute() else config_path.parent/path).resolve()


def is_processed_root(path):
    return path.is_dir() and (path/'pickup').is_dir() and (path/'release').is_dir()


def main(argv=None):
    exporter = load_exporter()
    parser = exporter.parser()
    parser.description = __doc__
    # This selector prompts for a custom processed-data root when run in a
    # terminal. Non-interactive jobs use the pipeline_config.json output path.
    for action in parser._actions:
        if action.dest in ('input','output'):
            action.default = None
    args = parser.parse_args(argv)

    default_input = configured_input()
    input_root = args.input.expanduser().resolve() if args.input else default_input
    if args.input is None and sys.stdin.isatty():
        entered = input(f'待导出的 processed_data 目录 [{default_input}]: ').strip()
        if entered:
            input_root = Path(entered).expanduser().resolve()
    if not is_processed_root(input_root):
        raise SystemExit(
            f'不是有效的处理结果目录：{input_root}\n'
            '目录内应同时包含 pickup/ 和 release/；可用 --input 指定。'
        )

    # Match the standalone exporter default unless the user supplies --output.
    if args.output is None:
        args.output = BASE/'training_data/pickup_release_rgbd_v1'
    args.input = input_root
    print(f'输入处理数据：{args.input}')
    print(f'训练集输出目录：{args.output}')
    exporter.export(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
