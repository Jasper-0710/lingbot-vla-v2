#!/usr/bin/env python3
"""One command for incremental ALOHA split -> pickup -> release processing."""
import argparse
import fcntl
import logging
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

from aloha_pipeline import main as run_stage, read_json, write_json, TARGET_STYLE_VERSION, SPLIT_POLICY_VERSION

SETTINGS = {
    'vlm_url', 'model', 'camera', 'samples', 'max_image_dim', 'min_confidence',
    'timeout', 'detect_url', 'detect_model', 'segment_url', 'preview_seconds', 'release_point_mode',
}


def build_index(output):
    entries=[]
    pictures={}
    for phase in ['pickup','release']:
        for path in sorted((output/phase).rglob('annotation.json')):
            annotation=read_json(path)
            marker=path.parent/'split_complete.json'
            if (annotation.get('target_style_version') != TARGET_STYLE_VERSION
                    or not annotation.get(f'{phase}_identity_verification')
                    or not marker.exists() or read_json(marker).get('split_policy_version') != SPLIT_POLICY_VERSION):
                continue
            relative=path.parent.relative_to(output/phase)
            entries.append({'episode':str(relative),'phase':phase,'target':annotation['target'],
                            'coordinates':annotation.get('bbox_xyxy',annotation.get('point_xy')),
                            'source_frame_range':annotation['source']['source_frame_range'],
                            'annotation':str(path.relative_to(output)),
                            'visualization':str((path.parent/'visualization.mp4').relative_to(output))})
            pictures.setdefault(str(relative),{})[phase]=path.parent/'first_frame_annotated.png'
    keys=sorted(pictures)
    # Overview stays bounded for large batches; the index always contains every result.
    shown=keys[:10]
    if shown:
        canvas=Image.new('RGB',(1280,len(shown)*500),'white')
        draw=ImageDraw.Draw(canvas)
        for row,key in enumerate(shown):
            for col,phase in enumerate(['pickup','release']):
                draw.text((col*640+6,row*500+3),key+' '+phase,fill='black')
                path=pictures[key].get(phase)
                if path and path.exists():
                    with Image.open(path) as im:
                        canvas.paste(ImageOps.contain(im.convert('RGB'),(640,480)),(col*640,row*500+20))
        canvas.save(output/'overview.jpg')
    else:
        (output/'overview.jpg').unlink(missing_ok=True)
    write_json(output/'index.json',{'entries':entries,'overview_episodes':shown,'total_episodes':len(keys)})


def run(config, *, episode=None, limit=None, overwrite=False, refresh_targets=False):
    source = Path(config.get('input','collection_data')).resolve()
    output = Path(config.get('output','processed_data')).resolve()
    if not source.is_dir():
        raise ValueError(f'Input directory does not exist: {source}')
    if output == source or source in output.parents:
        raise ValueError('Output must be outside input, to avoid processing generated data as new recordings')
    unknown = set(config) - SETTINGS - {'input','output','transition_ratio'}
    if unknown:
        raise ValueError(f'Unknown config settings: {sorted(unknown)}')
    common = []
    for name in sorted(SETTINGS & set(config)):
        common += ['--'+name.replace('_','-'),str(config[name])]
    if episode:
        common += ['--episode',episode]
    if limit is not None:
        common += ['--limit',str(limit)]
    if overwrite:
        common += ['--overwrite']
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.pipeline.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another pipeline is already writing this output directory') from exc
        reports = {}
        for phase in ['split','pickup','release']:
            argv = list(common)
            argv += ['--input',str(source if phase=='split' else output/phase)]
            if phase == 'split':
                argv += ['--output',str(output),'--transition-ratio',str(config.get('transition_ratio',.5))]
            elif refresh_targets:
                argv += ['--refresh-targets']
            try:
                code = run_stage(phase,argv)
                report_path = (output if phase=='split' else output/phase)/f'{phase}_report.json'
                reports[phase] = {'exit_code':code,'episodes':read_json(report_path)}
            except KeyboardInterrupt:
                reports[phase] = {'exit_code':130,'status':'interrupted',
                                  'resume':'Rerun the same command; completed episodes and cached VLM results are reused.'}
                write_json(output/'pipeline_report.json',reports)
                raise
            except (Exception,SystemExit) as exc:
                logging.exception('Stage failed: %s',phase)
                reports[phase] = {'exit_code':1,'error':str(exc)}
            write_json(output/'pipeline_report.json',reports)
        build_index(output)
        return int(any(v['exit_code'] for v in reports.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('pipeline_config.json'))
    parser.add_argument('--input',type=Path,help='原始 collection_data 目录；省略时读取配置文件')
    parser.add_argument('--output',type=Path,help='处理结果目录；省略时读取配置文件')
    parser.add_argument('--episode')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--overwrite',action='store_true',help='重建选中数据的分段及注释')
    parser.add_argument('--refresh-targets',action='store_true',help='保留已有分段坐标，仅刷新描述及展示')
    parser.add_argument('--release-point-mode',choices=['first_frame','persistent'])
    args = parser.parse_args(argv)
    config = read_json(args.config)
    if args.release_point_mode is not None:
        config['release_point_mode'] = args.release_point_mode
    # Config paths are relative to the config file; explicit CLI paths are relative to cwd.
    for name in ['input','output']:
        configured = Path(config.get(name,'collection_data' if name=='input' else 'processed_data'))
        config[name] = str(getattr(args,name).resolve() if getattr(args,name) is not None
                           else (args.config.parent/configured).resolve())
    try:
        return run(config,episode=args.episode,limit=args.limit,overwrite=args.overwrite,refresh_targets=args.refresh_targets)
    except KeyboardInterrupt:
        logging.warning('Interrupted. Progress is saved per episode; rerun the same command to resume.')
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
