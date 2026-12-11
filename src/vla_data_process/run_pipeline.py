#!/usr/bin/env python3
"""Run ALOHA processing one source episode at a time.

For every source episode the pipeline runs:

    split -> pickup annotation/video -> release annotation/video

This makes each episode inspectable as soon as it is complete and still keeps
the per-episode markers/caches used by :mod:`aloha_pipeline` for resuming.
"""
import argparse
import fcntl
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

from aloha_pipeline import (
    main as run_stage, read_json, write_json, TARGET_STYLE_VERSION,
    SPLIT_POLICY_VERSION, check_annotation_dependencies,
)

SETTINGS = {
    'vlm_url', 'model', 'camera', 'samples', 'max_image_dim', 'min_confidence',
    'timeout', 'detect_url', 'detect_model', 'segment_url', 'preview_seconds', 'release_point_mode',
}

PHASE_LABELS = {
    'split': '分段',
    'pickup': 'pickup识别/标注',
    'release': 'release识别/标注',
}

STATUS_LABELS = {
    'success': '本阶段完成',
    'skipped': '已完成，跳过',
    'identity_updated': '身份复核已更新',
    'target_updated': '目标描述已更新',
    'visualization_updated': '可视化已刷新',
    'failed': '失败',
    'interrupted': '中断',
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


def source_episodes(source, *, episode=None, limit=None):
    """Return source episode roots in the same order as ``aloha_pipeline``.

    ``aloha_pipeline`` discovers an episode from ``raw/meta/info.json``.  Use
    the same discovery rule here so that the outer loop and each stage always
    refer to the same episode.
    """
    roots = sorted({p.parent.parent.parent for p in source.rglob('raw/meta/info.json')})
    if episode:
        roots = [root for root in roots if episode in str(root)]
    if limit is not None:
        roots = roots[:limit]
    return roots


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _report_status(report, root):
    """Get the selected episode's status from a single-stage report."""
    if not isinstance(report, list):
        return 'unknown'
    root_text = str(root)
    for item in reversed(report):
        if not isinstance(item, dict):
            continue
        episode_path = str(item.get('episode', ''))
        if episode_path == root_text or root_text.endswith(episode_path) or episode_path.endswith(root_text):
            return item.get('status', 'unknown')
    return report[-1].get('status', 'unknown') if report and isinstance(report[-1], dict) else 'unknown'


def run(config, *, episode=None, limit=None, overwrite=False, refresh_targets=False):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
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
    if overwrite:
        common += ['--overwrite']
    roots = source_episodes(source, episode=episode, limit=limit)
    if not roots:
        raise ValueError(f'No source episodes found in {source}')
    # A missing annotation dependency affects the whole batch. Fail before any
    # VLM request, splitting work, or changes to existing resume metadata.
    check_annotation_dependencies()
    logging.info('预检查通过：检测/分割工具依赖已就绪（未请求服务）。')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.pipeline.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another pipeline is already writing this output directory') from exc
        progress_path = output/'pipeline_progress.json'
        previous = {}
        if progress_path.exists():
            try:
                previous = read_json(progress_path)
            except Exception:
                logging.warning('已有 pipeline_progress.json 无法读取，将通过阶段完成标记重新检查进度')

        if not isinstance(previous, dict):
            previous = {}
        selected_episodes = [str(root.relative_to(source)) for root in roots]
        same_location = (previous.get('source') == str(source)
                         and previous.get('output') == str(output))
        prior_current = previous.get('current') if same_location else None
        if prior_current and prior_current.get('episode') not in selected_episodes:
            prior_current = None
        if prior_current and previous.get('status') in ('running', 'interrupted'):
            logging.warning(
                '检测到上次未完成：episode=%s，阶段=%s，状态=%s。将从所选列表开头检查；'
                '已完成阶段会显示“已完成，跳过”，未完成阶段会重试并复用有效 VLM 缓存。',
                prior_current.get('episode', '?'),
                PHASE_LABELS.get(prior_current.get('phase'), prior_current.get('phase', '?')),
                prior_current.get('status', 'unknown'),
            )
        elif same_location and previous.get('status') == 'completed':
            logging.info('上次任务已完成；本次将检查已有完成标记，只处理需要更新的阶段。')

        episode_names = selected_episodes
        progress = {
            'version': 1,
            'source': str(source),
            'output': str(output),
            'episodes': episode_names,
            'total_episodes': len(roots),
            'status': 'running',
            'current': None,
            'last_completed': previous.get('last_completed') if same_location else None,
            'started_at': _now(),
            'updated_at': _now(),
        }

        def save_progress():
            progress['updated_at'] = _now()
            write_json(progress_path, progress)

        logging.info(
            '任务开始：共 %d 条 episode；每条顺序为 split → pickup → release；输出目录：%s',
            len(roots), output,
        )
        if prior_current:
            last = progress.get('last_completed') or {}
            logging.info('上次最后完成阶段：episode=%s，阶段=%s，结果=%s',
                         last.get('episode', '暂无'),
                         last.get('phase_label', last.get('phase', '暂无')),
                         STATUS_LABELS.get(last.get('result'), last.get('result', '暂无')))
        save_progress()
        # Keep the report shape compatible with the previous implementation,
        # but append each stage's single-episode report as it is completed.
        reports = {
            phase: {'exit_code': 0, 'episodes': []}
            for phase in ['split','pickup','release']
        }
        interrupted = False
        phase_count = len(PHASE_LABELS)
        total_work = len(roots) * phase_count
        phase_statuses = {phase: 0 for phase in PHASE_LABELS}
        for index, root in enumerate(roots, start=1):
            relative = str(root.relative_to(source))
            logging.info('========== Episode %d/%d (%.1f%%): %s ==========',
                         index, len(roots), 100 * index / len(roots), relative)
            episode_failed = False
            for phase_index, phase in enumerate(PHASE_LABELS, start=1):
                work_index = (index - 1) * phase_count + phase_index
                progress['current'] = {
                    'episode': relative,
                    'episode_index': index,
                    'phase': phase,
                    'phase_label': PHASE_LABELS[phase],
                    'phase_index': phase_index,
                    'phase_count': phase_count,
                    'work_index': work_index,
                    'work_total': total_work,
                    'status': 'running',
                }
                save_progress()
                phase_started = time.monotonic()
                logging.info('[进度 %d/%d | episode %d/%d] 开始：%s / %s',
                             work_index, total_work, index, len(roots), relative,
                             PHASE_LABELS[phase])
                argv = list(common) + ['--episode', relative]
                argv += ['--input',str(source if phase=='split' else output/phase)]
                if phase == 'split':
                    argv += ['--output',str(output),'--transition-ratio',str(config.get('transition_ratio',.5))]
                elif refresh_targets:
                    argv += ['--refresh-targets']
                try:
                    code = run_stage(phase,argv)
                    report_path = (output if phase=='split' else output/phase)/f'{phase}_report.json'
                    stage_report = read_json(report_path) if report_path.exists() else []
                    reports[phase]['episodes'].extend(stage_report if isinstance(stage_report,list) else [stage_report])
                    reports[phase]['exit_code'] = max(reports[phase]['exit_code'], code)
                    stage_status = _report_status(stage_report, root)
                    duration = time.monotonic() - phase_started
                    phase_statuses[phase] += 1
                    progress['current'].update(status='completed' if code == 0 else 'failed',
                                                result=stage_status, duration_seconds=round(duration, 2))
                    if code == 0:
                        progress['last_completed'] = {
                            'episode': relative,
                            'phase': phase,
                            'phase_label': PHASE_LABELS[phase],
                            'result': stage_status,
                            'updated_at': _now(),
                        }
                    save_progress()
                    logging.info('[进度 %d/%d] %s / %s：%s，用时 %.1f 秒；'
                                 '阶段进度 split=%d pickup=%d release=%d',
                                 work_index, total_work, relative, PHASE_LABELS[phase],
                                 STATUS_LABELS.get(stage_status, stage_status), duration,
                                 phase_statuses['split'], phase_statuses['pickup'],
                                 phase_statuses['release'])
                    if code:
                        episode_failed = True
                        logging.error('Episode %s failed in %s; skip remaining stages for this episode',
                                      relative, phase)
                        break
                except KeyboardInterrupt:
                    reports[phase]['exit_code'] = 130
                    reports[phase]['status'] = 'interrupted'
                    reports[phase]['resume'] = (
                        'Rerun the same command; completed episodes and cached VLM results are reused.'
                    )
                    duration = time.monotonic() - phase_started
                    progress['status'] = 'interrupted'
                    progress['current'].update(status='interrupted', duration_seconds=round(duration, 2))
                    save_progress()
                    write_json(output/'pipeline_report.json',reports)
                    logging.warning(
                        '收到 Ctrl+C：停在 episode %d/%d（%s）/%s；之前已完成的阶段和 VLM 缓存已保留。'
                        '重新运行同一命令即可续跑。',
                        index, len(roots), relative, PHASE_LABELS[phase],
                    )
                    interrupted = True
                    break
                except (Exception,SystemExit) as exc:
                    logging.exception('Episode %s failed in %s: %s', relative, phase, exc)
                    reports[phase]['exit_code'] = 1
                    reports[phase]['episodes'].append({
                        'episode': str(root), 'status': 'failed', 'error': str(exc),
                    })
                    progress['current'].update(status='failed', error=str(exc),
                                                duration_seconds=round(time.monotonic() - phase_started, 2))
                    save_progress()
                    episode_failed = True
                    break

                # Refresh the overview/index immediately after each phase so
                # the newly generated visualization is available for inspection.
                build_index(output)

            # Persist both the combined report and resumable progress after
            # every phase/episode, including a partial episode.
            write_json(output/'pipeline_report.json',reports)
            if interrupted:
                raise KeyboardInterrupt
            if episode_failed:
                logging.warning('Episode %s 本轮未完成；记录失败后继续下一条。', relative)
            else:
                logging.info('Episode %d/%d 已完成：%s（pickup 和 release 可视化均已检查/生成）',
                             index, len(roots), relative)
        build_index(output)
        has_errors = any(v['exit_code'] for v in reports.values())
        progress['status'] = 'completed_with_errors' if has_errors else 'completed'
        progress['current'] = None
        progress['finished_at'] = _now()
        save_progress()
        logging.info('任务结束：状态=%s；本轮阶段进度 split=%d/%d pickup=%d/%d release=%d/%d；'
                     '进度文件：%s',
                     progress['status'], phase_statuses['split'], len(roots),
                     phase_statuses['pickup'], len(roots), phase_statuses['release'], len(roots),
                     progress_path)
        return int(has_errors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parent/'configs/pipeline_config.json')
    parser.add_argument('--input',type=Path,help='原始 collection_data 目录；省略时读取配置文件')
    parser.add_argument('--output',type=Path,help='处理结果目录；省略时读取配置文件')
    parser.add_argument('--episode')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--overwrite',action='store_true',help='重建选中数据的分段及注释')
    parser.add_argument('--refresh-targets',action='store_true',help='保留已有分段坐标，仅刷新描述及展示')
    parser.add_argument('--release-point-mode',choices=['first_frame','persistent'])
    args = parser.parse_args(argv)
    args.config = args.config.expanduser().resolve()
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
