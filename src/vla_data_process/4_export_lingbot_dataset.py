#!/usr/bin/env python3
"""Export visual-cue pickup/release episodes as server-2.40-compatible LeRobot v3."""
import argparse
import copy
from dataclasses import dataclass
import fcntl
import hashlib
import io
import json
import logging
import math
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
import yaml

BASE = Path(__file__).resolve().parent
REPO_ROOT = BASE.parents[1]
TRAIN_TEMPLATE = REPO_ROOT / 'configs/vla/real_robot/lingbot_2_40_train.yaml'
VERSION = 2
NAME = 'aloha_pickup_release_rgbd'
TASKS = ['Pick up the object in the red box.',
         'Place the object held in the gripper at the blue marked point.']
CAMERAS = ['observation.images.cam_high', 'observation.images.cam_left_wrist',
           'observation.images.cam_right_wrist', 'observation.images.cam_realsense_color']
DEPTH_FEATURE = 'observation.depth.cam_realsense_depth'
CAMERA_NAMES = ['camera_top', 'camera_wrist_left', 'camera_wrist_right', 'camera_realsense']
DATA_COLUMNS = ['observation.state', 'observation.velocity', 'observation.effort', 'action',
                'base_action', 'recording.elapsed_time', 'recording.segment_index', 'timestamp',
                'frame_index', 'episode_index', 'index', 'task_index']
COLUMNS = DATA_COLUMNS + CAMERAS + [DEPTH_FEATURE]
JOINTS = list(range(6)) + list(range(7,13))
GRIPPERS = [6,13]
JOINT_NAMES = ['left_waist','left_shoulder','left_elbow','left_forearm_roll',
               'left_wrist_angle','left_wrist_rotate','left_gripper','right_waist',
               'right_shoulder','right_elbow','right_forearm_roll','right_wrist_angle',
               'right_wrist_rotate','right_gripper']
LOG = logging.getLogger('training_export')


@dataclass(frozen=True)
class ExportProfile:
    name: str
    phases: tuple[str, ...]
    tasks: tuple[str, ...]  # Position in this tuple is the LeRobot task_index.
    include_realsense: bool

    @property
    def cameras(self):
        return CAMERAS if self.include_realsense else CAMERAS[:3]

    @property
    def camera_names(self):
        return CAMERA_NAMES if self.include_realsense else CAMERA_NAMES[:3]

    @property
    def columns(self):
        return DATA_COLUMNS + self.cameras + ([DEPTH_FEATURE] if self.include_realsense else [])


PAIRED_RGBD = ExportProfile(NAME, ('pickup', 'release'), tuple(TASKS), True)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise ValueError(f'{path}: {exc}') from exc


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_episode(root, phase_dir, phase, profile):
    if not (root/'annotation.json').is_file():
        raise ValueError(f'Missing annotation.json: {root}')
    annotation = read_json(root/'annotation.json')
    provenance = read_json(root/'provenance.json')
    if annotation['phase'] != phase or provenance['phase'] != phase:
        raise ValueError(f'Phase mismatch: {root}')
    if annotation.get('camera') != CAMERAS[0] or annotation.get('reference_frame') != 0:
        raise ValueError(f'Expected head-camera first-frame coordinates: {root}')
    if annotation.get('source',{}).get('source_frame_range') != provenance['source_frame_range']:
        raise ValueError(f'Stale annotation range: {root}')
    if annotation.get('source',{}).get('source_episode') != provenance['source_episode']:
        raise ValueError(f'Stale annotation source: {root}')
    identity = annotation.get(f'{phase}_identity_verification',{})
    if identity.get('same_held_object') is not True:
        raise ValueError(f'Unverified object identity: {root}; rerun scripts 2/3')
    data_files = list((root/'raw/data').rglob('*.parquet'))
    if len(data_files) != 1:
        raise ValueError(f'Expected one source episode parquet, found {len(data_files)}: {root}')
    info = read_json(root/'raw/meta/info.json')
    missing = set(profile.columns) - set(info['features'])
    if missing:
        raise ValueError(f'Missing required camera/robot features {sorted(missing)}: {root}')
    for key in ['action','observation.state']:
        if info['features'][key].get('names') != JOINT_NAMES:
            raise ValueError(f'Unexpected ALOHA joint order for {key}: {root}')
    for camera in profile.cameras:
        camera_feature = info['features'][camera]
        shape = camera_feature.get('shape', [])
        if camera_feature.get('dtype') != 'image' or len(shape) != 3 or shape[-1] != 3:
            raise ValueError(f'Expected an HxWx3 RGB feature {camera}: {root}')
    realsense = None
    if profile.include_realsense:
        depth_feature = info['features'][DEPTH_FEATURE]
        rgb_shape = info['features'][CAMERAS[-1]].get('shape',[])
        if (depth_feature.get('dtype') != 'depth'
                or depth_feature.get('encoding') != 'png16'
                or depth_feature.get('source_dtype') != 'uint16'
                or depth_feature.get('shape') != rgb_shape[:2]):
            raise ValueError(f'Expected color-aligned uint16 PNG16 depth feature {DEPTH_FEATURE}: {root}')
        realsense_path = root/'raw/meta/realsense.json'
        realsense = read_json(realsense_path) if realsense_path.exists() else None
    return {'root':root, 'phase':phase, 'relative':str(Path(phase)/root.relative_to(phase_dir)),
            'group':provenance['source_episode'], 'annotation':annotation,
            'provenance':provenance,'info':info,'parquet':data_files[0], 'realsense':realsense}


def discover(source, profile=PAIRED_RGBD):
    records = []
    for phase in profile.phases:
        phase_dir = source/phase if len(profile.phases) > 1 or (source/phase).is_dir() else source
        for marker in sorted(phase_dir.rglob('split_complete.json')):
            records.append(read_episode(marker.parent, phase_dir, phase, profile))
    if not records:
        raise ValueError(f'No completed pickup/release episodes in {source}')
    groups = {}
    for r in records:
        groups.setdefault(r['group'],[]).append(r['phase'])
    if any(sorted(phases) != sorted(profile.phases) for phases in groups.values()):
        raise ValueError(f'Each original recording needs exactly one episode per selected phase: {profile.phases}')
    if len(profile.phases) > 1:
        for group in groups:
            pair={r['phase']:r['provenance']['source_frame_range'] for r in records if r['group']==group}
            if pair['pickup'][0]!=0 or pair['pickup'][1]!=pair['release'][0]:
                raise ValueError(f'Pickup/release ranges overlap or have a gap: {group}')
    return sorted(records,key=lambda r:(r['group'],0 if r['phase']=='pickup' else 1))


def split_groups(records, val_ratio, seed):
    groups = sorted({r['group'] for r in records})
    if val_ratio > 0 and len(groups) < 2:
        raise ValueError('At least two original recordings are needed for train/val; use --val-ratio 0')
    shuffled = list(groups)
    random.Random(seed).shuffle(shuffled)
    count = min(len(groups)-1,max(1,math.floor(len(groups)*val_ratio))) if val_ratio else 0
    val = set(shuffled[:count])
    return {part:[r for r in records if (r['group'] in val) == (part=='val')]
            for part in ['train','val']}


def decode_image(cell, source_root):
    data = cell.get('bytes')
    if data is None:
        path = Path(cell['path'])
        data = (path if path.is_absolute() else source_root/'raw'/path).read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        return im.convert('RGB')


def cell_bytes(cell, root):
    if cell.get('bytes') is not None:
        return cell['bytes']
    path = Path(cell['path'])
    return (path if path.is_absolute() else Path(root)/'raw'/path).read_bytes()


def decode_depth(cell, source_root):
    data = cell_bytes(cell,source_root)
    with Image.open(io.BytesIO(data)) as im:
        array = np.asarray(im)
    if array.ndim != 2 or array.dtype.kind not in 'ui':
        raise ValueError(f'Expected a single-channel integer depth PNG, got shape={array.shape}, dtype={array.dtype}')
    if array.size and (int(array.min()) < 0 or int(array.max()) > 65535):
        raise ValueError('Depth PNG values do not fit uint16')
    return array.astype(np.uint16,copy=False)


def hint_coordinates(annotation, size):
    w,h = size
    if annotation['phase'] == 'pickup':
        box = np.asarray(annotation['bbox_xyxy'],dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all() or not (0<=box[0]<box[2]<w and 0<=box[1]<box[3]<h):
            raise ValueError(f'Invalid pickup bbox: {box}')
        return box.tolist()
    point = np.asarray(annotation['point_xy'],dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all() or not (0<=point[0]<w and 0<=point[1]<h):
        raise ValueError(f'Invalid release point: {point}')
    return point.tolist()


def draw_hint(im, annotation):
    im = im.copy()
    draw = ImageDraw.Draw(im)
    coords = hint_coordinates(annotation, im.size)
    if annotation['phase'] == 'pickup':
        draw.rectangle(coords,outline=(255,0,0),width=4)
    else:
        x,y = coords
        draw.ellipse((x-8,y-8,x+8,y+8),fill=(0,100,255),outline='white',width=2)
        draw.line((x-15,y,x+15,y),fill=(0,100,255),width=2)
        draw.line((x,y-15,x,y+15),fill=(0,100,255),width=2)
    return im


def image_cells(table, record, args):
    cells = table[CAMERAS[0]].to_pylist()
    first = decode_image(cells[0],record['root'])
    if list(first.size) != record['annotation']['image_size']:
        raise ValueError('Annotation and source image sizes differ')
    reference = draw_hint(first,record['annotation'])
    mode = args.pickup_box_mode if record['phase']=='pickup' else args.release_point_mode
    hint_frames = len(cells) if mode == 'persistent' else (
        getattr(args, 'box_frames', 1) if record['phase'] == 'pickup' else 1)
    result = []
    for i,cell in enumerate(cells):
        current = decode_image(cell,record['root'])
        if current.size != first.size:
            raise ValueError('Image size changes within episode')
        if i < hint_frames:
            current = draw_hint(current,record['annotation'])
        if args.hint_layout == 'reference_panel':
            canvas = Image.new('RGB',(first.width*2,first.height))
            canvas.paste(reference,(0,0))
            canvas.paste(current,(first.width,0))
            current = canvas
        elif i >= hint_frames and cell.get('bytes') is not None:
            result.append({'bytes':cell['bytes'],'path':None})
            continue
        buf = io.BytesIO()
        current.save(buf,format='JPEG',quality=95,subsampling=0)
        result.append({'bytes':buf.getvalue(),'path':None})
    return result


def replace(table, key, values):
    idx = table.schema.get_field_index(key)
    return table.set_column(idx,table.schema.field(key),pa.array(values,type=table.schema.field(key).type))


def hf_metadata(features):
    result = {}
    for key,f in features.items():
        if f['dtype']=='image':
            result[key]={'_type':'Image'}
        elif f['dtype']=='depth':
            # Keep the PNG16 payload as a lossless image field; do not decode it
            # into RGB or flatten the HxW pixels into a numeric sequence.
            result[key]={'_type':'Image','dtype':f.get('source_dtype','uint16'),
                         'shape':f['shape'],'encoding':f.get('encoding','png16')}
        elif f['shape']==[1]:
            result[key]={'dtype':f['dtype'],'_type':'Value'}
        else:
            result[key]={'feature':{'dtype':f['dtype'],'_type':'Value'},
                         'length':f['shape'][0],'_type':'Sequence'}
    return {b'huggingface':json.dumps({'info':{'features':result}}).encode()}


def array_stats(array, weights=None):
    array = np.asarray(array,dtype=np.float64)
    if array.ndim==1:
        array=array[:,None]
    if not np.isfinite(array).all():
        raise ValueError('Non-finite robot data')
    weights = np.ones(len(array),dtype=np.int64) if weights is None else np.asarray(weights,dtype=np.int64)
    count = int(weights.sum())
    mean = np.average(array,axis=0,weights=weights)
    std = np.sqrt(np.average((array-mean)**2,axis=0,weights=weights))
    result={'min':array.min(0).tolist(),'max':array.max(0).tolist(),
            'mean':mean.tolist(),'std':std.tolist(),'count':[count]}
    # Exact numpy-style quantiles of the repeated values, without materializing N*horizon rows.
    for q in [.01,.02,.10,.50,.90,.98,.99]:
        at=(count-1)*q; low=int(math.floor(at));high=int(math.ceil(at))
        values=[]
        for col in range(array.shape[1]):
            order=np.argsort(array[:,col],kind='stable')
            cumulative=np.cumsum(weights[order])
            a=array[order[np.searchsorted(cumulative,low,side='right')],col]
            b=array[order[np.searchsorted(cumulative,high,side='right')],col]
            values.append(float(a+(b-a)*(at-low)))
        result[f'q{round(q*100):02d}']=values
    return result


def episode_stats(table, record):
    result={}
    for key in table.column_names:
        if key == DEPTH_FEATURE:
            low=high=total=total_sq=None
            pixels=0
            for cell in table[key].to_pylist():
                depth=decode_depth(cell,record['root']).astype(np.float64)
                lo=float(depth.min());hi=float(depth.max())
                low=lo if low is None else min(low,lo)
                high=hi if high is None else max(high,hi)
                total=float(depth.sum(dtype=np.float64)) if total is None else total+float(depth.sum(dtype=np.float64))
                total_sq=float(np.square(depth).sum(dtype=np.float64)) if total_sq is None else total_sq+float(np.square(depth).sum(dtype=np.float64))
                pixels+=depth.size
            mean=total/pixels
            std=float(np.sqrt(max(0.0,total_sq/pixels-mean**2)))
            result[key]={'min':[low],'max':[high],'mean':[mean],'std':[std],'count':[len(table)]}
            continue
        if key not in CAMERAS:
            result[key]=array_stats(table[key].to_pylist())
            continue
        hist=np.zeros((3,256),dtype=np.int64)
        for cell in table[key].to_pylist():
            a=np.asarray(decode_image(cell,record['root']))
            for channel in range(3):
                hist[channel]+=np.bincount(a[:,:,channel].ravel(),minlength=256)
        levels=np.arange(256,dtype=float)/255
        pixels=hist.sum(1)
        mean=(hist@levels)/pixels
        variance=(hist@(levels**2))/pixels-mean**2
        minimum=np.array([levels[np.flatnonzero(row)[0]] for row in hist])
        maximum=np.array([levels[np.flatnonzero(row)[-1]] for row in hist])
        result[key]={k:v.reshape(3,1,1).tolist() for k,v in
                     {'min':minimum,'max':maximum,'mean':mean,
                      'std':np.sqrt(np.maximum(0,variance))}.items()}
        result[key]['count']=[len(table)]
    return result


def aggregate_stats(episodes):
    result={}
    for key in episodes[0]:
        entries=[e[key] for e in episodes]
        weights=np.array([e['count'][0] for e in entries],dtype=float)
        means=np.array([e['mean'] for e in entries]);stds=np.array([e['std'] for e in entries])
        mean=np.average(means,axis=0,weights=weights)
        variance=np.average(stds**2+(means-mean)**2,axis=0,weights=weights)
        result[key]={'min':np.min([e['min'] for e in entries],axis=0).tolist(),
                     'max':np.max([e['max'] for e in entries],axis=0).tolist(),
                     'mean':mean.tolist(),'std':np.sqrt(np.maximum(variance,0)).tolist(),
                     'count':[int(weights.sum())]}
    return result


def action_weights(n, horizon):
    # LeRobot repeats the last valid action when the query runs past the episode end.
    counts=np.minimum(np.arange(n)+1,horizon).astype(np.int64)
    counts[-1]+=n*horizon-int(counts.sum())
    return counts


def export_split(records, destination, args, profile=PAIRED_RGBD):
    if not records:
        return None
    destination.mkdir(parents=True)
    columns = profile.columns
    features=copy.deepcopy({k:records[0]['info']['features'][k] for k in columns})
    fps=records[0]['info']['fps']
    for feature in features.values():
        feature['fps']=fps
    if args.hint_layout=='reference_panel':
        features[CAMERAS[0]]['shape'][1]*=2
    metadata=[];stats=[];manifest=[];offset=0
    train_states=[];train_actions=[];train_weights=[]
    for episode_idx,record in enumerate(records):
        LOG.info('%s %d/%d %s',destination.name,episode_idx+1,len(records),record['relative'])
        if record['info']['fps']!=fps:
            raise ValueError('Mixed source frame rates are unsupported')
        for key in columns:
            if record['info']['features'][key]['shape'] != records[0]['info']['features'][key]['shape']:
                raise ValueError(f'Mixed shapes: {key}')
        source=pq.read_table(record['parquet'],columns=columns)
        n=len(source)
        start,end=record['provenance']['source_frame_range']
        if n==0 or n!=end-start or n!=record['info']['total_frames']:
            raise ValueError(f'Invalid source length: {record["root"]}')
        table=source
        task_id = profile.phases.index(record['phase'])
        for key,values in {'episode_index':np.full(n,episode_idx),'frame_index':np.arange(n),
                           'index':np.arange(offset,offset+n),'timestamp':np.arange(n)/fps,
                           'task_index':np.full(n,task_id)}.items():
            table=replace(table,key,values)
        table=replace(table,CAMERAS[0],image_cells(source,record,args))
        # Preserve the other selected camera streams byte-for-byte.
        for key in profile.cameras[1:]:
            cells=table[key].to_pylist()
            for cell in cells:
                cell['bytes']=cell_bytes(cell,record['root'])
                cell['path']=None
            table=replace(table,key,cells)
        if profile.include_realsense:
            depth_cells=table[DEPTH_FEATURE].to_pylist()
            for cell in depth_cells:
                cell['bytes']=cell_bytes(cell,record['root'])
                cell['path']=None
                decode_depth(cell,record['root'])  # Validate PNG16 without changing its bytes.
            table=replace(table,DEPTH_FEATURE,depth_cells)
        table=table.replace_schema_metadata(hf_metadata(features))
        chunk,file=divmod(episode_idx,1000)
        data_path=f'data/chunk-{chunk:03d}/file-{file:03d}.parquet'
        path=destination/data_path;path.parent.mkdir(parents=True,exist_ok=True)
        pq.write_table(table,path,compression='snappy',row_group_size=min(n,128))
        observed=pq.read_table(path)
        for key in ['action','observation.state','observation.velocity','observation.effort','base_action',
                    'recording.elapsed_time','recording.segment_index']:
            if not observed[key].equals(source[key]):
                raise ValueError(f'Robot data changed: {key}')
        stat=episode_stats(observed,record);stats.append(stat)
        row={'episode_index':episode_idx,'tasks':[profile.tasks[task_id]],
             'length':n,'data/chunk_index':chunk,'data/file_index':file,
             'dataset_from_index':offset,'dataset_to_index':offset+n,
             'meta/episodes/chunk_index':0,'meta/episodes/file_index':0}
        row.update({f'stats/{key}/{name}':value for key,entry in stat.items() for name,value in entry.items()})
        metadata.append(row)
        manifest.append({'episode_index':episode_idx,'source':record['relative'],'group':record['group'],
                         'phase':record['phase'],'source_frame_range':[start,end],'length':n,
                         'target':record['annotation']['target'],
                         'hint':record['annotation'].get('bbox_xyxy',record['annotation'].get('point_xy')),
                         'data_path':data_path,'sha256':sha256(path)})
        if profile.include_realsense:
            manifest[-1]['realsense'] = record.get('realsense')
        train_states.append(np.asarray(source['observation.state'].to_pylist()))
        train_actions.append(np.asarray(source['action'].to_pylist()))
        train_weights.append(action_weights(n,args.horizon))
        offset+=n
    episode_file=destination/'meta/episodes/chunk-000/file-000.parquet'
    episode_file.parent.mkdir(parents=True,exist_ok=True)
    pq.write_table(pa.Table.from_pylist(metadata),episode_file,compression='snappy')
    pd.DataFrame({'task_index':range(len(profile.tasks))},index=pd.Index(profile.tasks)).to_parquet(destination/'meta/tasks.parquet')
    write_json(destination/'meta/info.json',{'codebase_version':'v3.0','robot_type':'mobile_aloha',
        'total_episodes':len(records),'total_frames':offset,'total_tasks':len(profile.tasks),'chunks_size':1000,
        'data_files_size_in_mb':100,'video_files_size_in_mb':200,'fps':fps,
        'splits':{'train':f'0:{len(records)}'},
        'data_path':'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet',
        'video_path':None,'features':features})
    write_json(destination/'meta/stats.json',aggregate_stats(stats))
    write_json(destination/'meta/source_manifest.json',manifest)
    if profile.include_realsense:
        write_json(destination/'meta/realsense.json',{
            'description':'RealSense capture metadata keyed by processed source episode.',
            'sources':{row['source']:row.get('realsense') for row in manifest if row.get('realsense') is not None},
            'depth_feature':DEPTH_FEATURE,
            'depth_encoding':features[DEPTH_FEATURE].get('encoding','png16'),
            'depth_dtype':features[DEPTH_FEATURE].get('source_dtype','uint16'),
        })
    return {'states':np.concatenate(train_states),'actions':np.concatenate(train_actions),
            'weights':np.concatenate(train_weights),'manifest':manifest,'frames':offset}


def normalization(training, horizon):
    result={}
    for field,columns in [('arm.position',JOINTS),('effector.position',GRIPPERS)]:
        result['observation.state.'+field]=array_stats(training['states'][:,columns])
        result['action.'+field]=array_stats(training['actions'][:,columns],training['weights'])
    return {'norm_stats':result,'count':len(training['states']),
            'action_vector_count':int(training['weights'].sum()),'horizon':horizon,
            'action_representation':'absolute recorded 12 joints + 2 absolute grippers; subtract_state=false',
            'method':'train only; exact population mean/std and weighted quantiles of all action chunks, including episode-end padding'}


def write_training_configs(output, final_root, args, profile=PAIRED_RGBD):
    config_root=final_root/'configs/robot_configs'
    norm=final_root/'assets/norm_stats'/f'{profile.name}.json'
    def origins(key,indices):
        return [{key:{'start':lo,'end':hi}} for lo,hi in indices]
    arms=[(0,6),(7,13)];grippers=[(6,7),(13,14)]
    robot={'states':[{f'observation.state.{name}':{'origin_keys':origins('observation.state',ranges)}}
                     for name,ranges in [('arm.position',arms),('effector.position',grippers)]],
           'actions':[{f'action.{name}':{'origin_keys':origins('action',ranges),'subtract_state':False}}
                      for name,ranges in [('arm.position',arms),('effector.position',grippers)]],
           'images':[{f'observation.images.{name}':{'origin_keys':key}}
                     for name,key in zip(profile.camera_names,profile.cameras)],
           'norm_stats':str(norm)}
    robot_path=output/'configs/robot_configs'/f'{profile.name}.yaml';robot_path.parent.mkdir(parents=True,exist_ok=True)
    robot_path.write_text(yaml.safe_dump(robot,sort_keys=False))
    config=yaml.safe_load(TRAIN_TEMPLATE.read_text())
    config['data'].update(data_name=profile.name,train_path=str(final_root/'train'),robot_config_root=str(config_root),
                          norm_stats_file=str(norm),cameras=profile.camera_names,image_augment=False,prompt_type='global')
    config['train'].update(output_dir=f'outputs/{profile.name}_sft',chunk_size=args.horizon)
    # Keep the pretrained 55D layout; active slots are arms 0..11 and grippers 28,29.
    (output/'configs/train.yaml').write_text(yaml.safe_dump(config,sort_keys=False))


def validate_export(output, profile=PAIRED_RGBD):
    counts={};groups={}
    expected=read_json(output/'original_episode_ids.json')
    for split in ['train','val']:
        root=output/split
        if not root.exists():
            assert not expected[split], f'Missing {split} dataset'
            continue
        info=read_json(root/'meta/info.json')
        episodes=pq.read_table(root/'meta/episodes/chunk-000/file-000.parquet').to_pylist()
        tasks=pd.read_parquet(root/'meta/tasks.parquet')
        assert tasks.index.tolist()==list(profile.tasks) and tasks['task_index'].tolist()==list(range(len(profile.tasks)))
        assert info['codebase_version']=='v3.0' and info['total_tasks']==len(profile.tasks)
        offset=0
        for i,episode in enumerate(episodes):
            path=root/info['data_path'].format(chunk_index=episode['data/chunk_index'],file_index=episode['data/file_index'])
            table=pq.read_table(path);n=len(table)
            assert set(table.column_names)==set(info['features'])==set(profile.columns)
            assert table.schema.metadata[b'huggingface']
            assert episode['episode_index']==i and episode['length']==n
            assert episode['dataset_from_index']==offset and episode['dataset_to_index']==offset+n
            assert table['index'].to_pylist()==list(range(offset,offset+n))
            assert table['frame_index'].to_pylist()==list(range(n))
            assert set(table['episode_index'].to_pylist())=={i}
            assert np.allclose(table['timestamp'].to_numpy(),np.arange(n)/info['fps'])
            task_id=table['task_index'][0].as_py()
            assert set(table['task_index'].to_pylist())=={task_id} and episode['tasks']==[tasks.index[task_id]]
            for cam in profile.cameras:
                for idx in {0,n//2,n-1}:
                    cell=table[cam][idx].as_py()
                    assert cell['bytes'] and cell['path'] is None
                    with Image.open(io.BytesIO(cell['bytes'])) as im:
                        assert [im.height,im.width,3]==info['features'][cam]['shape']
            if profile.include_realsense:
                depth_meta=info['features'][DEPTH_FEATURE]
                assert depth_meta['dtype']=='depth' and depth_meta.get('encoding')=='png16'
                assert depth_meta.get('source_dtype')=='uint16'
                for idx in {0,n//2,n-1}:
                    cell=table[DEPTH_FEATURE][idx].as_py()
                    assert cell['bytes'] and cell['path'] is None
                    depth=decode_depth(cell,root)
                    assert list(depth.shape)==depth_meta['shape']
                    assert depth.dtype==np.uint16
            offset+=n
        assert offset==info['total_frames'] and len(episodes)==info['total_episodes']
        assert all(s['count']==[offset] for s in read_json(root/'meta/stats.json').values())
        manifest=read_json(root/'meta/source_manifest.json')
        assert [row['source'] for row in manifest]==expected[split]
        assert len(manifest)==len(episodes)
        groups[split]={row['group'] for row in manifest}
        counts[split]={'episodes':len(episodes),'frames':offset,'original_recordings':len(groups[split])}
    assert not groups.get('train',set()) & groups.get('val',set())
    norm=read_json(output/'assets/norm_stats'/f'{profile.name}.json')
    assert norm['count']==counts['train']['frames']
    assert norm['action_vector_count']==norm['count']*norm['horizon']
    for key,stat in norm['norm_stats'].items():
        assert len(stat['mean'])==(12 if 'arm.position' in key else 2)
        assert np.isfinite(stat['mean']).all() and np.isfinite(stat['std']).all()
    return {'passed':True,'splits':counts,'group_leakage':False,'absolute_robot_values_preserved':True,
            'format':'LeRobot v3.0 RGB-D' if profile.include_realsense else 'LeRobot v3.0 three-camera RGB',
            'validation':'episode pointers, indices, timestamps, tasks, selected camera shapes at start/middle/end'
                         + (' and uint16 PNG16 depth decode' if profile.include_realsense else '')}


def check_paths(source, output):
    if not source.is_dir():
        raise ValueError(f'Input directory does not exist: {source}')
    protected = source
    if source.name in ('pickup', 'release') and (source.parent.name == 'processed_data'
            or (source.parent/'.pipeline.lock').exists() or (source.parent/'release').is_dir()):
        protected = source.parent
    if output.is_relative_to(protected) or protected.is_relative_to(output):
        raise ValueError('Training output must be separate from processed_data, with neither inside the other')


def export(args, profile=PAIRED_RGBD, *, plan=None):
    source=args.input.resolve();output=args.output.resolve()
    check_paths(source, output)
    if not 0<=args.val_ratio<1 or args.horizon<1:
        raise ValueError('Invalid val ratio or action horizon')
    if args.hint_layout=='native' and args.pickup_box_mode!='persistent':
        LOG.warning('Native layout: only the first %d pickup frame(s) show the box; later samples have no reference image',
                    getattr(args, 'box_frames', 1))
    output.parent.mkdir(parents=True,exist_ok=True)
    with (output.parent/(output.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        input_report = None
        if plan is None:
            records=discover(source, profile)
            splits=split_groups(records,args.val_ratio,args.seed)
        else:
            records, splits, input_report = plan(args, profile)
        settings={key:getattr(args,key) for key in ['val_ratio','seed','horizon','hint_layout','pickup_box_mode','release_point_mode']}
        settings['training_root']=str(args.training_root.resolve() if args.training_root else output)
        if profile != PAIRED_RGBD:
            settings.update(profile=profile.name, phases=profile.phases, tasks=profile.tasks,
                            cameras=profile.cameras, box_frames=args.box_frames)
        signatures=[]
        for record in records:
            signatures.append({'source':record['relative'],'parquet':sha256(record['parquet']),
                               'annotation':sha256(record['root']/'annotation.json'),
                               'provenance':sha256(record['root']/'provenance.json'),
                               'info':sha256(record['root']/'raw/meta/info.json')})
            if 'external_images_sha256' in record:
                signatures[-1]['external_images_sha256'] = record['external_images_sha256']
        identity={'version':VERSION,'settings':settings,'sources':signatures,
                  'template_sha256':sha256(TRAIN_TEMPLATE)}
        digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        marker=output/'export_manifest.json'
        if output.exists() and not marker.exists():
            raise ValueError(f'Refusing to replace an unmanaged output directory: {output}')
        previous = read_json(marker) if marker.exists() else None
        if previous is not None and previous.get('settings',{}).get('profile', NAME) != profile.name:
            raise ValueError(f'Refusing to replace a different export profile: {output}; choose a new output')
        if previous is not None and previous['fingerprint']==digest and not args.overwrite:
            report=validate_export(output, profile)
            for split in ['train','val']:
                manifest=output/split/'meta/source_manifest.json'
                if manifest.exists():
                    for row in read_json(manifest):
                        if sha256(output/split/row['data_path'])!=row['sha256']:
                            raise ValueError('Output file changed; rebuild with --overwrite')
            if input_report is not None:
                # Rejections can change even when all exported source bytes are unchanged.
                with tempfile.TemporaryDirectory(dir=output) as tmp:
                    path = Path(tmp)/'preflight_report.json'
                    write_json(path, input_report)
                    path.replace(output/path.name)
            LOG.info('Unchanged inputs/settings; validated existing output: %s',output)
            return report
        stage=Path(tempfile.mkdtemp(prefix=output.name+'.building-',dir=output.parent))
        try:
            if input_report is not None:
                write_json(stage/'preflight_report.json', input_report)
            training=export_split(splits['train'],stage/'train',args,profile)
            export_split(splits['val'],stage/'val',args,profile)
            write_json(stage/'assets/norm_stats'/f'{profile.name}.json',normalization(training,args.horizon))
            write_training_configs(stage,Path(settings['training_root']),args,profile)
            write_json(stage/'original_episode_ids.json',{part:[r['relative'] for r in rows] for part,rows in splits.items()})
            write_json(stage/'export_manifest.json',{'fingerprint':digest,**identity,
                'tasks':profile.tasks,
                'included_source_features':profile.cameras+([DEPTH_FEATURE] if profile.include_realsense else []),
                'omitted_source_features':['RealSense recording frame/time fields']
                                         + ([] if profile.include_realsense else [CAMERAS[-1],DEPTH_FEATURE]),
                'action_representation':'absolute; no subtraction, differencing, clipping or normalization on disk',
                'image_layout':('left: fixed annotated episode first frame; right: current head frame'
                                if args.hint_layout=='reference_panel' else 'original head view with configured overlays'),
                'training_preview_frames_added':0})
            report=validate_export(stage, profile)
            write_json(stage/'validation.json',report)
            # Replace only an output produced by this exporter; retain the previous export as a backup.
            if output.exists():
                backup=output.with_name(output.name+'.previous')
                if backup.exists():
                    if not (backup/'export_manifest.json').exists():
                        raise ValueError(f'Unmanaged backup directory: {backup}')
                    shutil.rmtree(backup)
                output.rename(backup)
                try:
                    stage.rename(output)
                except BaseException:
                    backup.rename(output)
                    raise
            else:
                stage.rename(output)
            LOG.info('Export ready: %s; %s',output,report['splits'])
            return report
        finally:
            if stage.exists():
                shutil.rmtree(stage)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=BASE/'processed_data')
    p.add_argument('--output',type=Path,default=BASE/'training_data/pickup_release_rgbd_v1')
    p.add_argument('--val-ratio',type=float,default=.1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--horizon',type=int,default=50)
    p.add_argument('--hint-layout',choices=['reference_panel','native'],default='reference_panel')
    p.add_argument('--pickup-box-mode',choices=['first_frame','persistent'],default='first_frame')
    p.add_argument('--release-point-mode',choices=['first_frame','persistent'],default='persistent')
    p.add_argument('--training-root',type=Path,help='Final deployed dataset root for generated YAML paths; defaults to local output')
    p.add_argument('--overwrite',action='store_true',help='Rebuild even if source fingerprints match')
    return p


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    export(parser().parse_args())
