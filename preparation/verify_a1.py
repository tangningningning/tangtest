"""以冻结 A1 轨迹和道路网络进行全窗质量核验。"""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from preparation.prepare_run_inputs import load_inputs, verify_sources
from core.system_configuration import file_hash


def segment_distance(x, y, segment):
    x0,y0,dx,dy,length2=segment
    fraction=min(1.,max(0.,((x-x0)*dx+(y-y0)*dy)/length2))
    return math.hypot(x-x0-fraction*dx,y-y0-fraction*dy)


def audit(root):
    inputs=load_inputs(root,'config/project_config.json')
    topology=inputs['kwargs']['topology']
    shift_x, shift_y = topology.sumo_shift_xy_m
    scenario=inputs['root']/'data'/'sumo'/inputs['kwargs']['scenario_name']
    net=scenario/'network'/'scenario_A.net.xml'
    sources={'network':net,'vehicle_events':inputs['trajectory'].parent.parent/'statistics'/'vehicle_events.csv'}
    hashes={key:file_hash(path) for key,path in sources.items()}
    lanes={}
    for edge in ElementTree.parse(net).getroot().findall('edge'):
        for lane in edge.findall('lane'):
            pts=[tuple(map(float,p.split(',')[:2])) for p in lane.get('shape').split()]
            segments=[(a,b,c-a,d-b,(c-a)**2+(d-b)**2) for (a,b),(c,d) in zip(pts,pts[1:]) if (a,b)!=(c,d)]
            lanes[lane.get('id')]=(edge.get('id'),float(lane.get('length')),segments)

    events=Counter()
    event_times={}
    with sources['vehicle_events'].open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            kind=row['event_type']
            events[kind]+=1
            if kind in ('departed','arrived'):
                event_times[(kind,row['vehicle_id'])]=float(row['time'])

    bounds=topology.bounds_xy_m
    rsus=[(*n.position_xy_m,n.communication_radius_m**2) for n in topology.rsus]
    previous={}
    stopped={}
    first_last={}
    speed=[]
    accel=[]
    count=[]
    by_hour=[]
    coverage=Counter()
    errors=Counter()
    runs=Counter()
    peak_lane_distance=0.
    start=inputs['metadata']['observation_time_start_s']
    end=inputs['metadata']['observation_time_end_s']
    expected_times=iter(range(start,end+1))

    def finish(vehicle):
        length=stopped.pop(vehicle,0)
        if length:
            runs[length]+=1

    with inputs['trajectory'].open(encoding='utf-8-sig',newline='') as trace, inputs['vehicle_count'].open(encoding='utf-8-sig',newline='') as count_stream:
        reader=csv.DictReader(trace)
        for count_row in csv.DictReader(count_stream):
            t=int(count_row['time'])
            if t<start or t>end:
                continue
            if next(expected_times,None)!=t:
                raise ValueError(f'Frozen A1 timestamp discontinuity: {t}')
            n=int(count_row['active_vehicle_count'])
            count.append(n)
            hour=(t-start)//3600
            if hour==len(by_hour):
                by_hour.append(Counter())
            now={}
            for _ in range(n):
                row=next(reader)
                vehicle=row['vehicle_id']
                if int(row['time'])!=t or not vehicle or vehicle in now:
                    raise ValueError(f'Inconsistent A1 row: {t}/{vehicle}')
                x,y,mx,my,v=(float(row[k]) for k in ('x','y','x_model2','y_model2','speed'))
                if not all(map(math.isfinite,(x,y,mx,my,v))) or v<0:
                    raise ValueError(f'Nonfinite A1 position or speed: {t}/{vehicle}')
                now[vehicle]=v
                if vehicle in previous:
                    accel.append(v-previous[vehicle])
                elif vehicle in first_last:
                    errors['vehicle_reappearance_after_gap']+=1
                first,last=first_last.get(vehicle,(t,t))
                first_last[vehicle]=(first,t)
                speed.append(v)
                if v<0.1:
                    by_hour[hour]['stopped_rows']+=1
                    stopped[vehicle]=stopped.get(vehicle,0)+1
                else:
                    finish(vehicle)
                errors['out_of_model_bounds']+=not(bounds[0][0]<=mx<=bounds[1][0] and bounds[0][1]<=my<=bounds[1][1])
                errors['coordinate_translation_mismatch']+=max(abs(mx-x-shift_x),abs(my-y-shift_y))>2e-6
                lane=lanes.get(row['lane_id'])
                if lane is None or lane[0]!=row['edge_id'] or not lane[2]:
                    errors['invalid_lane_or_edge']+=1
                else:
                    peak_lane_distance=max(peak_lane_distance,min(segment_distance(x,y,seg) for seg in lane[2]))
                    errors['lane_position_out_of_range']+=not(-1e-6<=float(row['lane_position'])<=lane[1]+0.05)
                reachable=sum((mx-rx)**2+(my-ry)**2<=rr for rx,ry,rr in rsus)
                coverage[reachable]+=1
                by_hour[hour]['uncovered_rows']+=reachable==0
            for vehicle in previous.keys()-now.keys():
                finish(vehicle)
            by_hour[hour]['slots']+=1
            by_hour[hour]['vehicle_rows']+=n
            by_hour[hour]['appearance']+=len(now.keys()-previous.keys()) if t>start else 0
            by_hour[hour]['disappearance']+=len(previous.keys()-now.keys())
            previous=now
        if next(expected_times,None) is not None or next(reader,None) is not None:
            raise ValueError('A1 trajectory and count stream length mismatch')
    for vehicle in tuple(stopped):
        finish(vehicle)
    for vehicle,(first,last) in first_last.items():
        depart=event_times.get(('departed',vehicle))
        arrive=event_times.get(('arrived',vehicle))
        errors['missing_departure']+=depart is None
        errors['missing_interior_arrival']+=last<end and arrive is None
        errors['departure_alignment_gt_1s']+=first>start and depart is not None and not -1e-6<=first-depart<=1.000001
        errors['arrival_alignment_gt_1s']+=last<end and arrive is not None and not -1e-6<=arrive-last<=1.000001

    verify_sources(inputs)
    if any(file_hash(path)!=hashes[key] for key,path in sources.items()):
        raise ValueError('A1 audit source changed during the read')
    def spread(values):
        return dict(zip(('min','p01','p50','p95','p99','max'),map(float,np.quantile(values,[0,.01,.5,.95,.99,1]))))
    return dict(schema_version=1,status='read_only_quality_audit',source_time_s=[start,end],
        formal_10h_ready_in_source_config=inputs['metadata'].get('formal_10h_ready_in_source_config'),
        dataset_id=inputs['manifest']['dataset_id'],split_manifest_sha256=file_hash(inputs['manifest_path']),
        source_sha256=inputs['manifest']['source_files_sha256']|hashes,slots=len(count),active=spread(count),
        vehicle_rows=len(speed),unique_vehicles=len(first_last),speed_m_per_s=spread(speed),speed_mean_m_per_s=float(np.mean(speed)),
        acceleration_m_per_s2_from_1s_speed_differences=spread(accel),continuous_pairs=len(accel),event_counts=events,
        boundary_first_active=sum(first==start for first,_ in first_last.values()),
        boundary_last_active=sum(last==end for _,last in first_last.values()),road_match_max_centerline_residual_m=peak_lane_distance,
        anomalies=errors,coverage_multiplicity=dict(sorted(coverage.items())),
        stopped_samples=sum(size*n for size,n in runs.items()),longest_consecutive_stop_samples=max(runs,default=0),
        stop_runs_at_least_61_samples=sum(n for size,n in runs.items() if size>=61),
        hourly=[dict(c,hour=i+1) for i,c in enumerate(by_hour)])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv)
    payload=json.dumps(audit(Path(__file__).resolve().parents[1]),ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.output is not None:
        with args.output.open('x',encoding='utf-8',newline='\n') as stream:
            stream.write(payload)
    print(payload,end='')
    return 0
