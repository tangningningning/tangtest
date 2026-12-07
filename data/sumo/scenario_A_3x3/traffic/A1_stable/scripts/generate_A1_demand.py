from __future__ import annotations
import argparse, csv, hashlib, json, math, os, random, shutil, statistics, subprocess, sys, tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT = Path(__file__).resolve()
A1 = SCRIPT.parents[1]
SCENARIO = A1.parents[1]
ROOT = SCENARIO.parents[2]
CFG_PATH = A1 / 'config' / 'A1_traffic_config.json'
SUMOCFG = A1 / 'config' / 'A1.sumocfg'
ROUTES = A1 / 'routes'
PREVIEW = A1 / 'preview'
FORMAL_OUT = A1 / 'formal_10h'
DIAGNOSTIC_OUT = A1 / 'diagnostics' / 'A1_0p309093_full_trace'
FORMAL_WARMUP_S = 600
FORMAL_OBSERVATION_S = 36000
FORMAL_TOTAL_S = FORMAL_WARMUP_S + FORMAL_OBSERVATION_S
FORMAL_STEP_LENGTH_S = 1.0
DIAGNOSTIC_RATE_TOTAL = 0.309093164492791
DIAGNOSTIC_RATE_PER_ENTRY = DIAGNOSTIC_RATE_TOTAL / 12
DIAGNOSTIC_WARMUP_S = 600
DIAGNOSTIC_OBSERVATION_S = 1800
DIAGNOSTIC_TOTAL_S = DIAGNOSTIC_WARMUP_S + DIAGNOSTIC_OBSERVATION_S
DIAGNOSTIC_STEP_LENGTH_S = 1.0
DIAGNOSTIC_SUMO_SEED = 23423
FORMAL_TRACE_FIELDS = ['time','vehicle_id','pos_x_sumo','pos_y_sumo','pos_x_model2',
                       'pos_y_model2','speed','edge_id','lane_id']


def mean(xs): return sum(xs) / len(xs) if xs else 0.0
def percentile(xs, p):
    if not xs: return 0.0
    s = sorted(xs); x = (len(s)-1)*p; lo = int(x); hi = min(lo+1, len(s)-1)
    return s[lo] + (s[hi]-s[lo])*(x-lo)
def summary(xs):
    m = mean(xs); sd = statistics.pstdev(xs) if len(xs)>1 else 0.0
    return {'mean':m,'min':min(xs) if xs else 0,'max':max(xs) if xs else 0,
            'std':sd,'cv':sd/m if m else 0,'p05':percentile(xs,.05),
            'p50':percentile(xs,.50),'p95':percentile(xs,.95)}
def rate_metadata(rate, duration, generated, inserted):
    return {'total_arrival_rate_veh_per_s':rate,'total_arrival_rate_veh_per_min':rate*60,
      'total_arrival_rate_veh_per_h':rate*3600,'per_inlet_arrival_rate_veh_per_s':rate/12,
      'per_inlet_arrival_rate_veh_per_min':rate*60/12,'per_inlet_arrival_rate_veh_per_h':rate*3600/12,
      'expected_generated_vehicle_count':rate*duration,
      'realized_generated_rate_veh_per_s':generated/duration,
      'realized_inserted_rate_veh_per_s':inserted/duration}
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def xml_write(root, path):
    ET.indent(root, space='  ')
    ET.ElementTree(root).write(path, encoding='UTF-8', xml_declaration=True)
def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def load_tools():
    home=os.environ.get('SUMO_HOME')
    if not home: raise RuntimeError('SUMO_HOME is not set; activate adaptive_cache_mec and configure SUMO_HOME')
    tools=Path(home)/'tools'; sys.path.insert(0,str(tools))
    import sumolib, traci
    bindir=Path(home)/'bin'; exe='.exe' if os.name=='nt' else ''
    sumo=bindir/('sumo'+exe); duarouter=bindir/('duarouter'+exe)
    if not sumo.exists() or not duarouter.exists(): raise FileNotFoundError(f'SUMO binaries missing under {bindir}')
    def version(binary):
        p=subprocess.run([str(binary),'--version'],capture_output=True,text=True,check=True)
        return (p.stdout+p.stderr).strip().splitlines()[0]
    return sumolib,traci,sumo,duarouter,version(sumo),version(duarouter)

def vtype_xml(cfg):
    v=cfg['vehicle_type']; attrs={'id':v['id'],'vClass':v['vClass'],'carFollowModel':v['carFollowModel'],
      'laneChangeModel':v['laneChangeModel'],'length':str(v['length_m']),'width':str(v['width_m']),
      'height':str(v['height_m']),'minGap':str(v['minGap_m']),'accel':str(v['accel_m_per_s2']),
      'decel':str(v['decel_m_per_s2']),'emergencyDecel':str(v['emergencyDecel_m_per_s2']),
      'sigma':str(v['sigma']),'tau':str(v['tau_s']),'maxSpeed':str(v['maxSpeed_m_per_s']),
      'speedDev':str(v['speedDev'])}
    return ET.Element('vType',attrs)

def run_duarouter(duarouter, netpath, trips_path, route_path):
    p=subprocess.run([str(duarouter),'-n',str(netpath),'-t',str(trips_path),'-o',str(route_path)],
                     capture_output=True,text=True)
    if p.returncode: raise RuntimeError(f'duarouter failed ({p.returncode}):\n{p.stderr[-5000:]}\n{p.stdout[-2000:]}')
    root=ET.parse(route_path).getroot(); result={}; failures=[]
    for veh in root.findall('vehicle'):
        route=veh.find('route')
        if route is None or not route.get('edges'):
            failures.append(veh.get('id')); continue
        result[veh.get('id')]=route.get('edges').split()
    return result, failures, p.stdout, p.stderr

def build_od_routes(duarouter, netpath, entries, exits, net, cfg, tmp):
    root=ET.Element('routes'); root.append(vtype_xml(cfg)); pair_ids={}; n=0
    for i,entry in enumerate(entries):
        for j,exit_edge in enumerate(exits):
            if i==j: continue
            vid=f'OD_{i:02d}_{j:02d}'; pair_ids[(entry,exit_edge)]=vid
            ET.SubElement(root,'trip',{'id':vid,'type':cfg['vehicle_type']['id'],'depart':'0',
                                      'from':entry,'to':exit_edge,'departLane':'best','departSpeed':'max'})
            n+=1
    trips=tmp/'od_preflight.trips.xml'; out=tmp/'od_preflight.rou.xml'; xml_write(root,trips)
    routes,failures,stdout,stderr=run_duarouter(duarouter,netpath,trips,out)
    if failures or len(routes)!=n:
        raise RuntimeError(f'OD preflight: expected {n} routes, got {len(routes)}, missing={failures[:20]}')
    lengths={e.getID():e.getLength() for e in net.getEdges(withInternal=True)}
    speeds={e.getID():e.getSpeed() for e in net.getEdges(withInternal=True)}
    detail={}
    for pair,vid in pair_ids.items():
        ids=routes[vid]
        unknown=[e for e in ids if e not in lengths]
        if unknown: raise RuntimeError(f'unknown edge(s) in route {vid}: {unknown}')
        dist=sum(lengths[e] for e in ids); sec=sum(lengths[e]/speeds[e] for e in ids)
        detail[pair]={'route_edges':ids,'route_length_m':dist,'freeflow_time_s':sec}
    return detail,n

def read_verified_od_summary(path):
    detail={}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            key=(row['entry_edge'],row['exit_edge'])
            detail[key]={'route_length_m':float(row['route_length_m']),
                         'freeflow_time_s':float(row['freeflow_route_time_s'])}
    if len(detail)!=132: raise RuntimeError(f'Expected the already-verified 132 OD rows in {path}, found {len(detail)}')
    return detail,len(detail)

def make_demand(cfg, entries, exits, rates, duration, seed, tmp, dest_order, route_output=None):
    root=ET.Element('routes'); root.append(vtype_xml(cfg)); meta={}; generated=Counter(); seq=Counter()
    for i,entry in enumerate(entries):
        rng=random.Random(seed+1009*i); depart=0.0; k=0
        while True:
            depart += rng.expovariate(rates[i])
            if depart>=duration: break
            dest=dest_order[i][k % len(dest_order[i])]; vid=f'A1_{i:02d}_{k:06d}'
            ET.SubElement(root,'trip',{'id':vid,'type':cfg['vehicle_type']['id'],'depart':f'{depart:.3f}',
                 'from':entry,'to':dest,'departLane':'best','departSpeed':'max'})
            meta[vid]={'entry':entry,'exit':dest,'depart':depart,'entry_i':i,'exit_i':exits.index(dest)}
            generated[i]+=1; seq[i]+=1; k+=1
    trips=tmp/'demand.trips.xml'; routed=tmp/'demand.rou.xml'
    vtype=root.find('vType'); trip_nodes=sorted(root.findall('trip'),key=lambda x:float(x.get('depart','0')))
    root[:]=([vtype] if vtype is not None else [])+trip_nodes
    xml_write(root,trips)
    routes,failures,stdout,stderr=run_duarouter(cfg['_duarouter'],cfg['_net_path'],trips,routed)
    if failures or len(routes)!=len(meta) or set(routes)!=set(meta):
        raise RuntimeError(f'demand routing failed: generated={len(meta)}, routed={len(routes)}, missing={failures[:20]}')
    shutil_copy(routed,route_output or (ROUTES/'A1_preview.rou.xml'))
    return meta,generated,routes,stdout,stderr

def shutil_copy(src,dst):
    import shutil; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(src,dst)

def positive_finite_rate(value, label):
    try: rate=float(value)
    except (TypeError,ValueError): raise RuntimeError(f'{label} is missing or is not numeric')
    if not math.isfinite(rate) or rate<=0:
        raise RuntimeError(f'{label} must be a finite positive value')
    return rate

def formal_preflight(cfg):
    """调用SUMO工具前验证全部人工批准记录与静态输入。"""
    blockers=[]
    if cfg.get('formal_10h_ready') is not True:
        blockers.append('formal_10h_ready is not true')
    approval=cfg.get('formal_10h_approval')
    if not isinstance(approval,dict) or approval.get('researcher_confirmed') is not True:
        blockers.append('formal_10h_approval.researcher_confirmed is not true')
    calibration=cfg.get('arrival_rate_calibration') or {}
    try:
        total_rate=positive_finite_rate(calibration.get('accepted_final_rate_veh_per_s'),
                                        'accepted_final_rate_veh_per_s')
    except RuntimeError as exc:
        blockers.append(str(exc))
        total_rate=None
    try:
        per_entry_rate=positive_finite_rate(calibration.get('accepted_final_per_inlet_rate_veh_per_s'),
                                            'accepted_final_per_inlet_rate_veh_per_s')
    except RuntimeError as exc:
        blockers.append(str(exc))
        per_entry_rate=None
    if total_rate is not None and per_entry_rate is not None:
        if not math.isclose(total_rate,12*per_entry_rate,rel_tol=1e-9,abs_tol=1e-12):
            blockers.append('accepted total rate does not equal 12 times the uniform per-entry rate')
        if not isinstance(approval,dict): approval={}
        try:
            approved_total=positive_finite_rate(approval.get('approved_total_arrival_rate_veh_per_s'),
                                                'formal approval total rate')
            approved_per_entry=positive_finite_rate(approval.get('approved_per_inlet_arrival_rate_veh_per_s'),
                                                    'formal approval per-entry rate')
            if not math.isclose(approved_total,total_rate,rel_tol=1e-9,abs_tol=1e-12):
                blockers.append('researcher-approved total rate does not match the accepted calibration rate')
            if not math.isclose(approved_per_entry,per_entry_rate,rel_tol=1e-9,abs_tol=1e-12):
                blockers.append('researcher-approved per-entry rate does not match the accepted calibration rate')
        except RuntimeError as exc:
            blockers.append(str(exc))

    netpath=(SCENARIO/'network'/'scenario_A.net.xml').resolve()
    edgpath=SCENARIO/'network'/'scenario_A.edg.xml'
    netcfgpath=SCENARIO/'config'/'network_config.json'
    rsupath=SCENARIO/'config'/'rsu_config.json'
    odpath=PREVIEW/'A1_od_summary.csv'
    required=[netpath,edgpath,netcfgpath,rsupath,SUMOCFG,odpath]
    for path in required:
        if not path.is_file(): blockers.append(f'required input is missing: {path}')
    if cfg.get('master_seed') is None:
        blockers.append('master_seed is missing')
    if not isinstance(cfg.get('vehicle_type'),dict):
        blockers.append('vehicle_type configuration is missing')
    if FORMAL_STEP_LENGTH_S!=1.0 or FORMAL_TOTAL_S!=36600 or FORMAL_WARMUP_S!=600 or FORMAL_OBSERVATION_S!=36000:
        blockers.append('formal exporter timing constants do not match 600 + 36000 steps at 1 second')
    try: configured_a1_step=float(cfg.get('step_length_s',-1))
    except (TypeError,ValueError): configured_a1_step=None
    if configured_a1_step!=FORMAL_STEP_LENGTH_S:
        blockers.append('A1 traffic configuration step_length_s is not 1 second')
    expected_trace_fields=['time','vehicle_id','pos_x_sumo','pos_y_sumo','pos_x_model2',
                           'pos_y_model2','speed','edge_id','lane_id']
    if FORMAL_TRACE_FIELDS!=expected_trace_fields:
        blockers.append('formal full-trajectory exporter field schema is incomplete or changed')
    if not A1.is_dir(): blockers.append(f'output parent directory is missing: {A1}')
    if FORMAL_OUT.exists():
        if not FORMAL_OUT.is_dir():
            blockers.append(f'formal output path is not a directory: {FORMAL_OUT}')
        elif any(FORMAL_OUT.iterdir()):
            blockers.append(f'formal output directory is not empty; refusing to overwrite: {FORMAL_OUT}')

    data={}
    if all(path.is_file() for path in (edgpath,netcfgpath,rsupath,odpath,SUMOCFG)):
        nc=json.loads(netcfgpath.read_text(encoding='utf-8-sig'))
        rc=json.loads(rsupath.read_text(encoding='utf-8-sig'))
        entries=nc.get('roads',{}).get('vehicle_entry_edges',[])
        if len(entries)!=12 or len(set(entries))!=12:
            blockers.append('network_config must define 12 unique vehicle entry edges')
        edge_nodes=ET.parse(edgpath).getroot().findall('edge')
        endpoint={(e.get('from'),e.get('to')):e.get('id') for e in edge_nodes}
        edge_by_id={e.get('id'):e.attrib for e in edge_nodes}
        exits=[]
        for entry in entries:
            attrs=edge_by_id.get(entry)
            if attrs is None:
                blockers.append(f'entry edge is missing from scenario_A.edg.xml: {entry}')
                continue
            reverse=endpoint.get((attrs['to'],attrs['from']))
            if not reverse:
                blockers.append(f'no reverse directed exit edge exists for {entry}')
            exits.append(reverse)
        if len(exits)==12 and all(exits):
            od=read_verified_od_summary(odpath)
            expected={(entry,exit_edge) for i,entry in enumerate(entries)
                      for j,exit_edge in enumerate(exits) if i!=j}
            if set(od[0])!=expected:
                blockers.append('saved OD summary does not match the 132 allowed entry/exit pairs')
            data.update({'entries':entries,'exits':exits,'od':od[0]})
        else:
            data.update({'entries':entries,'exits':exits,'od':{}})
        shift=rc.get('sumo_to_model2_coordinate_shift_xy_m')
        if shift!=[3.5,3.5]:
            blockers.append('RSU coordinate shift is not the required [3.5, 3.5] meters')
        config_net=cfg.get('network_file')
        resolved=(A1/'config'/config_net).resolve() if config_net and not Path(config_net).is_absolute() else Path(config_net).resolve() if config_net else None
        if resolved!=netpath:
            blockers.append('A1 configuration does not resolve to the formal scenario_A.net.xml')
        time_node=ET.parse(SUMOCFG).getroot().find('./time')
        step_node=time_node.find('step-length') if time_node is not None else None
        configured_step=float(step_node.get('value')) if step_node is not None else None
        if configured_step!=FORMAL_STEP_LENGTH_S:
            blockers.append('A1.sumocfg step-length is not 1 second')
        data.update({'network_cfg':nc,'rsu_cfg':rc,'sumocfg_step_s':configured_step,
                     'network_path':netpath,'edge_path':edgpath,'network_config_path':netcfgpath,
                     'rsu_config_path':rsupath,'od_path':odpath})
    if blockers:
        raise RuntimeError('Formal A1 startup blocked:\n- '+'\n- '.join(blockers))
    data.update({'total_rate':total_rate,'per_entry_rate':per_entry_rate,
                 'rates':[per_entry_rate]*12,'approval':approval})
    return data

def write_formal_event(writer, event_time, event_type, vehicle_id, meta, phase, detail=''):
    vehicle=meta.get(vehicle_id,{})
    writer.writerow({'event_time_s':event_time,'event_type':event_type,'vehicle_id':vehicle_id,
        'phase':phase,'entry_edge':vehicle.get('entry',''),'exit_edge':vehicle.get('exit',''),
        'detail':detail})

def tripinfo_metrics(path):
    durations=[]; distances=[]; waiting=[]; count=0
    if path.exists():
        for _,node in ET.iterparse(path,events=('end',)):
            if node.tag=='tripinfo':
                count+=1
                durations.append(float(node.get('duration','0')))
                distances.append(float(node.get('routeLength','0')))
                waiting.append(float(node.get('waitingTime','0')))
                node.clear()
    return {'tripinfo_records':count,'completed_trip_duration_s':summary(durations),
            'completed_trip_distance_m':summary(distances),'completed_trip_waiting_s':summary(waiting)}

def run_formal_simulation(cfg,traci,sumo,netpath,routepath,stage,meta,entries,
                          coordinate_shift_xy_m):
    tripinfo_path=stage/'tripinfo.xml'
    seed=int(cfg['master_seed'])
    cmd=[str(sumo),'-c',str(SUMOCFG),'--net-file',str(netpath),'--route-files',str(routepath),
         '--begin','0','--end',str(FORMAL_TOTAL_S),'--step-length',str(FORMAL_STEP_LENGTH_S),
         '--seed',str(seed),'--tripinfo-output',str(tripinfo_path),'--no-step-log','--duration-log.disable']
    inserted=set(); arrived=set(); teleport_started=set(); entry_inserted=Counter(); entry_arrived=Counter()
    active_counts=[]; entered_counts=[]; arrived_counts=[]; queue_counts=[]; stopped_counts=[]
    trace_vehicle_ids=set(); trace_row_count=0; observation_rows=0
    event_fields=['event_time_s','event_type','vehicle_id','phase','entry_edge','exit_edge','detail']
    count_fields=(['time','observation_slot','active_vehicles','entered_vehicles','completed_vehicles',
                   'pending_insertion_vehicles','active_vehicles_on_entry_edges',
                   'stopped_vehicles','stopped_vehicles_on_entry_edges']+
                  [f'pending_entry_{i:02d}_vehicles' for i in range(len(entries))])
    inlet_set=set(entries); depart_order=sorted((float(info['depart']),vid) for vid,info in meta.items())
    next_depart=0; due_uninserted=set(); pending_by_entry=Counter()
    events_path=stage/'vehicle_events.csv'
    count_path=stage/'vehicle_count_per_second.csv'
    trace_path=stage/'vehicle_trajectories.csv'
    try:
        traci.start(cmd,stdout=subprocess.DEVNULL)
        sim=traci.simulation
        with events_path.open('w',newline='',encoding='utf-8-sig') as event_file, \
             count_path.open('w',newline='',encoding='utf-8-sig') as count_file, \
             trace_path.open('w',newline='',encoding='utf-8-sig') as trace_file:
            event_writer=csv.DictWriter(event_file,fieldnames=event_fields); event_writer.writeheader()
            count_writer=csv.DictWriter(count_file,fieldnames=count_fields); count_writer.writeheader()
            trace_writer=csv.DictWriter(trace_file,fieldnames=FORMAL_TRACE_FIELDS); trace_writer.writeheader()
            for step in range(1,FORMAL_TOTAL_S+1):
                traci.simulationStep()
                current=float(sim.getTime())
                if not math.isclose(current,step*FORMAL_STEP_LENGTH_S,rel_tol=0,abs_tol=1e-7):
                    raise RuntimeError(f'SUMO time-step mismatch at step {step}: simulation time={current}')
                t=int(round(current))
                phase='warmup' if t<=FORMAL_WARMUP_S else 'observation'
                while next_depart<len(depart_order) and depart_order[next_depart][0]<=current+1e-9:
                    due_id=depart_order[next_depart][1]
                    if due_id not in inserted:
                        due_uninserted.add(due_id)
                        pending_by_entry[meta[due_id]['entry_i']]+=1
                    next_depart+=1
                departed_ids=list(sim.getDepartedIDList())
                arrived_ids=list(sim.getArrivedIDList())
                teleport_ids=list(sim.getStartingTeleportIDList())
                for vid in departed_ids:
                    inserted.add(vid)
                    info=meta.get(vid,{})
                    if 'entry_i' in info: entry_inserted[info['entry_i']]+=1
                    if vid in due_uninserted:
                        due_uninserted.remove(vid)
                        pending_by_entry[info.get('entry_i',-1)]-=1
                    write_formal_event(event_writer,t,'entered_network',vid,meta,phase)
                for vid in arrived_ids:
                    arrived.add(vid)
                    info=meta.get(vid,{})
                    if 'entry_i' in info: entry_arrived[info['entry_i']]+=1
                    write_formal_event(event_writer,t,'arrived_at_destination',vid,meta,phase)
                for vid in teleport_ids:
                    teleport_started.add(vid)
                    write_formal_event(event_writer,t,'teleport_started',vid,meta,phase)

                vehicle_ids=sorted(traci.vehicle.getIDList())
                if t>FORMAL_WARMUP_S:
                    slot=t-FORMAL_WARMUP_S
                    if slot!=observation_rows+1:
                        raise RuntimeError(f'Non-contiguous formal observation slot: expected {observation_rows+1}, got {slot}')
                    stopped=0; active_entry=0; stopped_entry=0
                    for vid in vehicle_ids:
                        x,y=traci.vehicle.getPosition(vid)
                        speed=traci.vehicle.getSpeed(vid)
                        edge_id=traci.vehicle.getRoadID(vid)
                        lane_id=traci.vehicle.getLaneID(vid)
                        if speed<0.1: stopped+=1
                        if edge_id in inlet_set:
                            active_entry+=1
                            if speed<0.1: stopped_entry+=1
                        trace_writer.writerow({'time':t,'vehicle_id':vid,'pos_x_sumo':x,'pos_y_sumo':y,
                            'pos_x_model2':x+coordinate_shift_xy_m[0],
                            'pos_y_model2':y+coordinate_shift_xy_m[1],
                            'speed':speed,'edge_id':edge_id,'lane_id':lane_id})
                        trace_row_count+=1; trace_vehicle_ids.add(vid)
                    count_writer.writerow({'time':t,'observation_slot':slot,
                        'active_vehicles':len(vehicle_ids),'entered_vehicles':len(departed_ids),
                        'completed_vehicles':len(arrived_ids),'pending_insertion_vehicles':len(due_uninserted),
                        'active_vehicles_on_entry_edges':active_entry,'stopped_vehicles':stopped,
                        'stopped_vehicles_on_entry_edges':stopped_entry,
                        **{f'pending_entry_{i:02d}_vehicles':pending_by_entry[i] for i in range(len(entries))}})
                    active_counts.append(len(vehicle_ids)); entered_counts.append(len(departed_ids))
                    arrived_counts.append(len(arrived_ids)); queue_counts.append(len(due_uninserted))
                    stopped_counts.append(stopped); observation_rows+=1
            if observation_rows!=FORMAL_OBSERVATION_S:
                raise RuntimeError(f'Expected {FORMAL_OBSERVATION_S} observation slots, wrote {observation_rows}')
            pending_api=set(sim.getPendingVehicles())
            active_at_end=set(traci.vehicle.getIDList())
            not_inserted=set(meta)-inserted
            for vid in sorted(not_inserted):
                detail='SUMO reports pending insertion' if vid in pending_api else 'not inserted before simulation end'
                write_formal_event(event_writer,FORMAL_TOTAL_S,'not_inserted_at_end',vid,meta,'simulation_end',detail)
            for vid in sorted(active_at_end):
                write_formal_event(event_writer,FORMAL_TOTAL_S,'still_in_network_at_end',vid,meta,'simulation_end')
    finally:
        try: traci.close()
        except Exception: pass
    tripinfo=tripinfo_metrics(tripinfo_path)
    if tripinfo_path.exists(): tripinfo_path.unlink()
    expected_times=(FORMAL_WARMUP_S+1,FORMAL_TOTAL_S)
    result={'run_status':'completed','simulation_steps':FORMAL_TOTAL_S,
        'warmup_steps':FORMAL_WARMUP_S,'formal_observation_steps':observation_rows,
        'formal_observation_time_start_s':expected_times[0],
        'formal_observation_time_end_s':expected_times[1],
        'trajectory_rows':trace_row_count,'trajectory_vehicle_count':len(trace_vehicle_ids),
        'active_vehicle_count_per_second':summary(active_counts),
        'entered_vehicle_count_per_second':summary(entered_counts),
        'completed_vehicle_count_per_second':summary(arrived_counts),
        'pending_insertion_queue_per_second':summary(queue_counts),
        'stopped_vehicle_count_per_second':summary(stopped_counts),
        'generated_vehicles':len(meta),'entered_network_vehicles':len(inserted),
        'completed_vehicles':len(arrived),'not_inserted_at_end':len(not_inserted),
        'pending_insertion_queue_at_end':len(due_uninserted),
        'sumo_pending_vehicle_ids_at_end':len(pending_api),
        'active_vehicles_at_end':len(active_at_end),
        'unfinished_inserted_vehicles_at_end':len(inserted-arrived),
        'teleport_started_vehicle_count':len(teleport_started),
        'entry_counts':{entry:{'generated':sum(1 for v in meta.values() if v['entry']==entry),
            'inserted':entry_inserted[i],'completed':entry_arrived[i],
            'not_inserted':sum(1 for vid in not_inserted if meta[vid]['entry_i']==i)}
            for i,entry in enumerate(entries)},**tripinfo}
    return result

def run_formal_mode(cfg,formal,sumolib,traci,sumo,duarouter,sumo_version,duarouter_version):
    netpath=formal['network_path']; entries=formal['entries']; exits=formal['exits']; od=formal['od']
    seed=int(cfg['master_seed']); rates=formal['rates']; dest_order=[]
    for i in range(12):
        choices=[exits[j] for j in range(12) if j!=i]
        random.Random(seed+50000+i).shuffle(choices); dest_order.append(choices)
    stage=Path(tempfile.mkdtemp(prefix='A1_formal_stage_',dir=str(A1)))
    try:
        routepath=stage/'routes'/'A1_formal_10h.rou.xml'
        demand_tmp=stage/'demand_tmp'; demand_tmp.mkdir(parents=True,exist_ok=True)
        runtime_cfg=dict(cfg); runtime_cfg['_duarouter']=duarouter; runtime_cfg['_net_path']=netpath
        meta,generated,routes,_,_=make_demand(runtime_cfg,entries,exits,rates,FORMAL_TOTAL_S,
                                               seed,demand_tmp,dest_order,routepath)
        if len(routes)!=len(meta): raise RuntimeError('Formal demand route count differs from generated vehicle count')
        shutil.rmtree(demand_tmp)
        coordinate_shift=formal['rsu_cfg']['sumo_to_model2_coordinate_shift_xy_m']
        if coordinate_shift!=[3.5,3.5]: raise RuntimeError('Formal coordinate shift changed after preflight')
        result=run_formal_simulation(cfg,traci,sumo,netpath,routepath,stage,meta,entries,
            coordinate_shift)
        run_config={'sumo_version':sumo_version,'duarouter_version':duarouter_version,
            'python_version':sys.version,'traci_version':getattr(traci,'__version__','unknown'),
            'sumolib_version':getattr(sumolib,'__version__','unknown'),
            'random_seed':seed,'per_entry_seed_rule':'master_seed + 1009 * entry_index',
            'total_arrival_rate_veh_per_s':formal['total_rate'],
            'total_arrival_rate_veh_per_min':formal['total_rate']*60,
            'total_arrival_rate_veh_per_h':formal['total_rate']*3600,
            'per_entry_arrival_rates_veh_per_s':{entry:formal['per_entry_rate'] for entry in entries},
            'arrival_process':cfg.get('arrival_process'),
            'researcher_approval':formal['approval'],
            'network_file':str(netpath),'network_sha256':sha(netpath),
            'od_configuration':{'valid_pair_count':len(od),'summary_file':str(formal['od_path']),
                'summary_sha256':sha(formal['od_path']),
                'entry_exit_mapping':dict(zip(entries,exits)),
                'destination_cycle':cfg.get('od_destination_cycle',
                    'seed-shuffled valid exit list per inlet, repeated round-robin'),
                'route_file':'routes/A1_formal_10h.rou.xml',
                'route_file_sha256':sha(routepath)},
            'warmup_s':FORMAL_WARMUP_S,'observation_s':FORMAL_OBSERVATION_S,
            'total_simulation_s':FORMAL_TOTAL_S,'step_length_s':FORMAL_STEP_LENGTH_S,
            'sumo_begin_s':0,'observation_time_start_s':FORMAL_WARMUP_S+1,
            'observation_time_end_s':FORMAL_TOTAL_S,
            'vehicle_type':cfg['vehicle_type'],'coordinate_transform':{
                'pos_x_model2':'pos_x_sumo + 3.5','pos_y_model2':'pos_y_sumo + 3.5',
                'shift_xy_m':coordinate_shift},'trajectory_fields':FORMAL_TRACE_FIELDS,
            'output_files':['vehicle_trajectories.csv','vehicle_events.csv',
                'vehicle_count_per_second.csv','simulation_summary.json','formal_run_config.json',
                'routes/A1_formal_10h.rou.xml']}
        (stage/'simulation_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        (stage/'formal_run_config.json').write_text(json.dumps(run_config,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        if FORMAL_OUT.exists():
            if any(FORMAL_OUT.iterdir()): raise RuntimeError(f'Refusing to overwrite non-empty formal output: {FORMAL_OUT}')
            FORMAL_OUT.rmdir()
        os.replace(stage,FORMAL_OUT)
        print(json.dumps({'output_directory':str(FORMAL_OUT),'observation_steps':result['formal_observation_steps'],
            'trajectory_rows':result['trajectory_rows'],'active_vehicle_count_per_second':
                result['active_vehicle_count_per_second']},ensure_ascii=False,indent=2))
    finally:
        if stage.exists(): shutil.rmtree(stage,ignore_errors=True)

def simulate(cfg, traci, sumo, netpath, rsus, coverage_radius_m, coordinate_shift_xy_m,
             lane_length_km, entry_edges, meta, duration, warmup, route_detail):
    tmpdir=tempfile.TemporaryDirectory(prefix='A1_sumo_'); tripinfo=Path(tmpdir.name)/'tripinfo.xml'
    cmd=[str(sumo),'-c',str(SUMOCFG),'--end',str(duration),'--tripinfo-output',str(tripinfo),
         '--no-step-log','--duration-log.disable']
    inserted=set(); arrived=set(); teleported=set(); pending_end=[]; counts=[]; rows=[]; minute={}
    nearest_total=Counter(); reachable_hist=Counter(); entry_reach=defaultdict(list); inlet_set=set(entry_edges)
    entry_insert=Counter(); sample_for_entry={}; traces=[]; first_for_entry={}
    stopped_seconds=0
    try:
        traci.start(cmd,stdout=subprocess.DEVNULL); sim=traci.simulation
        for step in range(duration):
            traci.simulationStep(); t=int(round(sim.getTime()))
            for vid in sim.getDepartedIDList():
                inserted.add(vid); m=meta.get(vid)
                if m:
                    entry_insert[m['entry_i']]+=1
                    if m['entry_i'] not in first_for_entry: first_for_entry[m['entry_i']]=vid
            arrived.update(sim.getArrivedIDList())
            teleported.update(sim.getStartingTeleportIDList())
            ids=traci.vehicle.getIDList(); n=len(ids); st=0; covered=0; reach_sum=0; nearest=Counter(); hist=Counter(); inlet_stopped=Counter()
            for vid in ids:
                x,y=traci.vehicle.getPosition(vid); speed=traci.vehicle.getSpeed(vid)
                xm=x+coordinate_shift_xy_m[0]; ym=y+coordinate_shift_xy_m[1]
                ds=[math.hypot(xm-r['model2_x_m'],ym-r['model2_y_m']) for r in rsus]
                rc=sum(d<=coverage_radius_m for d in ds); near=min(range(len(ds)),key=ds.__getitem__)
                road_id=traci.vehicle.getRoadID(vid)
                if road_id in inlet_set and speed<0.1: inlet_stopped[road_id]+=1
                nearest[near]+=1; hist[rc]+=1; reach_sum+=rc; covered += rc>0; st += speed<0.1
                if t>warmup:
                    nearest_total[near]+=1; reachable_hist[rc]+=1
                    m=meta.get(vid)
                    if m: entry_reach[m['entry_i']].append(rc)
                if m:=meta.get(vid):
                    ei=m['entry_i']
                    if first_for_entry.get(ei)==vid:
                        lane=traci.vehicle.getLaneID(vid)
                        traces.append({'time':t,'vehicle_id':vid,'pos_x_sumo':x,'pos_y_sumo':y,
                           'pos_x_model2':xm,'pos_y_model2':ym,'speed':speed,
                           'edge_id':road_id,'lane_id':lane})
            stopped_seconds+=st if t>warmup else 0
            if t>warmup:
                row={'time_s':t,'active_vehicles':n,'stopped_vehicles':st,'active_with_rsu_coverage':covered,
                     'mean_simultaneously_reachable_rsus':reach_sum/n if n else 0,
                     'density_veh_per_lane_km':n/lane_length_km,
                     'stopped_on_inlet_edges':sum(inlet_stopped.values())}
                for k in range(6): row[f'vehicles_with_{k}_reachable_rsus']=hist[k]
                for ri,r in enumerate(rsus): row[f'{r["id"]}_nearest_region_vehicles']=nearest[ri]
                rows.append(row)
        pending_end=sim.getPendingVehicles()
    finally:
        try: traci.close()
        except Exception: pass
    arrivals_info={}
    if tripinfo.exists():
        for node in ET.parse(tripinfo).getroot().findall('tripinfo'):
            arrivals_info[node.get('id')]={k:float(node.get(k,'0')) for k in ('duration','routeLength','waitingTime')}
    tmpdir.cleanup()
    # 汇总已观测的路径级指标和完成行程指标。
    completed_by_entry=Counter(); travel=[]; distances=[]; waits=[]; completed_by_od=Counter()
    for vid,info in arrivals_info.items():
        if vid not in meta: continue
        m=meta[vid]; completed_by_entry[m['entry_i']]+=1; completed_by_od[(m['entry'],m['exit'])]+=1
        travel.append(info['duration']); distances.append(info['routeLength']); waits.append(info['waitingTime'])
    countvals=[r['active_vehicles'] for r in rows]
    mins=[]
    for k in range((len(rows)+59)//60):
        chunk=rows[k*60:(k+1)*60]; vals=[x['active_vehicles'] for x in chunk]
        reg={'minute_index':k+1,'start_time_s':warmup+k*60+1,'end_time_s':warmup+(k+1)*60,
             'sample_count':len(vals),'active_mean':mean(vals),'active_min':min(vals) if vals else 0,
             'active_max':max(vals) if vals else 0,'active_std':statistics.pstdev(vals) if len(vals)>1 else 0,
             'active_p95':percentile(vals,.95),'density_mean_veh_per_lane_km':mean(vals)/lane_length_km,
             'density_max_veh_per_lane_km':(max(vals) if vals else 0)/lane_length_km,
             'mean_stopped_vehicles':mean([x['stopped_vehicles'] for x in chunk]),
             'max_stopped_vehicles':max((x['stopped_vehicles'] for x in chunk),default=0),
             'mean_stopped_on_inlet_edges':mean([x['stopped_on_inlet_edges'] for x in chunk]),
             'max_stopped_on_inlet_edges':max((x['stopped_on_inlet_edges'] for x in chunk),default=0)}
        mins.append(reg)
    summary_active=summary(countvals)
    saved_cmd=cmd.copy(); saved_cmd[saved_cmd.index('--tripinfo-output')+1]='<temporary tripinfo; deleted after run>'
    result={'sumo_command':saved_cmd,'samples':len(rows),'active_vehicle_stats':summary_active,
      'completed_trips':len(arrivals_info),'generated_trips':len(meta),'inserted_trips':len(inserted),
      'uninserted_trips':len(set(meta)-inserted),'active_at_end':countvals[-1] if countvals else 0,
      'unfinished_inserted_at_end':len(inserted-arrived),'teleport_events':len(teleported),
      'stopped_vehicle_seconds':stopped_seconds,
      'stopped_vehicle_fraction':stopped_seconds/sum(countvals) if sum(countvals) else 0,
      'mean_stopped_vehicles_per_second':mean([x['stopped_vehicles'] for x in rows]),
      'max_stopped_vehicles':max((x['stopped_vehicles'] for x in rows),default=0),
      'seconds_with_any_stopped_vehicle_fraction':sum(x['stopped_vehicles']>0 for x in rows)/len(rows) if rows else 0,
      'mean_stopped_on_inlet_edges_per_second':mean([x['stopped_on_inlet_edges'] for x in rows]),
      'max_stopped_on_inlet_edges':max((x['stopped_on_inlet_edges'] for x in rows),default=0),
      'seconds_with_inlet_stops_fraction':sum(x['stopped_on_inlet_edges']>0 for x in rows)/len(rows) if rows else 0,
      'pending_departures_at_end':len(pending_end),
      'external_lane_length_km':lane_length_km,
      'traffic_density_veh_per_lane_km':summary([x/lane_length_km for x in countvals]),
      'completed_trip_duration_s':summary(travel),'completed_trip_distance_m':summary(distances),
      'completed_trip_waiting_s':summary(waits),'entry_inserted':dict(entry_insert),
      'entry_completed':dict(completed_by_entry),'nearest_rsu_vehicle_seconds':dict(nearest_total),
      'reachable_rsu_vehicle_seconds_histogram':dict(reachable_hist),
      'mean_route_freeflow_time_s':mean([d['freeflow_time_s'] for d in route_detail.values()]),
      'mean_route_distance_m':mean([d['route_length_m'] for d in route_detail.values()])}
    return result,rows,mins,traces,inserted,entry_insert,completed_by_entry,completed_by_od,arrivals_info,nearest_total,entry_reach

def diagnostic_preflight(cfg):
    blockers=[]
    netpath=(SCENARIO/'network'/'scenario_A.net.xml').resolve()
    edgpath=SCENARIO/'network'/'scenario_A.edg.xml'
    nodpath=SCENARIO/'network'/'scenario_A.nod.xml'
    netcfgpath=SCENARIO/'config'/'network_config.json'
    rsupath=SCENARIO/'config'/'rsu_config.json'
    odpath=PREVIEW/'A1_od_summary.csv'
    required=[netpath,edgpath,nodpath,netcfgpath,rsupath,SUMOCFG,odpath,CFG_PATH]
    for path in required:
        if not path.is_file(): blockers.append(f'required input is missing: {path}')
    if cfg.get('master_seed') is None: blockers.append('A1 master_seed is missing')
    if cfg.get('step_length_s')!=DIAGNOSTIC_STEP_LENGTH_S:
        blockers.append('A1 step_length_s is not 1 second')
    if cfg.get('inlet_rates_equal') is not True:
        blockers.append('A1 configuration does not declare equal inlet rates')
    if not isinstance(cfg.get('vehicle_type'),dict): blockers.append('A1 vehicle_type is missing')
    if DIAGNOSTIC_RATE_TOTAL!=0.309093164492791 or DIAGNOSTIC_RATE_PER_ENTRY!=DIAGNOSTIC_RATE_TOTAL/12:
        blockers.append('diagnostic rate constants differ from the requested frozen rates')
    if (DIAGNOSTIC_WARMUP_S,DIAGNOSTIC_OBSERVATION_S,DIAGNOSTIC_TOTAL_S,DIAGNOSTIC_STEP_LENGTH_S)!=(600,1800,2400,1.0):
        blockers.append('diagnostic window is not fixed at 600 + 1800 seconds with 1-second steps')
    if DIAGNOSTIC_SUMO_SEED!=23423: blockers.append('SUMO default seed constant is not 23423')
    if DIAGNOSTIC_OUT.exists():
        blockers.append(f'diagnostic output already exists; refusing to overwrite: {DIAGNOSTIC_OUT}')

    data={}
    if all(path.is_file() for path in (edgpath,nodpath,netcfgpath,rsupath,odpath,SUMOCFG)):
        nc=json.loads(netcfgpath.read_text(encoding='utf-8-sig'))
        rc=json.loads(rsupath.read_text(encoding='utf-8-sig'))
        entries=nc.get('roads',{}).get('vehicle_entry_edges',[])
        if len(entries)!=12 or len(set(entries))!=12:
            blockers.append('network_config must contain exactly 12 unique entry edges')
        edge_nodes=ET.parse(edgpath).getroot().findall('edge')
        endpoint={(e.get('from'),e.get('to')):e.get('id') for e in edge_nodes}
        edge_by_id={e.get('id'):e.attrib for e in edge_nodes}
        exits=[]
        for entry in entries:
            attrs=edge_by_id.get(entry)
            if attrs is None:
                blockers.append(f'configured entry is absent from scenario_A.edg.xml: {entry}')
                continue
            reverse=endpoint.get((attrs['to'],attrs['from']))
            if not reverse: blockers.append(f'reverse directed exit edge is missing for {entry}')
            exits.append(reverse)
        od,od_count=read_verified_od_summary(odpath)
        if len(exits)==12 and all(exits):
            expected={(entry,exit_edge) for i,entry in enumerate(entries)
                      for j,exit_edge in enumerate(exits) if i!=j}
            if od_count!=132 or set(od)!=expected:
                blockers.append('existing OD summary is not the exact 132-pair entry/exit set')
        else:
            blockers.append('could not construct all 12 entry-to-reverse-exit mappings')
        shift=rc.get('sumo_to_model2_coordinate_shift_xy_m')
        if shift!=[3.5,3.5]: blockers.append('RSU coordinate shift is not [3.5, 3.5] meters')
        config_net=cfg.get('network_file')
        resolved=(A1/'config'/config_net).resolve() if config_net and not Path(config_net).is_absolute() else Path(config_net).resolve() if config_net else None
        if resolved!=netpath: blockers.append('A1 config does not resolve to scenario_A.net.xml')
        try: config_step=float(cfg.get('step_length_s',-1))
        except (TypeError,ValueError): config_step=None
        time_node=ET.parse(SUMOCFG).getroot().find('./time')
        step_node=time_node.find('step-length') if time_node is not None else None
        sumocfg_step=float(step_node.get('value')) if step_node is not None else None
        if config_step!=1.0 or sumocfg_step!=1.0:
            blockers.append('A1 config and A1.sumocfg must both specify a 1-second step')
        previous=next((r for r in cfg.get('additional_calibration_runs',[])
                       if math.isclose(float(r.get('total_arrival_rate_veh_per_s',-1)),
                                       DIAGNOSTIC_RATE_TOTAL,rel_tol=0,abs_tol=1e-12)),None)
        if previous is None: blockers.append('historical 0.309093 candidate_2 summary is missing')
        else:
            old_command=previous.get('sumo_command',[])
            old_cfg=ET.parse(SUMOCFG).getroot()
            explicit_old_seed=any(arg in ('--seed','-s','--random') for arg in old_command)
            explicit_cfg_seed=old_cfg.find('.//seed') is not None or old_cfg.find('.//random') is not None
            data['historical_candidate_2']=previous
            data['historical_sumo_seed_explicit']=bool(explicit_old_seed or explicit_cfg_seed)
        data.update({'entries':entries,'exits':exits,'od':od,'od_count':od_count,
            'network_path':netpath,'edge_path':edgpath,'node_path':nodpath,
            'network_config_path':netcfgpath,'rsu_config_path':rsupath,'od_path':odpath,
            'rsu_config':rc,'network_config':nc,'coordinate_shift_xy_m':shift,
            'sumocfg_step_s':sumocfg_step})
    if blockers:
        raise RuntimeError('A1 diagnostic preflight blocked:\n- '+'\n- '.join(blockers))
    protected=[netpath,edgpath.resolve(),nodpath.resolve(),netcfgpath.resolve(),rsupath.resolve(),
               CFG_PATH.resolve(),odpath.resolve(),SUMOCFG.resolve()]
    data['protected_hashes']={str(p):sha(p) for p in protected}
    return data

def diagnostic_event(writer,event_time,vehicle_id,event_type,meta):
    item=meta.get(vehicle_id,{})
    writer.writerow({'time':event_time,'vehicle_id':vehicle_id,'event_type':event_type,
        'entry_edge':item.get('entry',''),'exit_edge':item.get('exit','')})

def validate_diagnostic_outputs(out,entries,meta,result):
    checks={}; errors=[]
    expected_times=list(range(601,2401))
    with (out/'vehicle_count_per_second.csv').open(encoding='utf-8-sig',newline='') as f:
        count_rows=list(csv.DictReader(f))
    times=[int(row['time']) for row in count_rows]
    checks['exactly_1800_sequential_seconds']=len(count_rows)==1800 and times==expected_times
    if not checks['exactly_1800_sequential_seconds']: errors.append('vehicle_count_per_second time axis is not exactly 601..2400')
    count_by_time={int(r['time']):int(r['active_vehicle_count']) for r in count_rows}
    trace_by_time=Counter(); ids_by_time=defaultdict(set); bad_id=0; duplicate=0
    empty_fields=0; bad_transform=0; bad_numeric=0
    coordinate_min=[float('inf'),float('inf')]; coordinate_max=[float('-inf'),float('-inf')]
    with (out/'vehicle_trajectories.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            try: t=int(row['time'])
            except (TypeError,ValueError): bad_numeric+=1; continue
            vid=row['vehicle_id']
            if not vid or vid not in meta: bad_id+=1
            if not vid or vid in ids_by_time[t]: duplicate+=1
            ids_by_time[t].add(vid); trace_by_time[t]+=1
            if any(not row.get(k) for k in FORMAL_TRACE_FIELDS): empty_fields+=1
            try:
                xs=float(row['pos_x_sumo']); ys=float(row['pos_y_sumo'])
                xm=float(row['pos_x_model2']); ym=float(row['pos_y_model2'])
                speed=float(row['speed'])
                if not all(math.isfinite(v) for v in (xs,ys,xm,ym,speed)) or speed<0: bad_numeric+=1
                if not math.isclose(xm,xs+3.5,rel_tol=0,abs_tol=1e-9) or not math.isclose(ym,ys+3.5,rel_tol=0,abs_tol=1e-9): bad_transform+=1
                coordinate_min[0]=min(coordinate_min[0],xm); coordinate_min[1]=min(coordinate_min[1],ym)
                coordinate_max[0]=max(coordinate_max[0],xm); coordinate_max[1]=max(coordinate_max[1],ym)
            except (TypeError,ValueError): bad_numeric+=1
            if not row.get('edge_id') or not row.get('lane_id'): empty_fields+=1
    row_count_matches=all(trace_by_time.get(t,0)==count_by_time.get(t,-1) for t in expected_times)
    checks['every_active_vehicle_saved_once_per_second']=row_count_matches and duplicate==0 and bad_id==0
    if not checks['every_active_vehicle_saved_once_per_second']:
        errors.append('trajectory row counts, IDs, or per-time uniqueness do not match active counts')
    checks['no_empty_trajectory_fields']=empty_fields==0
    checks['coordinates_and_speed_finite']=bad_numeric==0
    checks['model2_shift_exact']=bad_transform==0
    if empty_fields: errors.append(f'{empty_fields} trajectory field(s) are empty')
    if bad_numeric: errors.append(f'{bad_numeric} non-finite or invalid coordinate/speed value(s)')
    if bad_transform: errors.append(f'{bad_transform} coordinate conversion mismatch(es)')

    entry_rows=0; entry_by_time=defaultdict(set); entry_bad=0
    expected_entry_ids={f'entry_{i:02d}' for i in range(len(entries))}
    with (out/'entry_statistics_per_second.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            entry_rows+=1
            try: t=int(row['time'])
            except (TypeError,ValueError): entry_bad+=1; continue
            entry_id=row['entry_id']
            if entry_id not in expected_entry_ids or row['entry_edge_id']!=entries[int(entry_id[-2:])]: entry_bad+=1
            if entry_id in entry_by_time[t]: entry_bad+=1
            entry_by_time[t].add(entry_id)
            for field in ('planned_departure_count','inserted_count','pending_vehicle_count','entry_stopped_vehicle_count'):
                try:
                    if int(row[field])<0: entry_bad+=1
                except (TypeError,ValueError): entry_bad+=1
    checks['all_12_entries_recorded_each_observation_second']=entry_rows==1800*12 and entry_bad==0 and all(entry_by_time.get(t)==expected_entry_ids for t in expected_times)
    if not checks['all_12_entries_recorded_each_observation_second']:
        errors.append('entry per-second file does not contain one valid row per inlet per second')

    event_counts=Counter(); event_ids=defaultdict(set); event_duplicates=Counter(); event_bad=0
    with (out/'vehicle_events.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            kind=row['event_type']; vid=row['vehicle_id']; event_counts[kind]+=1
            if not vid: event_bad+=1
            if kind in ('generated','departed','arrived','simulation_end_active','simulation_end_pending'):
                if vid in event_ids[kind]: event_duplicates[kind]+=1
                event_ids[kind].add(vid)
    event_counts_match=(event_counts['generated']==result['generated_vehicle_count'] and
        event_counts['departed']==result['departed_vehicle_count'] and
        event_counts['arrived']==result['arrived_vehicle_count'] and
        event_counts['simulation_end_active']==result['simulation_end_active_vehicle_count'] and
        event_counts['simulation_end_pending']==result['simulation_end_pending_vehicle_count'] and
        event_counts['teleport_start']==result['teleport_start_vehicle_count'] and
        event_counts['teleport_end']==result['teleport_end_vehicle_count'])
    checks['events_match_cumulative_vehicle_statistics']=event_counts_match and event_bad==0 and not any(event_duplicates.values())
    if not checks['events_match_cumulative_vehicle_statistics']:
        errors.append('vehicle event records do not match cumulative run statistics')
    checks['vehicle_end_states_consistent']=result['generated_equals_departed_plus_pending'] and result['departed_equals_arrived_plus_active_at_end']
    checks['observed_no_teleports']=result['teleport_start_vehicle_count']==0 and result['teleport_end_vehicle_count']==0
    if not checks['vehicle_end_states_consistent']: errors.append('generated/entered/completed/end-state counts do not conserve')
    return {'passed':all(checks.values()),'checks':checks,'errors':errors,
        'trajectory_rows':sum(trace_by_time.values()),'entry_statistics_rows':entry_rows,
        'event_counts':dict(event_counts),'empty_fields':empty_fields,
        'bad_ids':bad_id,'duplicate_vehicle_time_rows':duplicate,
        'bad_numeric_values':bad_numeric,'coordinate_transform_errors':bad_transform,
        'model2_coordinate_min_xy':coordinate_min if math.isfinite(coordinate_min[0]) else None,
        'model2_coordinate_max_xy':coordinate_max if math.isfinite(coordinate_max[0]) else None}

def run_diagnostic_simulation(cfg,traci,sumo,netpath,routepath,meta,entries,coordinate_shift_xy_m):
    out=DIAGNOSTIC_OUT
    tripinfo_path=out/'tripinfo.tmp.xml'
    cmd=[str(sumo),'-c',str(SUMOCFG),'--net-file',str(netpath),'--route-files',str(routepath),
         '--begin','0','--end',str(DIAGNOSTIC_TOTAL_S),'--step-length',str(DIAGNOSTIC_STEP_LENGTH_S),
         '--seed',str(DIAGNOSTIC_SUMO_SEED),'--tripinfo-output',str(tripinfo_path),
         '--no-step-log','--duration-log.disable']
    inserted=set(); arrived=set(); teleport_start_ids=set(); teleport_end_ids=set()
    entry_inserted=Counter(); entry_arrived=Counter(); entry_inserted_obs=Counter()
    entry_arrived_obs=Counter(); entry_stopped_seconds=Counter(); planned_obs=Counter()
    active_rows=[]; trace_rows=0; trace_vehicle_ids=set(); observed_slots=0
    event_fields=['time','vehicle_id','event_type','entry_edge','exit_edge']
    count_fields=['time','active_vehicle_count','departed_count','arrived_count',
                  'pending_vehicle_count','entry_stopped_vehicle_count',
                  'network_stopped_vehicle_count','teleport_count']
    entry_fields=['time','entry_id','entry_edge_id','planned_departure_count',
                  'inserted_count','pending_vehicle_count','entry_stopped_vehicle_count']
    edge_to_i={edge:i for i,edge in enumerate(entries)}
    depart_order=sorted((float(info['depart']),vid) for vid,info in meta.items())
    next_depart=0; pending_due=set(); pending_by_entry=Counter()
    events_path=out/'vehicle_events.csv'; counts_path=out/'vehicle_count_per_second.csv'
    traces_path=out/'vehicle_trajectories.csv'; entry_path=out/'entry_statistics_per_second.csv'
    try:
        traci.start(cmd,stdout=subprocess.DEVNULL)
        sim=traci.simulation
        with events_path.open('w',newline='',encoding='utf-8-sig') as event_file, \
             counts_path.open('w',newline='',encoding='utf-8-sig') as count_file, \
             traces_path.open('w',newline='',encoding='utf-8-sig') as trace_file, \
             entry_path.open('w',newline='',encoding='utf-8-sig') as entry_file:
            event_writer=csv.DictWriter(event_file,fieldnames=event_fields); event_writer.writeheader()
            count_writer=csv.DictWriter(count_file,fieldnames=count_fields); count_writer.writeheader()
            trace_writer=csv.DictWriter(trace_file,fieldnames=FORMAL_TRACE_FIELDS); trace_writer.writeheader()
            entry_writer=csv.DictWriter(entry_file,fieldnames=entry_fields); entry_writer.writeheader()
            for step in range(1,DIAGNOSTIC_TOTAL_S+1):
                traci.simulationStep()
                current=float(sim.getTime()); expected=step*DIAGNOSTIC_STEP_LENGTH_S
                if not math.isclose(current,expected,rel_tol=0,abs_tol=1e-7):
                    raise RuntimeError(f'SUMO time-step mismatch at step {step}: {current}')
                t=int(round(current)); planned_step=Counter(); inserted_step=Counter()
                while next_depart<len(depart_order) and depart_order[next_depart][0]<=current+1e-9:
                    depart_time,vid=depart_order[next_depart]; item=meta[vid]; ei=item['entry_i']
                    if vid not in inserted:
                        pending_due.add(vid); pending_by_entry[ei]+=1
                    planned_step[ei]+=1
                    if t>DIAGNOSTIC_WARMUP_S: planned_obs[ei]+=1
                    diagnostic_event(event_writer,depart_time,vid,'generated',meta)
                    next_depart+=1
                departed_ids=list(sim.getDepartedIDList())
                arrived_ids=list(sim.getArrivedIDList())
                teleport_starts=list(sim.getStartingTeleportIDList())
                teleport_ends=list(sim.getEndingTeleportIDList())
                for vid in departed_ids:
                    inserted.add(vid); item=meta.get(vid,{})
                    if 'entry_i' in item:
                        ei=item['entry_i']; entry_inserted[ei]+=1; inserted_step[ei]+=1
                        if t>DIAGNOSTIC_WARMUP_S: entry_inserted_obs[ei]+=1
                    if vid in pending_due:
                        pending_due.remove(vid); pending_by_entry[item['entry_i']]-=1
                    diagnostic_event(event_writer,t,vid,'departed',meta)
                for vid in arrived_ids:
                    arrived.add(vid); item=meta.get(vid,{})
                    if 'entry_i' in item:
                        entry_arrived[item['entry_i']]+=1
                        if t>DIAGNOSTIC_WARMUP_S: entry_arrived_obs[item['entry_i']]+=1
                    diagnostic_event(event_writer,t,vid,'arrived',meta)
                for vid in teleport_starts:
                    teleport_start_ids.add(vid); diagnostic_event(event_writer,t,vid,'teleport_start',meta)
                for vid in teleport_ends:
                    teleport_end_ids.add(vid); diagnostic_event(event_writer,t,vid,'teleport_end',meta)

                vehicle_ids=sorted(traci.vehicle.getIDList())
                if t>DIAGNOSTIC_WARMUP_S:
                    expected_t=DIAGNOSTIC_WARMUP_S+observed_slots+1
                    if t!=expected_t: raise RuntimeError(f'Non-contiguous time: expected {expected_t}, got {t}')
                    stopped_network=0; stopped_entry=Counter()
                    for vid in vehicle_ids:
                        x,y=traci.vehicle.getPosition(vid)
                        speed=traci.vehicle.getSpeed(vid)
                        edge_id=traci.vehicle.getRoadID(vid)
                        lane_id=traci.vehicle.getLaneID(vid)
                        if speed<0.1:
                            stopped_network+=1
                            if edge_id in edge_to_i: stopped_entry[edge_to_i[edge_id]]+=1
                        if edge_id in edge_to_i: entry_stopped_seconds[edge_to_i[edge_id]]+=speed<0.1
                        trace_writer.writerow({'time':t,'vehicle_id':vid,
                            'pos_x_sumo':x,'pos_y_sumo':y,
                            'pos_x_model2':x+coordinate_shift_xy_m[0],
                            'pos_y_model2':y+coordinate_shift_xy_m[1],
                            'speed':speed,'edge_id':edge_id,'lane_id':lane_id})
                        trace_rows+=1; trace_vehicle_ids.add(vid)
                    count_row={'time':t,'active_vehicle_count':len(vehicle_ids),
                        'departed_count':len(departed_ids),'arrived_count':len(arrived_ids),
                        'pending_vehicle_count':len(pending_due),
                        'entry_stopped_vehicle_count':sum(stopped_entry.values()),
                        'network_stopped_vehicle_count':stopped_network,
                        'teleport_count':len(set(teleport_starts)|set(teleport_ends))}
                    count_writer.writerow(count_row); active_rows.append(count_row)
                    for i,edge in enumerate(entries):
                        entry_writer.writerow({'time':t,'entry_id':f'entry_{i:02d}',
                            'entry_edge_id':edge,'planned_departure_count':planned_step[i],
                            'inserted_count':inserted_step[i],'pending_vehicle_count':pending_by_entry[i],
                            'entry_stopped_vehicle_count':stopped_entry[i]})
                    observed_slots+=1
            if observed_slots!=DIAGNOSTIC_OBSERVATION_S:
                raise RuntimeError(f'Expected 1800 observation slots, wrote {observed_slots}')
            pending_api=set(sim.getPendingVehicles())
            active_at_end=set(traci.vehicle.getIDList())
            not_inserted=set(meta)-inserted
            for vid in sorted(active_at_end):
                diagnostic_event(event_writer,DIAGNOSTIC_TOTAL_S,vid,'simulation_end_active',meta)
            for vid in sorted(not_inserted):
                diagnostic_event(event_writer,DIAGNOSTIC_TOTAL_S,vid,'simulation_end_pending',meta)
    finally:
        try: traci.close()
        except Exception: pass
    tripinfo=tripinfo_metrics(tripinfo_path)
    tripinfo_path.unlink(missing_ok=True)
    segment_stats=[]
    for name,start,end in [('前段',601,1200),('中段',1201,1800),('后段',1801,2400)]:
        rows=[r for r in active_rows if start<=r['time']<=end]
        acts=[r['active_vehicle_count'] for r in rows]
        queues=[r['pending_vehicle_count'] for r in rows]
        stopped=[r['network_stopped_vehicle_count'] for r in rows]
        entry_stopped=[r['entry_stopped_vehicle_count'] for r in rows]
        segment_stats.append({'segment':name,'start_s':start,'end_s':end,'seconds':len(rows),
            'active_vehicle_count':summary(acts),'pending_vehicle_count':summary(queues),
            'network_stopped_vehicle_count_mean':mean(stopped),
            'network_stopped_vehicle_fraction':sum(stopped)/sum(acts) if sum(acts) else 0,
            'entry_stopped_vehicle_count_mean':mean(entry_stopped),
            'entry_stopped_vehicle_fraction':sum(entry_stopped)/sum(acts) if sum(acts) else 0})
    active_counts=[r['active_vehicle_count'] for r in active_rows]
    n=len(active_counts); xmean=(n-1)/2 if n else 0; ymean=mean(active_counts)
    denominator=sum((i-xmean)**2 for i in range(n))
    slope=sum((i-xmean)*(y-ymean) for i,y in enumerate(active_counts))/denominator if denominator else 0.0
    entry_cumulative={}
    for i,edge in enumerate(entries):
        generated=sum(item['entry_i']==i for item in meta.values())
        pending_for_entry=sum(meta[vid]['entry_i']==i for vid in pending_due)
        entry_cumulative[f'entry_{i:02d}']={'entry_edge_id':edge,
            'generated_total':generated,'inserted_total':entry_inserted[i],
            'completed_total':entry_arrived[i],'pending_at_end':pending_for_entry,
            'planned_departures_observation':planned_obs[i],
            'inserted_observation':entry_inserted_obs[i],
            'completed_observation':entry_arrived_obs[i],
            'entry_stopped_vehicle_seconds_observation':entry_stopped_seconds[i]}
    return {'run_status':'completed','sumo_command':cmd,
        'warmup_s':DIAGNOSTIC_WARMUP_S,'observation_s':DIAGNOSTIC_OBSERVATION_S,
        'total_simulation_s':DIAGNOSTIC_TOTAL_S,'step_length_s':DIAGNOSTIC_STEP_LENGTH_S,
        'observation_time_start_s':601,'observation_time_end_s':2400,
        'observed_slots':observed_slots,'trajectory_rows':trace_rows,
        'trajectory_vehicle_id_count':len(trace_vehicle_ids),
        'generated_vehicle_count':len(meta),'departed_vehicle_count':len(inserted),
        'arrived_vehicle_count':len(arrived),'simulation_end_active_vehicle_count':len(active_at_end),
        'simulation_end_pending_vehicle_count':len(not_inserted),
        'pending_due_vehicle_count_at_end':len(pending_due),
        'sumo_pending_api_count_at_end':len(pending_api),
        'teleport_start_vehicle_count':len(teleport_start_ids),
        'teleport_end_vehicle_count':len(teleport_end_ids),
        'active_vehicle_count_per_second':summary(active_counts),
        'pending_vehicle_count_per_second':summary([r['pending_vehicle_count'] for r in active_rows]),
        'network_stopped_vehicle_count_per_second':summary([r['network_stopped_vehicle_count'] for r in active_rows]),
        'entry_stopped_vehicle_count_per_second':summary([r['entry_stopped_vehicle_count'] for r in active_rows]),
        'active_vehicle_linear_trend_per_second':slope,
        'first_5_minute_mean':mean(active_counts[:300]),
        'last_5_minute_mean':mean(active_counts[-300:]),
        'segments':segment_stats,'entry_cumulative_stats':entry_cumulative,
        'vehicle_count_per_second_rows':len(active_rows),
        'entry_statistics_rows':len(active_rows)*len(entries),
        'generated_equals_departed_plus_pending':len(meta)==len(inserted)+len(not_inserted),
        'departed_equals_arrived_plus_active_at_end':len(inserted)==len(arrived)+len(active_at_end),
        'tripinfo':tripinfo}

def run_diagnostic_trajectory(cfg,inputs,sumolib,traci,sumo,duarouter,sumo_version,duarouter_version):
    if sumo_version!='Eclipse SUMO sumo 1.27.1':
        raise RuntimeError(f'Diagnostic requires SUMO 1.27.1, found {sumo_version}')
    if DIAGNOSTIC_OUT.exists(): raise RuntimeError(f'Diagnostic output path appeared after preflight; refusing overwrite: {DIAGNOSTIC_OUT}')
    DIAGNOSTIC_OUT.mkdir(parents=True,exist_ok=False)
    routes_dir=DIAGNOSTIC_OUT/'routes'; routes_dir.mkdir()
    seed=int(cfg['master_seed']); entries=inputs['entries']; exits=inputs['exits']
    dest_order=[]
    for i in range(12):
        choices=[exits[j] for j in range(12) if j!=i]
        random.Random(seed+50000+i).shuffle(choices); dest_order.append(choices)
    routepath=routes_dir/'A1_diagnostic_2400.rou.xml'
    with tempfile.TemporaryDirectory(prefix='A1_diag_demand_',dir=str(DIAGNOSTIC_OUT)) as td:
        runtime_cfg=dict(cfg); runtime_cfg['_duarouter']=duarouter; runtime_cfg['_net_path']=inputs['network_path']
        meta,generated,routes,_,_=make_demand(runtime_cfg,entries,exits,
            [DIAGNOSTIC_RATE_PER_ENTRY]*12,DIAGNOSTIC_TOTAL_S,seed,Path(td),dest_order,routepath)
    if len(meta)!=len(routes): raise RuntimeError('Generated demand does not have one valid route per vehicle')
    shift=inputs['coordinate_shift_xy_m']
    diagnostic_cfg={'run_status':'running','scenario_id':cfg.get('scenario_id'),
        'sumo_version':sumo_version,'sumo_binary':str(sumo),
        'python_version':sys.version,'traci_version':getattr(traci,'__version__','unknown'),
        'sumolib_version':getattr(sumolib,'__version__','unknown'),
        'python_master_seed':seed,'sumo_seed':DIAGNOSTIC_SUMO_SEED,
        'sumo_seed_default':23423,'sumo_seed_source':'SUMO official Randomness documentation; installed 1.27.1 --help confirms seed option',
        'historical_candidate_2_had_explicit_sumo_seed':inputs.get('historical_sumo_seed_explicit'),
        'total_arrival_rate_veh_per_s':DIAGNOSTIC_RATE_TOTAL,
        'per_entry_arrival_rate_veh_per_s':DIAGNOSTIC_RATE_PER_ENTRY,
        'per_entry_arrival_rates_veh_per_s':{e:DIAGNOSTIC_RATE_PER_ENTRY for e in entries},
        'arrival_process':cfg.get('arrival_process'),
        'master_seed_per_entry_rule':'python.Random(master_seed + 1009 * entry_index)',
        'od_destination_cycle_seed_rule':'python.Random(master_seed + 50000 + entry_index)',
        'od_destination_cycle':cfg.get('od_destination_cycle'),
        'entry_exit_mapping':dict(zip(entries,exits)),'valid_od_pair_count':inputs['od_count'],
        'network_file':str(inputs['network_path']),'network_sha256':sha(inputs['network_path']),
        'od_summary_file':str(inputs['od_path']),'od_summary_sha256':sha(inputs['od_path']),
        'coordinate_shift_xy_m':shift,'vehicle_type':cfg['vehicle_type'],
        'warmup_s':DIAGNOSTIC_WARMUP_S,'observation_s':DIAGNOSTIC_OBSERVATION_S,
        'total_simulation_s':DIAGNOSTIC_TOTAL_S,'step_length_s':DIAGNOSTIC_STEP_LENGTH_S,
        'observation_times_s':[601,2400],'observation_time_count':1800,
        'sumo_command':[str(sumo),'-c',str(SUMOCFG),'--net-file',str(inputs['network_path']),
            '--route-files',str(routepath),'--begin','0','--end','2400','--step-length','1.0',
            '--seed','23423','--tripinfo-output','tripinfo.tmp.xml','--no-step-log','--duration-log.disable'],
        'route_file':str(routepath),'route_file_sha256':sha(routepath),
        'trajectory_fields':FORMAL_TRACE_FIELDS,
        'stopped_speed_threshold_m_per_s':0.1,
        'protected_input_hashes_before_run':inputs['protected_hashes']}
    (DIAGNOSTIC_OUT/'diagnostic_config.json').write_text(json.dumps(diagnostic_cfg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    try:
        result=run_diagnostic_simulation(cfg,traci,sumo,inputs['network_path'],routepath,
            meta,entries,shift)
        quality=validate_diagnostic_outputs(DIAGNOSTIC_OUT,entries,meta,result)
        result['quality_validation']=quality
        after_hashes={p:sha(Path(p)) for p in inputs['protected_hashes']}
        result['protected_inputs_unchanged']=after_hashes==inputs['protected_hashes']
        if not result['protected_inputs_unchanged']:
            quality['passed']=False; quality['errors'].append('one or more frozen input files changed during diagnostic')
        result['run_status']='completed' if quality['passed'] else 'completed_with_quality_issues'
        diagnostic_cfg.update({'run_status':result['run_status'],
            'protected_input_hashes_after_run':after_hashes,
            'generated_vehicle_count':len(meta),'actual_route_count':len(routes)})
        (DIAGNOSTIC_OUT/'simulation_summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        (DIAGNOSTIC_OUT/'diagnostic_config.json').write_text(json.dumps(diagnostic_cfg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print(json.dumps({'output_directory':str(DIAGNOSTIC_OUT),'run_status':result['run_status'],
            'active_vehicle_count_per_second':result['active_vehicle_count_per_second'],
            'generated':result['generated_vehicle_count'],'departed':result['departed_vehicle_count'],
            'arrived':result['arrived_vehicle_count'],'active_at_end':result['simulation_end_active_vehicle_count'],
            'pending_at_end':result['simulation_end_pending_vehicle_count'],
            'quality':quality},ensure_ascii=False,indent=2))
        return result
    except Exception as exc:
        diagnostic_cfg.update({'run_status':'failed','failure':repr(exc),
            'generated_vehicle_count':len(meta),'actual_route_count':len(routes)})
        (DIAGNOSTIC_OUT/'diagnostic_config.json').write_text(json.dumps(diagnostic_cfg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        raise

def main():
    ap=argparse.ArgumentParser(description='Reproducible A1 stable Poisson demand and SUMO preview.')
    ap.add_argument('--mode',choices=('preview','calibrate','generate-only','formal-10h','diagnostic-trajectory'),default='preview')
    ap.add_argument('--duration-s',type=int,default=None,help='Demand horizon in seconds; generate-only defaults to 36000')
    ap.add_argument('--rate-total',type=float,default=None,help='One targeted preview rate in veh/s; required in calibrate mode')
    args=ap.parse_args()
    cfg=json.loads(CFG_PATH.read_text(encoding='utf-8-sig'))
    if args.mode=='diagnostic-trajectory':
        if args.duration_s is not None or args.rate_total is not None:
            ap.error('diagnostic-trajectory uses the fixed 0.309093164492791 veh/s rate and fixed 600 + 1800 second window; CLI overrides are disabled')
        try:
            diagnostic=diagnostic_preflight(cfg)
        except (RuntimeError,ValueError,KeyError) as exc:
            ap.error(str(exc))
        sumolib,traci,sumo,duarouter,sumo_ver,duarouter_ver=load_tools()
        run_diagnostic_trajectory(cfg,diagnostic,sumolib,traci,sumo,duarouter,sumo_ver,duarouter_ver)
        return
    if args.mode=='formal-10h':
        if args.duration_s is not None or args.rate_total is not None:
            ap.error('formal-10h uses the fixed approved rate and fixed 600 + 36000 second window; CLI overrides are disabled')
        try:
            formal=formal_preflight(cfg)
        except (RuntimeError,ValueError,KeyError) as exc:
            ap.error(str(exc))
        sumolib,traci,sumo,duarouter,sumo_ver,duarouter_ver=load_tools()
        run_formal_mode(cfg,formal,sumolib,traci,sumo,duarouter,sumo_ver,duarouter_ver)
        return
    sumolib,traci,sumo,duarouter,sumo_ver,duarouter_ver=load_tools()
    netpath=(SCENARIO/'network'/'scenario_A.net.xml').resolve()
    edgpath=SCENARIO/'network'/'scenario_A.edg.xml'; nodpath=SCENARIO/'network'/'scenario_A.nod.xml'
    rsupath=SCENARIO/'config'/'rsu_config.json'; netcfgpath=SCENARIO/'config'/'network_config.json'
    protected=[netpath,edgpath.resolve(),nodpath.resolve(),rsupath.resolve(),netcfgpath.resolve()]
    hashes={str(p):sha(p) for p in protected}
    nc=json.loads(netcfgpath.read_text(encoding='utf-8-sig')); rc=json.loads(rsupath.read_text(encoding='utf-8-sig'))
    entries=nc['roads']['vehicle_entry_edges']; edges=ET.parse(edgpath).getroot().findall('edge')
    endpoint={(e.get('from'),e.get('to')):e.get('id') for e in edges}
    edata={e.get('id'):e.attrib for e in edges}
    if len(entries)!=12 or any(e not in edata for e in entries): raise RuntimeError('Entry edge list does not match scenario_A.edg.xml')
    exits=[]
    for e in entries:
        a,b=edata[e]['from'],edata[e]['to']; rev=endpoint.get((b,a))
        if not rev: raise RuntimeError(f'No reverse directed edge for inlet {e}')
        exits.append(rev)
    net=sumolib.net.readNet(str(netpath),withInternal=True)
    external_edges=list(net.getEdges(withInternal=False))
    external_lane_m=sum(lane.getLength() for edge in external_edges for lane in edge.getLanes())
    all_lane_m=sum(lane.getLength() for edge in net.getEdges(withInternal=True) for lane in edge.getLanes())
    lane_length_km=external_lane_m/1000.0
    if lane_length_km<=0: raise RuntimeError('No external lane length found for density calculation')
    cfg['density_denominator']={'basis':'external directed roadway lanes; internal junction connector lanes excluded',
      'external_directed_edge_count':len(external_edges),
      'external_lane_count':sum(len(edge.getLanes()) for edge in external_edges),
      'external_lane_length_m':external_lane_m,'external_lane_length_km':lane_length_km,
      'internal_junction_connector_lane_length_m':all_lane_m-external_lane_m,
      'including_internal_lane_length_km':all_lane_m/1000.0,
      'unit':'vehicles per lane-km'}
    if args.mode=='calibrate':
        od,od_count=read_verified_od_summary(PREVIEW/'A1_od_summary.csv')
    else:
        with tempfile.TemporaryDirectory(prefix='A1_routecheck_') as td:
            od,od_count=build_od_routes(duarouter,netpath,entries,exits,net,cfg,Path(td))
    mean_freeflow=mean([d['freeflow_time_s'] for d in od.values()])
    target=float(cfg['target_active_vehicles_mean']); initial_lambda=target/mean_freeflow
    seed=int(cfg['master_seed']); dest_order=[]
    for i in range(12):
        choices=[exits[j] for j in range(12) if j!=i]; random.Random(seed+50000+i).shuffle(choices); dest_order.append(choices)
    cfg.update({'sumo_version':sumo_ver,'duarouter_version':duarouter_ver,
      'od_preflight':{'valid_od_count':od_count,'failed_od_count':0,'mean_route_length_m':mean([v['route_length_m'] for v in od.values()]),
       'mean_freeflow_route_time_s':mean_freeflow,'min_freeflow_route_time_s':min(v['freeflow_time_s'] for v in od.values()),
       'max_freeflow_route_time_s':max(v['freeflow_time_s'] for v in od.values()),'route_time_basis':'sum of routed edge length / edge speed; excludes intersection delay'},
      'initial_total_arrival_rate_veh_per_s':initial_lambda,
      'initial_per_inlet_arrival_rate_veh_per_s':initial_lambda/12,
      'per_inlet_seeds':[seed+1009*i for i in range(12)],
      'od_destination_cycle':'seed-shuffled valid exit list per inlet, repeated round-robin',
      'coordinate_transform_applied_to_both_vehicle_and_rsu_xy':True})
    if args.mode=='generate-only':
        duration=args.duration_s or int(cfg.get('planned_full_duration_s',36000))
        if not cfg.get('formal_10h_ready',False):
            raise RuntimeError('A1 is not marked ready for 10-hour generation; confirm both target vehicle count and acceptable traffic operation first.')
        rate_value=cfg.get('final_total_arrival_rate_veh_per_s',
                           cfg.get('arrival_rate_calibration',{}).get('final_rate_veh_per_s',initial_lambda))
        if rate_value is None: raise RuntimeError('No accepted final arrival rate is recorded for A1.')
        rate=float(rate_value)
        rates=[rate/12]*12
        out=ROUTES/'A1_demand.rou.xml'
        with tempfile.TemporaryDirectory(prefix='A1_demand_') as td:
            cfg['_duarouter']=duarouter; cfg['_net_path']=netpath
            meta,generated,routes,_,_=make_demand(cfg,entries,exits,rates,duration,seed,Path(td),dest_order,out)
        cfg['last_generate_only']={'duration_s':duration,'total_arrival_rate_veh_per_s':rate,
          'generated_vehicle_count':len(meta),'output_route_file':str(out.relative_to(A1)).replace('\\','/')}
        cfg.pop('_duarouter',None); cfg.pop('_net_path',None)
        for p,h in hashes.items():
            if sha(Path(p))!=h: raise RuntimeError(f'Protected scenario file changed: {p}')
        CFG_PATH.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print(json.dumps(cfg['last_generate_only'],ensure_ascii=False)); return
    duration=int(args.duration_s or cfg['preview']['total_s']); warmup=int(cfg['preview']['warmup_s'])
    if duration!=int(cfg['preview']['total_s']): raise ValueError('Preview mode duration must equal configured 2400 s for the defined 600+1800 split')
    if args.mode=='calibrate' and len(cfg.get('additional_calibration_runs',[]))>=3:
        raise RuntimeError('The limit of three additional calibration runs has been reached.')
    history=[]; chosen=None
    if args.mode=='calibrate':
        if args.rate_total is None or args.rate_total<=0:
            raise ValueError('--mode calibrate requires a positive --rate-total in veh/s')
        rate=float(args.rate_total); rates=[rate/12]*12
        with tempfile.TemporaryDirectory(prefix='A1_demand_') as td:
            cfg['_duarouter']=duarouter; cfg['_net_path']=netpath
            meta,generated,routes,_,_=make_demand(cfg,entries,exits,rates,duration,seed,Path(td),dest_order)
        for vid,m in meta.items(): m.update(od[(m['entry'],m['exit'])])
        result,rows,mins,traces,inserted_ids,entry_insert,completed,completed_od,tripinfo,nearest,entry_reach=simulate(
            cfg,traci,sumo,netpath,rc['rsus'],float(rc['communication_radius_m']),
            rc['sumo_to_model2_coordinate_shift_xy_m'],lane_length_km,entries,meta,duration,warmup,od)
        result.update(rate_metadata(rate,duration,len(meta),len(inserted_ids)))
        result.update({'trial_type':'targeted_calibration','targeted_rate_total_veh_per_s':rate,
          'target_active_vehicles':target,
          'target_error_fraction':(result['active_vehicle_stats']['mean']-target)/target})
        history=cfg.get('additional_calibration_runs',[])+[result]
        chosen={'rate':rate,'result':result,'meta':meta,'rows':rows,'mins':mins,'traces':traces,
          'inserted_ids':inserted_ids,'inserted':entry_insert,'completed':completed,'completed_od':completed_od,'tripinfo':tripinfo,
          'nearest':nearest,'entry_reach':entry_reach,'generated':generated,'routes':routes}
    else:
        for attempt in range(2):
            rate=initial_lambda if attempt==0 else chosen['next_rate']
            rates=[rate/12]*12
            with tempfile.TemporaryDirectory(prefix='A1_demand_') as td:
                cfg['_duarouter']=duarouter; cfg['_net_path']=netpath
                meta,generated,routes,_,_=make_demand(cfg,entries,exits,rates,duration,seed,Path(td),dest_order)
            for vid,m in meta.items(): m.update(od[(m['entry'],m['exit'])])
            result,rows,mins,traces,inserted_ids,entry_insert,completed,completed_od,tripinfo,nearest,entry_reach=simulate(
                cfg,traci,sumo,netpath,rc['rsus'],float(rc['communication_radius_m']),
                rc['sumo_to_model2_coordinate_shift_xy_m'],lane_length_km,entries,meta,duration,warmup,od)
            result.update(rate_metadata(rate,duration,len(meta),len(inserted_ids)))
            result.update({'attempt':attempt+1,'target_active_vehicles':target,
              'target_error_fraction':(result['active_vehicle_stats']['mean']-target)/target})
            history.append(result)
            obs=result['active_vehicle_stats']['mean']
            if attempt==0 and abs(obs-target)>target*float(cfg['target_tolerance_fraction']):
                chosen={'next_rate':rate*target/obs}; continue
            chosen={'rate':rate,'result':result,'meta':meta,'rows':rows,'mins':mins,'traces':traces,
              'inserted_ids':inserted_ids,'inserted':entry_insert,'completed':completed,'completed_od':completed_od,'tripinfo':tripinfo,
              'nearest':nearest,'entry_reach':entry_reach,'generated':generated,'routes':routes}
            break
    assert chosen is not None
    # 仅保存紧凑预览统计和十二辆车的轨迹样本。
    write_csv(PREVIEW/'vehicle_count_per_second.csv',list(chosen['rows'][0].keys()) if chosen['rows'] else ['time_s','active_vehicles'],chosen['rows'])
    write_csv(PREVIEW/'vehicle_count_per_minute.csv',list(chosen['mins'][0].keys()) if chosen['mins'] else ['minute_index'],chosen['mins'])
    fields=['time','vehicle_id','pos_x_sumo','pos_y_sumo','pos_x_model2','pos_y_model2','speed','edge_id','lane_id']
    write_csv(PREVIEW/'vehicle_trace_sample.csv',fields,chosen['traces'])
    entry_rows=[]
    for i,e in enumerate(entries):
        gen=int(chosen['generated'][i]); ins=int(chosen['inserted'][i]); arr=int(chosen['completed'][i])
        entry_rows.append({'entry_index':i,'entry_edge':e,'exit_edge':exits[i],'seed':seed+1009*i,
          'generated':gen,'inserted':ins,'completed':arr,'generated_not_inserted':gen-ins,
          'mean_reachable_rsus_vehicle_samples':mean(chosen['entry_reach'].get(i,[]))})
    write_csv(PREVIEW/'A1_entry_summary.csv',list(entry_rows[0].keys()),entry_rows)
    od_rows=[]
    for (e,x),d in sorted(od.items()):
        gen=sum(1 for m in chosen['meta'].values() if m['entry']==e and m['exit']==x)
        ins=sum(1 for vid in chosen['inserted_ids'] if chosen['meta'][vid]['entry']==e and chosen['meta'][vid]['exit']==x)
        comp=int(chosen['completed_od'].get((e,x),0))
        od_rows.append({'entry_edge':e,'exit_edge':x,'generated':gen,'inserted':ins,'completed':comp,
           'route_length_m':round(d['route_length_m'],3),'freeflow_route_time_s':round(d['freeflow_time_s'],3)})
    write_csv(PREVIEW/'A1_od_summary.csv',list(od_rows[0].keys()),od_rows)
    region_rows=[]
    rsu_ids=[r['id'] for r in rc['rsus']]
    for k in range(len(chosen['mins'])):
        chunk=chosen['rows'][k*60:(k+1)*60]; row={'minute_index':k+1,'start_time_s':warmup+k*60+1,'end_time_s':warmup+(k+1)*60,'sample_count':len(chunk)}
        for rid in rsu_ids:
            key=f'{rid}_nearest_region_vehicles'
            row[f'{rid}_mean_nearest_region_vehicles']=mean([x[key] for x in chunk]) if chunk else 0
        region_rows.append(row)
    write_csv(PREVIEW/'A1_rsu_region_per_minute.csv',list(region_rows[0].keys()),region_rows)
    final=chosen['result']; cfg.pop('_duarouter',None); cfg.pop('_net_path',None)
    if args.mode=='preview':
        cfg['arrival_rate_calibration']={'max_adjustments':1,'runs':history,
           'initial_rate_veh_per_s':initial_lambda,'final_rate_veh_per_s':chosen['rate'],
           'final_per_inlet_rate_veh_per_s':chosen['rate']/12,'adjustment_applied':len(history)>1}
    else:
        cfg['additional_calibration_runs']=history
        cfg['additional_calibration_limit']=3
    cfg['final_total_arrival_rate_veh_per_s']=chosen['rate']
    cfg['final_per_inlet_arrival_rate_veh_per_s']=chosen['rate']/12
    cfg['preview_actual_results']=final
    cfg['preview_actual_results']['calibration_passed']=abs(final['active_vehicle_stats']['mean']-target)<=target*float(cfg['target_tolerance_fraction'])
    cfg['preview_actual_results']['route_od_count']=od_count
    cfg['preview_actual_results']['trace_sample_vehicle_count']=len({x['vehicle_id'] for x in chosen['traces']})
    cfg['preview_actual_results']['rsu_nearest_region_vehicle_seconds']=dict(chosen['nearest'])
    cfg['preview_actual_results']['simultaneous_rsu_reachability_vehicle_seconds_histogram']=final['reachable_rsu_vehicle_seconds_histogram']
    cfg['preview_actual_results']['statistics_window']={'start_s':warmup+1,'end_s':duration,'seconds':len(chosen['rows'])}
    cfg['route_file_generated_vehicle_count']=len(chosen['meta'])
    cfg['preview_target_reached']=cfg['preview_actual_results']['calibration_passed']
    cfg['formal_10h_ready']=False
    cfg['status']=('targeted rate preview complete; 10-hour readiness awaits review' if args.mode=='calibrate' else
      ('2400 s preview completed; one rate adjustment used; target met' if cfg['preview_target_reached'] else
       '2400 s preview completed; one rate adjustment used; target tolerance not met'))
    cfg['preview_files']=list(dict.fromkeys(cfg.get('preview_files',[])+['A1_rsu_region_per_minute.csv']))
    cfg['exit_edge_for_each_entry']={e:exits[i] for i,e in enumerate(entries)}
    for p,h in hashes.items():
        if sha(Path(p))!=h: raise RuntimeError(f'Protected scenario file changed: {p}')
    CFG_PATH.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'final_rate':chosen['rate'],'active_vehicle_stats':final['active_vehicle_stats'],
      'generated':len(chosen['meta']),'inserted':len(chosen['inserted_ids']),'completed':len(chosen['tripinfo']),
      'runs':len(history),'teleports':final['teleport_events']},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
