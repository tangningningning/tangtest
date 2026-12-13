from __future__ import annotations
import argparse, csv, hashlib, json, math, os, random, statistics, subprocess, sys, tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT = Path(__file__).resolve()
A1 = SCRIPT.parents[1]
SCENARIO = A1.parents[1]
PROJECT = SCENARIO.parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from network.network_topology import project_rsu_geometry
CFG_PATH = A1 / 'config' / 'A1_traffic_config.json'
SUMOCFG = A1 / 'config' / 'A1.sumocfg'
ROUTES = A1 / 'routes'
PREVIEW = A1 / 'preview'
OD_SUMMARY = PREVIEW / 'A1_od_summary.csv'
DIAGNOSTIC_RATE_TOTAL = 0.309093164492791
DIAGNOSTIC_SUMO_SEED = 23423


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

def main():
    ap=argparse.ArgumentParser(description='Reproducible A1 stable Poisson demand and SUMO preview.')
    ap.add_argument('--mode',choices=('preview','calibrate'),default='preview')
    ap.add_argument('--duration-s',type=int,default=None,help='Preview horizon in seconds; must match the configured duration')
    ap.add_argument('--rate-total',type=float,default=None,help='One targeted preview rate in veh/s; required in calibrate mode')
    args=ap.parse_args()
    cfg=json.loads(CFG_PATH.read_text(encoding='utf-8-sig'))
    sumolib,traci,sumo,duarouter,sumo_ver,duarouter_ver=load_tools()
    netpath=(SCENARIO/'network'/'scenario_A.net.xml').resolve()
    edgpath=SCENARIO/'network'/'scenario_A.edg.xml'; nodpath=SCENARIO/'network'/'scenario_A.nod.xml'
    rsupath=PROJECT/'config'/'project_config.json'; netcfgpath=SCENARIO/'config'/'network_config.json'
    protected=[netpath,edgpath.resolve(),nodpath.resolve(),rsupath.resolve(),netcfgpath.resolve()]
    hashes={str(p):sha(p) for p in protected}
    nc=json.loads(netcfgpath.read_text(encoding='utf-8-sig')); rc=project_rsu_geometry(PROJECT)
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
        od,od_count=read_verified_od_summary(OD_SUMMARY)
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
    od_rows=[]
    for (e,x),d in sorted(od.items()):
        gen=sum(1 for m in chosen['meta'].values() if m['entry']==e and m['exit']==x)
        ins=sum(1 for vid in chosen['inserted_ids'] if chosen['meta'][vid]['entry']==e and chosen['meta'][vid]['exit']==x)
        comp=int(chosen['completed_od'].get((e,x),0))
        od_rows.append({'entry_edge':e,'exit_edge':x,'generated':gen,'inserted':ins,'completed':comp,
           'route_length_m':round(d['route_length_m'],3),'freeflow_route_time_s':round(d['freeflow_time_s'],3)})
    write_csv(OD_SUMMARY,list(od_rows[0].keys()),od_rows)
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
    cfg['preview_files']=[OD_SUMMARY.name]
    cfg['exit_edge_for_each_entry']={e:exits[i] for i,e in enumerate(entries)}
    for p,h in hashes.items():
        if sha(Path(p))!=h: raise RuntimeError(f'Protected scenario file changed: {p}')
    CFG_PATH.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'final_rate':chosen['rate'],'active_vehicle_stats':final['active_vehicle_stats'],
      'generated':len(chosen['meta']),'inserted':len(chosen['inserted_ids']),'completed':len(chosen['tripinfo']),
      'runs':len(history),'teleports':final['teleport_events']},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
