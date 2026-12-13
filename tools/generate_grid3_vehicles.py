"""Generate only the project's SUMO 3x3 traffic, in the DHMA input layout."""
import argparse
import csv
import hashlib
import json
import pickle
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / 'data/sumo/scenario_A_3x3/network/scenario_A.net.xml'
# Reference IDs in geographical order: north to south, west to east.
NODES = ('J11','J12','J02','J01','J21','J22','J20','J10','J00')
FLOWS = ((6,7,8,3,2), (7,0,4,5), (8,7,0,1), (4,0,3,2), (6,7,8,3), (5,1,0,7,8))
SECONDS, PERIOD, SEED = 36000, 18, 20261213


def geometry():
    root = ET.parse(NET).getroot()
    coords = {j.get('id'): (float(j.get('x')),float(j.get('y'))) for j in root.findall('junction')}
    edges = {(e.get('from'),e.get('to')):e.get('id') for e in root.findall('edge') if e.get('from')}
    hops = np.full((9,9), np.inf)
    np.fill_diagonal(hops,0)
    for a,b in edges:
        hops[NODES.index(a),NODES.index(b)] = 1
    for k in range(9):
        hops = np.minimum(hops,hops[:,k,None]+hops[None,k,:])
    return np.array([coords[n] for n in NODES]), edges, hops


def write_routes(path, edges):
    routes = ET.Element('routes')
    ET.SubElement(routes,'vType',id='car',vClass='passenger',maxSpeed='9.0',speedFactor='1.0',speedDev='0.08')
    for i,seq in enumerate(FLOWS):
        ids = [edges[NODES[a],NODES[b]] for a,b in zip(seq,seq[1:])]
        ET.SubElement(routes,'route',id=f'r{i}',edges=' '.join(ids))
    for i in range(6):
        # Flows 0 and 4 share the first single-lane road on this map.
        ET.SubElement(routes,'flow',id=f'f_{i}',type='car',route=f'r{i}',begin='0',end=str(SECONDS),
                      period=str(PERIOD),departPos='16' if i==0 else '5.1',departSpeed='0')
    ET.indent(routes)
    ET.ElementTree(routes).write(path,encoding='utf-8',xml_declaration=True)


def dump(path, obj):
    with path.open('wb') as f:
        pickle.dump(obj,f,protocol=4)


def convert(fcd, out, pred, points):
    # Keep each vehicle ID shared across its per-second records.
    per_car = {}
    times, episodes, counts = {}, {}, []
    with (out/'vehicle_simulation.csv').open('w',newline='') as a, (out/'vehicle_edge_distance.csv').open('w',newline='') as b:
        positions, distances = csv.writer(a), csv.writer(b)
        positions.writerow(['time','vehicle_id','pos_x','pos_y'])
        distances.writerow(['time','vehicle_id','edge_id','distance'])
        for _,step in ET.iterparse(fcd):
            if step.tag!='timestep':
                continue
            t=int(float(step.get('time')))+1
            if t!=len(counts)+1 or not len(step):
                raise ValueError(f'Invalid simulation step {t}')
            ids=[c.get('id') for c in step]
            if len(ids)!=len(set(ids)):
                raise ValueError(f'Duplicate vehicle at {t}')
            xy=np.array([(float(c.get('x')),float(c.get('y'))) for c in step])
            if not np.isfinite(xy).all():
                raise ValueError('Non-finite position')
            d=np.linalg.norm(xy[:,None,:]-points[None,:,:],axis=2)
            assigned={}
            current=[]
            for vid,p,j,dist in zip(ids,xy.tolist(),d.argmin(axis=1).tolist(),d.min(axis=1).tolist()):
                start,track,vid=per_car.setdefault(vid,(t,[],vid))
                if start+len(track)!=t:
                    raise ValueError(f'Interrupted trace for {vid}')
                track.append(p)
                current.append(vid)
                edge=f'J{j}'
                assigned.setdefault(edge,[]).append(vid)
                positions.writerow([float(t),vid,*p])
                distances.writerow([float(t),vid,edge,dist])
            times[t]=current
            counts.append(len(ids))
            # Match reference start times 1, 61, ..., 35881. Keep full 10h in both CSVs.
            if t<=SECONDS-60:
                episodes.setdefault(1+60*((t-1)//60),[]).append(assigned)
            step.clear()
    if len(counts)!=SECONDS or len(per_car)!=12000 or len(episodes)!=599 or any(len(e)!=60 for e in episodes.values()):
        raise ValueError('Incomplete 10-hour dataset')
    dump(out/'simulation_sequences.pkl',episodes)
    dump(pred/'time_vehicle.pkl',times)
    # Fixed Sunday origin (2026-12-13) for the reference second/minute/hour/weekday features.
    t=np.arange(SECONDS+1)
    marks=np.column_stack((t%60/59,t//60%60/59,t//3600%24/23,np.ones_like(t)))-.5
    trajectories={vid:dict(start_time=start,trajectory=np.asarray(track),
                            time_features=marks[start:start+len(track)])
                  for vid,(start,track,_) in per_car.items()}
    dump(pred/'vehicle_trajectory.pkl',trajectories)
    return dict(vehicles=len(per_car),rows=sum(counts),seconds=len(counts),episodes=len(episodes),
                active_min=min(counts),active_max=max(counts),active_mean=float(np.mean(counts)),
                hourly_means=np.mean(np.reshape(counts,(10,3600)),axis=1).tolist(),
                observed_seconds_per_vehicle=sum(counts)/len(per_car),
                valid_32_plus_8_windows=sum(max(len(track)-39,0) for _,track,_ in per_car.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data')
    args=parser.parse_args()
    target=args.output/'sumo/data/3-3-grid'
    prediction=args.output/'st_prediction/trajectory_data/3-3-grid/10h'
    if target.exists() or prediction.exists():
        parser.error('Output exists. Use --output with a fresh directory.')
    args.output.mkdir(parents=True,exist_ok=True)
    points,edges,hops=geometry()
    with tempfile.TemporaryDirectory(dir=args.output) as folder:
        work=Path(folder)
        grid=work/'grid'
        out=grid/'10h'
        out.mkdir(parents=True)
        pred=work/'prediction'
        pred.mkdir()
        with (grid/'edge_position.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['edge_id','edge_pos_x','edge_pos_y'])
            w.writerows((f'J{i}',x,y) for i,(x,y) in enumerate(points))
        dump(grid/'shortest_paths.pkl',hops)
        routes=out/'grid.rou.xml'
        write_routes(routes,edges)
        fcd=work/'fcd.xml'
        result=subprocess.run(['sumo','-n',str(NET),'-r',str(routes),'--seed',str(SEED),
            '--end',str(SECONDS),'--step-length','1','--precision','6','--no-step-log',
            '--duration-log.statistics','--fcd-output',str(fcd)],check=True,text=True,capture_output=True)
        print(result.stdout,result.stderr[:800],flush=True)
        stats=convert(fcd,out,pred,points)
        stats.update(seed=SEED,network_sha256=hashlib.sha256(NET.read_bytes()).hexdigest(),
                     node_mapping={f'J{i}':n for i,n in enumerate(NODES)},sumo_log=result.stdout,
                     warnings=result.stderr,period_seconds=PERIOD,calendar_origin='2026-12-13')
        (out/'generation.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
        target.parent.mkdir(parents=True,exist_ok=True)
        prediction.parent.mkdir(parents=True,exist_ok=True)
        grid.rename(target)
        pred.rename(prediction)
        print(stats['vehicles'],stats['rows'],stats['hourly_means'])


if __name__=='__main__':
    main()
