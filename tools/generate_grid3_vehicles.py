"""Generate only the project's SUMO 3x3 traffic, in the DHMA input layout."""
import argparse
import csv
import hashlib
import json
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


def network_edges():
    root = ET.parse(NET).getroot()
    return {(edge.get('from'), edge.get('to')): edge.get('id')
            for edge in root.findall('edge') if edge.get('from')}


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


def convert(fcd, out):
    counts = []
    tracks = {}
    with (out / 'vehicle_simulation.csv').open('w', newline='', encoding='utf-8') as stream:
        positions = csv.writer(stream)
        positions.writerow(['time', 'vehicle_id', 'pos_x', 'pos_y'])
        for _, step in ET.iterparse(fcd):
            if step.tag != 'timestep':
                continue
            t = int(float(step.get('time'))) + 1
            ids = set()
            if t != len(counts) + 1 or not len(step):
                raise ValueError(f'Invalid simulation step {t}')
            for car in step:
                vid = car.get('id')
                if not vid or vid in ids:
                    raise ValueError(f'Empty or duplicate vehicle at {t}')
                ids.add(vid)
                last, samples = tracks.get(vid, (t - 1, 0))
                if last + 1 != t:
                    raise ValueError(f'Interrupted trace for {vid}')
                tracks[vid] = (t, samples + 1)
                x, y = float(car.get('x')), float(car.get('y'))
                if not np.isfinite([x, y]).all():
                    raise ValueError('Non-finite position')
                positions.writerow([float(t), vid, x, y])
            counts.append(len(ids))
            step.clear()
    if len(counts) != SECONDS or len(tracks) != 12000:
        raise ValueError('Incomplete 10-hour dataset')
    return dict(vehicles=len(tracks), rows=sum(counts), seconds=len(counts),
                active_min=min(counts), active_max=max(counts), active_mean=float(np.mean(counts)),
                hourly_means=np.mean(np.reshape(counts, (10, 3600)), axis=1).tolist(),
                observed_seconds_per_vehicle=sum(counts)/len(tracks),
                valid_32_plus_8_windows=sum(max(samples-39, 0) for _, samples in tracks.values()))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data')
    args=parser.parse_args(argv)
    target=args.output/'sumo/data/3-3-grid'
    if target.exists() or target.is_symlink():
        parser.error('Output exists. Use --output with a fresh directory.')
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as folder:
        work = Path(folder)
        grid = work / 'grid'
        out = grid / '10h'
        out.mkdir(parents=True)
        routes=out/'grid.rou.xml'
        write_routes(routes, network_edges())
        fcd=work/'fcd.xml'
        result=subprocess.run(['sumo','-n',str(NET),'-r',str(routes),'--seed',str(SEED),
            '--end',str(SECONDS),'--step-length','1','--precision','6','--no-step-log',
            '--duration-log.statistics','--fcd-output',str(fcd)],check=True,text=True,capture_output=True)
        print(result.stdout,result.stderr[:800],flush=True)
        stats=convert(fcd, out)
        stats.update(seed=SEED,network_sha256=hashlib.sha256(NET.read_bytes()).hexdigest(),
                     node_mapping={f'J{i}':n for i,n in enumerate(NODES)},sumo_log=result.stdout,
                     warnings=result.stderr,period_seconds=PERIOD,calendar_origin='2026-12-13',
                     generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (out/'generation.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
        target.parent.mkdir(parents=True,exist_ok=True)
        grid.rename(target)
        print(stats['vehicles'],stats['rows'],stats['hourly_means'])


if __name__=='__main__':
    main()
