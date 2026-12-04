#!/usr/bin/env python3
"""根据JSON设计配置生成以米为单位的场景A 3×3 SUMO路网。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "network_config.json"


def make_edge(edge_id: str, source: str, target: str, lanes: int, speed: float, width: float) -> ET.Element:
    return ET.Element(
        "edge",
        {
            "id": edge_id,
            "from": source,
            "to": target,
            "priority": "1",
            "numLanes": str(lanes),
            "speed": f"{speed:.10f}",
            "width": f"{width:.3f}",
        },
    )


def write_xml(root: ET.Element, destination: Path) -> None:
    ET.indent(root, space="    ")
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the scenario A 3x3 SUMO network.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "network",
        help="empty directory for the generated .nod.xml, .edg.xml, and .net.xml files",
    )
    args = parser.parse_args()
    network_dir = args.output_dir.resolve()
    network_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    spacing = float(cfg["grid"]["intersection_spacing_m"])
    origin_x, origin_y = map(float, cfg["grid"]["node_origin_xy_m"])
    rows = int(cfg["grid"]["rows"])
    cols = int(cfg["grid"]["columns"])
    lane_count = int(cfg["roads"]["lanes_per_direction"])
    lane_width = float(cfg["roads"]["lane_width_m"])
    speed = float(cfg["roads"]["speed_limit_mps"])
    if rows != 3 or cols != 3 or spacing <= 0 or lane_count < 1 or lane_width <= 0 or speed <= 0:
        raise ValueError("Scenario A requires a positive-spacing 3x3 grid and positive road parameters.")

    node_path = network_dir / "scenario_A.nod.xml"
    edge_path = network_dir / "scenario_A.edg.xml"
    net_path = network_dir / "scenario_A.net.xml"
    outputs = (node_path, edge_path, net_path)
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing scenario files: " + ", ".join(existing))

    nodes = ET.Element("nodes")
    for r in range(rows):
        for c in range(cols):
            ET.SubElement(
                nodes,
                "node",
                {
                    "id": f"J{r}{c}",
                    "x": f"{origin_x + c * spacing:.3f}",
                    "y": f"{origin_y + r * spacing:.3f}",
                    "type": "priority",
                },
            )

    edges = ET.Element("edges")
    for r in range(rows):
        for c in range(cols - 1):
            a, b = f"J{r}{c}", f"J{r}{c + 1}"
            edges.append(make_edge(f"H_r{r}_c{c}_c{c+1}_E", a, b, lane_count, speed, lane_width))
            edges.append(make_edge(f"H_r{r}_c{c+1}_c{c}_W", b, a, lane_count, speed, lane_width))
    for c in range(cols):
        for r in range(rows - 1):
            a, b = f"J{r}{c}", f"J{r + 1}{c}"
            edges.append(make_edge(f"V_c{c}_r{r}_r{r+1}_N", a, b, lane_count, speed, lane_width))
            edges.append(make_edge(f"V_c{c}_r{r+1}_r{r}_S", b, a, lane_count, speed, lane_width))

    write_xml(nodes, node_path)
    write_xml(edges, edge_path)

    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        raise EnvironmentError("SUMO_HOME is not set; source .nod.xml and .edg.xml were written.")
    netconvert = Path(sumo_home) / "bin" / ("netconvert.exe" if os.name == "nt" else "netconvert")
    if not netconvert.exists():
        raise FileNotFoundError(f"netconvert was not found at {netconvert}")

    command = [
        str(netconvert),
        "--node-files", str(node_path),
        "--edge-files", str(edge_path),
        "--output-file", str(net_path),
        "--default.lanewidth", f"{lane_width:.3f}",
        "--offset.disable-normalization",
        "--no-turnarounds",
    ]
    subprocess.run(command, check=True)
    print(f"Generated {node_path.name}, {edge_path.name}, and {net_path.name} using {netconvert}.")


if __name__ == "__main__":
    main()
