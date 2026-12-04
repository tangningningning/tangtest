from __future__ import annotations

import collections
import csv
import hashlib
import itertools
import json
import math
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT = Path(__file__).resolve()
ANALYSIS = SCRIPT.parents[1]
A1_10H = ANALYSIS.parent
SCENARIO = A1_10H.parents[1]
TRAJECTORY = A1_10H / "trajectories" / "vehicle_trajectories_10h.csv"
EVENTS = A1_10H / "statistics" / "vehicle_events.csv"
NET_XML = SCENARIO / "network" / "scenario_A.net.xml"
NOD_XML = SCENARIO / "network" / "scenario_A.nod.xml"
EDG_XML = SCENARIO / "network" / "scenario_A.edg.xml"
RSU_10H = A1_10H / "config" / "rsu_config_10h.json"
RSU_ORIGINAL = SCENARIO / "config" / "rsu_config.json"
NETWORK_CONFIG = SCENARIO / "config" / "network_config.json"
RUN_METADATA = A1_10H / "run_metadata.json"
SIM_SUMMARY = A1_10H / "statistics" / "simulation_summary.json"
VEHROUTE = A1_10H / "statistics" / "vehroute.xml"
TRAFFIC_REPORT = A1_10H / "reports" / "A1_10h车辆轨迹生成与质量核验报告.md"

OUT = ANALYSIS
COVERAGE = OUT / "coverage"
DWELL = OUT / "dwell"
TRAFFIC = OUT / "traffic"
FIGURES = OUT / "figures"
REPORTS = OUT / "reports"
FINAL_REPORT = A1_10H / "reports" / "A1_10h_300m_RSU覆盖与中心道路停车专项分析报告.md"

START = 601
END = 36600
DT = 1
RSU_RADIUS_M = 300.0
STOP_SPEED_MPS = 0.1
TARGET_EDGES = {"H_r1_c0_c1_E", "H_r1_c2_c1_W"}
J11_INCOMING = {
    "H_r1_c0_c1_E", "H_r1_c2_c1_W", "V_c1_r0_r1_N", "V_c1_r2_r1_S"
}
TRACE_FIELDS = {
    "time", "vehicle_id", "x", "y", "x_model2", "y_model2", "speed",
    "angle", "edge_id", "lane_id", "lane_position", "vehicle_type"
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, p):
    if not values:
        return None
    a = sorted(values)
    q = (len(a) - 1) * p
    lo = int(q)
    hi = min(lo + 1, len(a) - 1)
    return a[lo] + (a[hi] - a[lo]) * (q - lo)


def describe(values):
    values = list(values)
    if not values:
        return {"count": 0, "mean": None, "median": None, "p90": None, "p95": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "min": min(values),
        "max": max(values),
    }


def parse_shape(value):
    if not value:
        return []
    return [tuple(map(float, point.split(",")[:2])) for point in value.split()]


def project_to_shape(x, y, shape):
    best = None
    cumulative = 0.0
    total = sum(math.dist(a, b) for a, b in zip(shape[:-1], shape[1:]))
    for a, b in zip(shape[:-1], shape[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg = math.hypot(dx, dy)
        if seg == 0:
            continue
        u = max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / (seg * seg)))
        px, py = a[0] + u * dx, a[1] + u * dy
        residual = math.hypot(x - px, y - py)
        along = cumulative + u * seg
        if best is None or residual < best[1]:
            best = (along, residual)
        cumulative += seg
    if best is None:
        return 0.0, math.inf, total
    return best[0], best[1], total


def hour_of(time_s):
    return min(9, max(0, (time_s - START) // 3600))


def within_tol(a, b, tol=1e-5):
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


class Analyzer:
    def __init__(self):
        self.required = [TRAJECTORY, EVENTS, NET_XML, NOD_XML, EDG_XML, RSU_10H, RSU_ORIGINAL, NETWORK_CONFIG, RUN_METADATA, SIM_SUMMARY, VEHROUTE]
        missing = [str(p) for p in self.required if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing required A1_10h analysis input(s):\n- " + "\n- ".join(missing))
        for folder in (COVERAGE, DWELL, TRAFFIC, FIGURES, REPORTS):
            folder.mkdir(parents=True, exist_ok=True)
        self.check_output_not_overwritten()
        self.metadata = read_json(RUN_METADATA)
        self.sim_summary = read_json(SIM_SUMMARY)
        self.network_cfg = read_json(NETWORK_CONFIG)
        self.rsu_cfg = read_json(RSU_10H)
        self.original_rsu_cfg = read_json(RSU_ORIGINAL)
        self.load_network()
        self.load_events()
        self.rsu_ids = [str(r.get("id", r.get("rsu_id"))) for r in self.rsu_cfg.get("rsus", [])]
        self.rsus = self.rsu_cfg.get("rsus", [])
        self.rsu_xy = [(float(r["x_m"]), float(r["y_m"])) for r in self.rsus]
        self.shift = tuple(float(x) for x in self.rsu_cfg.get("sumo_to_model2_coordinate_shift_xy_m", []))
        self.validate_rsu_configs()
        self.init_statistics()

    def check_output_not_overwritten(self):
        allowed = {"scripts"}
        existing_files = [p for p in OUT.rglob("*") if p.is_file() and p.resolve() != SCRIPT.resolve()]
        unexpected = [p for p in OUT.iterdir() if p.is_dir() and p.name not in {"coverage", "dwell", "traffic", "figures", "reports", "scripts"}]
        if existing_files or unexpected:
            raise FileExistsError(f"Refusing to overwrite existing analysis outputs: {existing_files + unexpected}")

    def load_network(self):
        self.net_root = ET.parse(NET_XML).getroot()
        self.nod_root = ET.parse(NOD_XML).getroot()
        self.edg_root = ET.parse(EDG_XML).getroot()
        self.location = (self.net_root.find("location").attrib if self.net_root.find("location") is not None else {})
        self.net_edges = {}
        self.lanes = {}
        for edge in self.net_root.findall("edge"):
            eid = edge.get("id")
            internal = eid.startswith(":")
            items = []
            for lane in edge.findall("lane"):
                lid = lane.get("id")
                rec = {
                    "lane_id": lid,
                    "edge_id": eid,
                    "index": int(lane.get("index", "0")),
                    "length_m": float(lane.get("length", "0")),
                    "width_m": float(lane.get("width", "0")),
                    "speed_mps": float(lane.get("speed", "0")),
                    "shape": parse_shape(lane.get("shape", "")),
                }
                self.lanes[lid] = rec
                items.append(rec)
            self.net_edges[eid] = {
                "edge_id": eid,
                "from_node": edge.get("from", ""),
                "to_node": edge.get("to", ""),
                "priority": edge.get("priority", ""),
                "function": edge.get("function", ""),
                "internal": internal,
                "junction_id": eid[1:].split("_")[0] if internal else "",
                "lanes": items,
            }
        self.connections = []
        self.movements = {}
        self.connection_by_pair = {}
        for c in self.net_root.findall("connection"):
            a, b = c.get("from", ""), c.get("to", "")
            if a not in self.net_edges or b not in self.net_edges:
                continue
            if self.net_edges[a]["internal"] or self.net_edges[b]["internal"]:
                continue
            jid = self.net_edges[a]["to_node"] if self.net_edges[a]["to_node"] == self.net_edges[b]["from_node"] else ""
            row = {
                "junction_id": jid,
                "from_edge": a,
                "to_edge": b,
                "direction": c.get("dir", ""),
                "state": c.get("state", ""),
                "via": c.get("via", ""),
                "from_lane": c.get("fromLane", ""),
                "to_lane": c.get("toLane", ""),
            }
            self.connections.append(row)
            self.connection_by_pair[(a, b)] = row
            if jid == "J11":
                self.movements[(a, b)] = row
        self.junctions = {j.get("id"): dict(j.attrib) for j in self.net_root.findall("junction")}
        self.tl_logic = [dict(t.attrib) for t in self.net_root.findall("tlLogic")]
        self.external_edges = {eid: rec for eid, rec in self.net_edges.items() if not rec["internal"]}
        self.j11_in = sorted(e for e, info in self.external_edges.items() if info["to_node"] == "J11")
        self.j11_out = sorted(e for e, info in self.external_edges.items() if info["from_node"] == "J11")
        self.nod_nodes = {n.get("id"): (float(n.get("x")), float(n.get("y"))) for n in self.nod_root.findall("node")}
        self.net_junction_nodes = {
            j.get("id"): (float(j.get("x", "nan")), float(j.get("y", "nan")))
            for j in self.net_root.findall("junction") if j.get("type") != "internal"
        }

    def load_events(self):
        self.depart_time = {}
        self.depart_edge = {}
        self.arrive_time = {}
        self.teleport_start = {}
        self.teleport_end = {}
        self.active_end_ids = set()
        for row in csv.DictReader(EVENTS.open(encoding="utf-8-sig", newline="")):
            vid = row["vehicle_id"]
            kind = row["event_type"]
            try:
                t = float(row["time"])
            except (ValueError, TypeError):
                continue
            if kind == "departed":
                self.depart_time[vid] = t
                self.depart_edge[vid] = row.get("entry_edge", "")
            elif kind == "arrived":
                self.arrive_time[vid] = t
            elif kind == "teleport_start":
                self.teleport_start[vid] = t
            elif kind == "teleport_end":
                self.teleport_end[vid] = t
            elif kind == "simulation_end_active":
                self.active_end_ids.add(vid)

    def validate_rsu_configs(self):
        old = self.original_rsu_cfg.get("rsus", [])
        new = self.rsu_cfg.get("rsus", [])
        if len(new) != 9 or len(old) != 9 or len(set(self.rsu_ids)) != 9:
            raise ValueError("Expected 9 unique RSUs in both original and A1_10h configurations.")
        if not math.isclose(float(self.rsu_cfg.get("communication_radius_m", -1)), RSU_RADIUS_M, abs_tol=1e-9):
            raise ValueError("A1_10h RSU radius is not 300 m.")
        if not math.isclose(float(self.original_rsu_cfg.get("communication_radius_m", -1)), 260.0, abs_tol=1e-9):
            raise ValueError("Original RSU configuration is not the expected historical 260 m copy.")
        if self.shift != (3.5, 3.5):
            raise ValueError(f"Unexpected SUMO-to-model2 shift: {self.shift}")
        old_by_id = {str(r.get("id", r.get("rsu_id"))): r for r in old}
        errors = []
        for r in new:
            rid = str(r.get("id", r.get("rsu_id")))
            o = old_by_id.get(rid)
            if o is None:
                errors.append(f"{rid}: missing in original config")
                continue
            for key in ("x_m", "y_m", "junction_id"):
                if o.get(key) != r.get(key):
                    errors.append(f"{rid}: {key} changed")
            if not within_tol(float(r["model2_x_m"]), float(r["x_m"]) + self.shift[0]):
                errors.append(f"{rid}: model2_x_m shift mismatch")
            if not within_tol(float(r["model2_y_m"]), float(r["y_m"]) + self.shift[1]):
                errors.append(f"{rid}: model2_y_m shift mismatch")
        if errors:
            raise ValueError("RSU coordinate audit failed: " + "; ".join(errors))
        if set(self.nod_nodes) != set(self.net_junction_nodes):
            raise ValueError("scenario_A.nod.xml node IDs do not match non-internal junction IDs in scenario_A.net.xml.")
        coordinate_mismatches = [
            node_id for node_id, node_xy in self.nod_nodes.items()
            if any(not within_tol(a, b, tol=1e-5) for a, b in zip(node_xy, self.net_junction_nodes[node_id]))
        ]
        if coordinate_mismatches:
            raise ValueError("Node/junction coordinate mismatch between .nod.xml and .net.xml: " + ", ".join(coordinate_mismatches))

    def init_statistics(self):
        nrsu = len(self.rsu_ids)
        self.rsu_vehicle_ids = [set() for _ in range(nrsu)]
        self.rsu_only_vehicle_ids = [set() for _ in range(nrsu)]
        self.hour_rsu_vehicle_ids = [[set() for _ in range(nrsu)] for _ in range(10)]
        self.rsu_vehicle_samples = [0] * nrsu
        self.rsu_max_per_second = [0] * nrsu
        self.rsu_exclusive_samples = [0] * nrsu
        self.rsu_coverage_per_hour = [[0] * nrsu for _ in range(10)]
        self.reach_multiplicity = collections.Counter()
        self.hour_multiplicity = [collections.Counter() for _ in range(10)]
        self.combo_samples = collections.Counter()
        self.combo_vehicle_ids = collections.defaultdict(set)
        self.pair_stats = {}
        for i, j in itertools.combinations(range(nrsu), 2):
            self.pair_stats[(i, j)] = {"both_samples": 0, "both_ids": set(), "left_samples": 0, "right_samples": 0, "max_per_second": 0, "hour_samples": [0] * 10}
        self.hour_active_samples = [0] * 10
        self.hourly_reach = [collections.Counter() for _ in range(10)]
        self.vehicle_ever_ids = set()
        self.vehicle_ever_with_rsu = set()
        self.vehicle_reach_ids = [set() for _ in range(nrsu)]
        self.vehicle_no_rsu_ids = set()
        self.vehicle_no_rsu_seconds = collections.Counter()
        self.vehicle_reach_counts = collections.Counter()
        self.uncovered_open = {}
        self.uncovered_episodes = []
        self.reach_changes = 0
        self.reach_changes_by_hour = [0] * 10
        self.reach_transition_counts = collections.Counter()
        self.set_episode_spans = collections.defaultdict(list)
        self.state_episode_count = 0
        self.dwell_open = {}
        self.dwell_episodes = []
        self.dwell_censor_by_rsu_reason = collections.Counter()
        self.stop_open = {}
        self.stop_episodes = []
        self.stop_sample_count = collections.Counter()
        self.stop_sample_near25 = collections.Counter()
        self.stop_sample_near50 = collections.Counter()
        self.stop_positions = []
        self.stop_sample_hour = collections.Counter()
        self.stop_max_residual = 0.0
        self.stop_max_lane_distance_mismatch = 0.0
        self.edge_hour = {
            eid: [
                {"occupancy_samples": 0, "stopped_samples": 0, "speed_sum": 0.0, "vehicle_ids": set(), "max_per_second": 0, "entries": 0, "exits": 0, "visit_spans": [], "visit_stop_samples": 0}
                for _ in range(10)
            ]
            for eid in self.external_edges
        }
        self.edge_entries_per_second = collections.Counter()
        self.edge_exits_per_second = collections.Counter()
        self.entry_exit_source = collections.Counter()
        self.target_visit_open = {}
        self.pending_target_visit = {}
        self.target_visits = []
        self.j11_observed_movements = collections.Counter()
        self.current_j11_approach = {}
        self.route_movements = collections.Counter()
        self.route_edge_counts = collections.Counter()
        self.route_vehicle_count = 0
        self.trajectory_rows = 0
        self.times_seen = []
        self.previous = {}
        self.last_time = None
        self.audit = {
            "rows": 0,
            "duplicate_vehicle_time": 0,
            "nonfinite_numeric": 0,
            "coordinate_shift_errors": 0,
            "time_order_errors": 0,
            "missing_vehicle_id": 0,
            "empty_edge_or_lane": 0,
            "min_xy": [math.inf, math.inf],
            "max_xy": [-math.inf, -math.inf],
            "min_model2_xy": [math.inf, math.inf],
            "max_model2_xy": [-math.inf, -math.inf],
        }
        self.cell_size = 4.0
        bounds = self.network_cfg["grid"]["road_surface_bounds_xy_m"]
        self.xmin, self.ymin = map(float, bounds[0])
        self.xmax, self.ymax = map(float, bounds[1])
        self.nx = int(math.ceil((self.xmax - self.xmin) / self.cell_size))
        self.ny = int(math.ceil((self.ymax - self.ymin) / self.cell_size))
        self.spatial_samples = np.zeros((self.ny, self.nx), dtype=np.uint64)
        self.spatial_multicover = np.zeros((self.ny, self.nx), dtype=np.uint64)
        self.mean_speed_sum = 0.0
        self.speed_samples = 0

    def open_outputs(self):
        self.reach_file = (COVERAGE / "vehicle_rsu_reachability_300m.csv").open("w", newline="", encoding="utf-8-sig")
        self.rsu_sec_file = (COVERAGE / "rsu_vehicle_coverage_per_second_300m.csv").open("w", newline="", encoding="utf-8-sig")
        self.change_file = (COVERAGE / "vehicle_reachable_set_changes_300m.csv").open("w", newline="", encoding="utf-8-sig")
        self.uncovered_file = (COVERAGE / "vehicle_uncovered_episodes_300m.csv").open("w", newline="", encoding="utf-8-sig")
        self.rtw = csv.DictWriter(self.reach_file, fieldnames=["time", "vehicle_id", "x_sumo", "y_sumo", "x_model2", "y_model2", "nearest_rsu_id", "nearest_rsu_distance_m", "reachable_rsu_count", "reachable_rsu_ids"])
        self.rsw = csv.DictWriter(self.rsu_sec_file, fieldnames=["time", "hour_index", "rsu_id", "covered_active_vehicle_count"])
        self.rsu_sec_writer = self.rsw
        self.cw = csv.DictWriter(self.change_file, fieldnames=["time", "vehicle_id", "previous_reachable_rsu_ids", "current_reachable_rsu_ids", "added_rsu_ids", "removed_rsu_ids", "previous_state_start_time", "previous_state_last_time", "previous_state_sample_count", "previous_state_sample_span_s", "hour_index"])
        self.uw = csv.DictWriter(self.uncovered_file, fieldnames=["vehicle_id", "start_time", "end_time", "sample_count", "sample_span_s", "end_reason", "right_censored"])
        for writer in (self.rtw, self.rsw, self.cw, self.uw):
            writer.writeheader()

    def write_uncovered(self, vid, state, end_reason, right_censored=False):
        self.uw.writerow({
            "vehicle_id": vid,
            "start_time": state["start"],
            "end_time": state["last"],
            "sample_count": state["count"],
            "sample_span_s": state["last"] - state["start"],
            "end_reason": end_reason,
            "right_censored": int(right_censored),
        })
        self.uncovered_episodes.append({**state, "vehicle_id": vid, "end_reason": end_reason, "right_censored": right_censored})

    def emit_dwell(self, vid, ridx, ep, reason, right_censored=False, network_exit_time=None):
        row = {
            "vehicle_id": vid,
            "rsu_id": self.rsu_ids[ridx],
            "start_time": ep["start"],
            "end_time": ep["last"],
            "sample_count": ep["count"],
            "dwell_span_s": ep["last"] - ep["start"],
            "sample_equivalent_s": ep["count"] * DT,
            "start_distance_m": f"{ep['start_distance']:.6f}",
            "end_distance_m": f"{ep['last_distance']:.6f}",
            "left_censored": int(ep["left_censored"]),
            "right_censored": int(right_censored),
            "censoring_reason": reason,
            "network_exit_time": "" if network_exit_time is None else network_exit_time,
        }
        self.dwell_episodes.append(row)
        self.dwell_censor_by_rsu_reason[(self.rsu_ids[ridx], reason)] += 1

    def emit_stop(self, vid, ep, reason, right_censored=False, arrival_time=None):
        values = ep["distance_to_j11"]
        row = {
            "vehicle_id": vid,
            "edge_id": ep["edge_id"],
            "lane_id": ep["lane_id"],
            "junction_id": "J11",
            "stop_start_time": ep["start"],
            "stop_end_time": ep["last"],
            "sample_count": ep["count"],
            "stop_sample_span_s": ep["last"] - ep["start"],
            "sample_equivalent_s": ep["count"] * DT,
            "mean_stopped_speed_mps": ep["speed_sum"] / ep["count"],
            "lane_position_start_m": f"{ep['lane_pos_first']:.6f}",
            "lane_position_end_m": f"{ep['lane_pos_last']:.6f}",
            "median_lane_position_m": f"{statistics.median(ep['lane_pos_values']):.6f}",
            "median_distance_to_J11_m": f"{statistics.median(values):.6f}",
            "min_distance_to_J11_m": f"{min(values):.6f}",
            "max_distance_to_J11_m": f"{max(values):.6f}",
            "max_centerline_residual_m": f"{ep['max_residual']:.9f}",
            "left_boundary_censored_or_possible": int(ep["left_boundary"]),
            "right_censored": int(right_censored),
            "end_reason": reason,
            "network_arrival_time": "" if arrival_time is None else arrival_time,
        }
        self.stop_episodes.append(row)

    def close_visit(self, vid, visit, exit_time, exit_reason, next_edge="", exit_lower="", exit_upper=""):
        eid = visit["edge_id"]
        if eid not in self.external_edges:
            return
        hr = hour_of(max(START, min(END, visit["start"])))
        data = self.edge_hour[eid][hr]
        span = visit["last"] - visit["start"]
        data["visit_spans"].append(span)
        data["visit_stop_samples"] += visit["stopped"]
        if eid in self.j11_in:
            row = {
                "vehicle_id": vid,
                "edge_id": eid,
                "junction_id": "J11",
                "target_05_or_06": int(eid in TARGET_EDGES),
                "entry_time": visit["start"],
                "entry_time_lower": visit["entry_lower"],
                "entry_time_upper": visit["entry_upper"],
                "entry_time_source": visit["entry_source"],
                "last_sample_time": visit["last"],
                "sample_count": visit["count"],
                "traversal_sample_span_s": span,
                "sample_equivalent_s": visit["count"] * DT,
                "mean_speed_mps": visit["speed_sum"] / visit["count"],
                "stopped_sample_count": visit["stopped"],
                "stopped_sample_fraction": visit["stopped"] / visit["count"],
                "lane_position_start_m": f"{visit['lane_pos_first']:.6f}",
                "lane_position_end_m": f"{visit['lane_pos_last']:.6f}",
                "median_distance_to_J11_m": "" if not visit["distance_to_j11"] else f"{statistics.median(visit['distance_to_j11']):.6f}",
                "exit_time": exit_time,
                "exit_time_lower": exit_lower,
                "exit_time_upper": exit_upper,
                "exit_time_source": exit_reason,
                "next_external_edge": next_edge,
                "turn_at_J11": "",
            }
            if next_edge and (eid, next_edge) in self.movements:
                row["turn_at_J11"] = self.movements[(eid, next_edge)]["direction"]
            elif eid in self.j11_in and exit_reason == "entered_J11_internal" and next_edge:
                if (eid, next_edge) in self.movements:
                    row["turn_at_J11"] = self.movements[(eid, next_edge)]["direction"]
            if exit_reason == "entered_J11_internal" and not next_edge:
                self.pending_target_visit[vid] = row
            else:
                self.target_visits.append(row)

    def start_visit(self, vid, eid, t, row, previous, departed_now):
        source, lower, upper = "sampled_edge_transition", t - 1, t
        if departed_now and self.depart_edge.get(vid) == eid:
            source, lower, upper = "SUMO_departed_event", self.depart_time[vid], self.depart_time[vid]
        elif t == START and previous is None:
            source, lower, upper = "observation_start_boundary", "", ""
        visit = {
            "edge_id": eid,
            "start": t,
            "last": t,
            "count": 1,
            "speed_sum": float(row["speed"]),
            "stopped": int(float(row["speed"]) < STOP_SPEED_MPS),
            "lane_pos_first": float(row["lane_position"]),
            "lane_pos_last": float(row["lane_position"]),
            "distance_to_j11": [],
            "entry_source": source,
            "entry_lower": lower,
            "entry_upper": upper,
        }
        if eid in self.j11_in:
            lane_id = row["lane_id"]
            lane = self.lanes.get(lane_id)
            if lane:
                visit["distance_to_j11"].append(max(0.0, lane["length_m"] - float(row["lane_position"])))
        return visit

    def process_vehicle_transitions(self, t, rows, current, current_reach):
        hour = hour_of(t)
        flow_in_t = collections.Counter()
        flow_out_t = collections.Counter()
        for vid, row in current.items():
            edge, speed = row["edge_id"], row["speed"]
            prev = self.previous.get(vid)
            prev_valid = prev is not None and prev["time"] == t - DT
            departed_now = math.isclose(self.depart_time.get(vid, -999999), t, abs_tol=1e-8)
            if departed_now:
                origin = self.depart_edge.get(vid, "")
                if origin in self.external_edges:
                    self.edge_hour[origin][hour]["entries"] += 1
                    self.edge_entries_per_second[(t, origin)] += 1
                    flow_in_t[origin] += 1
                    self.entry_exit_source[(origin, "entry", "SUMO_departed_event")] += 1

            if prev_valid:
                old_edge = prev["edge_id"]
                if old_edge != edge:
                    if old_edge in self.external_edges:
                        self.edge_hour[old_edge][hour]["exits"] += 1
                        self.edge_exits_per_second[(t, old_edge)] += 1
                        flow_out_t[old_edge] += 1
                        self.entry_exit_source[(old_edge, "exit", "sampled_edge_transition")] += 1
                    if edge in self.external_edges:
                        self.edge_hour[edge][hour]["entries"] += 1
                        self.edge_entries_per_second[(t, edge)] += 1
                        flow_in_t[edge] += 1
                        self.entry_exit_source[(edge, "entry", "sampled_edge_transition")] += 1
                pending_approach = prev.get("j11_pending_approach", "")
                old_junction = self.net_edges.get(old_edge, {}).get("junction_id", "") if old_edge.startswith(":") else ""
                if old_edge in self.j11_in and edge.startswith(":") and old_junction == "J11":
                    pending_approach = old_edge
                if edge in self.external_edges and edge != old_edge and pending_approach:
                    if (pending_approach, edge) in self.movements:
                        self.j11_observed_movements[(pending_approach, edge)] += 1
                        held = self.pending_target_visit.pop(vid, None)
                        if held is not None:
                            held["next_external_edge"] = edge
                            held["turn_at_J11"] = self.movements[(pending_approach, edge)]["direction"]
                            held["exit_time"] = t
                            held["exit_time_lower"] = prev["time"]
                            held["exit_time_upper"] = t
                            self.target_visits.append(held)
                    pending_approach = ""
            else:
                pending_approach = ""

            # 外部道路通行按观测道路身份统计，同时保留内部路口车道信息。
            if edge in self.external_edges:
                visit = self.target_visit_open.get(vid)
                if visit is not None and visit["edge_id"] != edge:
                    self.close_visit(vid, visit, t, "sampled_transition_to_next_external_edge", edge, visit["last"], t)
                    del self.target_visit_open[vid]
                if vid not in self.target_visit_open:
                    self.target_visit_open[vid] = self.start_visit(vid, edge, t, row, prev if prev_valid else None, departed_now)
                else:
                    visit = self.target_visit_open[vid]
                    visit["last"] = t
                    visit["count"] += 1
                    visit["speed_sum"] += speed
                    visit["stopped"] += int(speed < STOP_SPEED_MPS)
                    visit["lane_pos_last"] = row["lane_position"]
                    if edge in self.j11_in:
                        lane = self.lanes.get(row["lane_id"])
                        if lane:
                            visit["distance_to_j11"].append(max(0.0, lane["length_m"] - row["lane_position"]))
            elif prev_valid and prev["edge_id"] in self.external_edges:
                visit = self.target_visit_open.pop(vid, None)
                if visit is not None:
                    self.close_visit(vid, visit, t, "entered_J11_internal" if edge.startswith(":J11_") else "entered_internal_connector", "", visit["last"], t)

            # 车辆经过J11内部车道时保持入口方向身份。
            if edge.startswith(":J11_"):
                if not pending_approach and prev_valid and prev["edge_id"] in self.j11_in:
                    pending_approach = prev["edge_id"]
            else:
                if edge in self.external_edges:
                    pending_approach = ""

            current[vid]["j11_pending_approach"] = pending_approach
            if prev_valid and prev["edge_id"] in self.j11_in and edge.startswith(":J11_"):
                self.current_j11_approach[vid] = prev["edge_id"]
            elif edge.startswith(":J11_") and vid in self.current_j11_approach:
                pass
            elif edge in self.external_edges:
                approach = self.current_j11_approach.pop(vid, "")
                if approach and (approach, edge) in self.movements and not prev_valid:
                    self.j11_observed_movements[(approach, edge)] += 1
                    held = self.pending_target_visit.pop(vid, None)
                    if held is not None:
                        held["next_external_edge"] = edge
                        held["turn_at_J11"] = self.movements[(approach, edge)]["direction"]
                        held["exit_time"] = t
                        self.target_visits.append(held)

        # 驶出路网的时刻已知；精确穿越RSU或道路边界的时刻仅能确定在采样区间内。
        for vid, prev in list(self.previous.items()):
            if prev["time"] != t - DT or vid in current:
                continue
            if int(round(self.arrive_time.get(vid, -999999))) == t:
                eid = prev["edge_id"]
                if eid in self.external_edges:
                    self.edge_hour[eid][hour]["exits"] += 1
                    self.edge_exits_per_second[(t, eid)] += 1
                    flow_out_t[eid] += 1
                    self.entry_exit_source[(eid, "exit", "SUMO_arrived_event")] += 1
                visit = self.target_visit_open.pop(vid, None)
                if visit is not None:
                    self.close_visit(vid, visit, t, "SUMO_arrived_event_within_next_step", "<network_exit>", visit["last"], t)
                held = self.pending_target_visit.pop(vid, None)
                if held is not None:
                    held["exit_time"] = t
                    held["exit_time_lower"] = prev["time"]
                    held["exit_time_upper"] = t
                    held["exit_time_source"] = "SUMO_arrived_event_after_J11_approach"
                    held["next_external_edge"] = "<network_exit>"
                    self.target_visits.append(held)
            else:
                visit = self.target_visit_open.pop(vid, None)
                if visit is not None:
                    self.close_visit(vid, visit, "", "unexplained_disappearance", "", "", "")
                held = self.pending_target_visit.pop(vid, None)
                if held is not None:
                    held["exit_time_source"] = "unexplained_disappearance_after_approach"
                    self.target_visits.append(held)
            self.current_j11_approach.pop(vid, None)
        return flow_in_t, flow_out_t

    def close_state_and_uncovered(self, vid, prev, reason):
        if prev.get("state_start") is not None:
            self.set_episode_spans[prev["reach_ids"]].append(prev["time"] - prev["state_start"])
            self.state_episode_count += 1
        if vid in self.uncovered_open:
            state = self.uncovered_open.pop(vid)
            self.write_uncovered(vid, state, reason, right_censored=reason == "observation_end")
        for ridx in prev.get("reach_ids", ()):
            ep = self.dwell_open.pop((vid, ridx), None)
            if ep:
                if reason == "observation_end":
                    self.emit_dwell(vid, ridx, ep, "observation_end_right_censored", True)
                elif reason == "SUMO_arrived_event":
                    self.emit_dwell(vid, ridx, ep, "network_exit_interval_censored", False, self.arrive_time.get(vid))
                elif reason == "teleport_start":
                    self.emit_dwell(vid, ridx, ep, "teleport_interval_censored", False)
                else:
                    self.emit_dwell(vid, ridx, ep, "unexplained_disappearance", False)
        stop = self.stop_open.pop(vid, None)
        if stop:
            if reason == "observation_end":
                self.emit_stop(vid, stop, "observation_end_right_censored", True)
            elif reason == "SUMO_arrived_event":
                self.emit_stop(vid, stop, "SUMO_arrived_event_after_last_stop_sample", False, self.arrive_time.get(vid))
            elif reason == "teleport_start":
                self.emit_stop(vid, stop, "teleport_start_after_last_stop_sample", False)
            else:
                self.emit_stop(vid, stop, "vehicle_disappeared_without_arrival_event", False)
        visit = self.target_visit_open.pop(vid, None)
        if visit:
            if reason == "observation_end":
                self.close_visit(vid, visit, "", "observation_end_right_censored")
            elif reason == "SUMO_arrived_event":
                self.close_visit(vid, visit, self.arrive_time.get(vid, ""), "SUMO_arrived_event_within_next_step", "<network_exit>", visit["last"], self.arrive_time.get(vid, ""))
            else:
                self.close_visit(vid, visit, "", reason)
        held = self.pending_target_visit.pop(vid, None)
        if held:
            held["exit_time_source"] = reason + "_after_J11_approach"
            self.target_visits.append(held)
        self.current_j11_approach.pop(vid, None)

    def record_stop_sample(self, t, vid, raw, x, y, speed, lane_pos, hour):
        lane_id = raw["lane_id"]
        lane = self.lanes.get(lane_id)
        if not lane:
            along, residual, shape_length = 0.0, math.inf, 0.0
            distance_j11 = max(0.0, lane_pos)
        else:
            along, residual, shape_length = project_to_shape(x, y, lane["shape"])
            distance_j11 = max(0.0, lane["length_m"] - lane_pos)
            self.stop_max_lane_distance_mismatch = max(self.stop_max_lane_distance_mismatch, abs((lane["length_m"] - lane_pos) - (shape_length - along)))
        self.stop_max_residual = max(self.stop_max_residual, residual if math.isfinite(residual) else 0.0)
        eid = raw["edge_id"]
        self.stop_sample_count[eid] += 1
        self.stop_sample_hour[(eid, hour)] += 1
        self.stop_sample_near25[eid] += int(distance_j11 <= 25)
        self.stop_sample_near50[eid] += int(distance_j11 <= 50)
        self.stop_positions.append({
            "time": t,
            "hour_index": hour + 1,
            "vehicle_id": vid,
            "edge_id": eid,
            "lane_id": lane_id,
            "speed_mps": speed,
            "x_sumo": x,
            "y_sumo": y,
            "lane_position_m": lane_pos,
            "distance_to_J11_m": distance_j11,
            "centerline_residual_m": residual,
        })

    def write_target_second_rows(self, t, hour, edge_counts, edge_stops, edge_speed_sum, flow_in_t, flow_out_t):
        if not hasattr(self, "target_second_rows"):
            self.target_second_rows = []
        for eid in sorted(self.j11_in):
            n = edge_counts[eid]
            self.target_second_rows.append({
                "time": t,
                "hour_index": hour + 1,
                "edge_id": eid,
                "target_05_or_06": int(eid in TARGET_EDGES),
                "active_vehicle_count": n,
                "stopped_vehicle_count": edge_stops[eid],
                "mean_speed_mps": "" if n == 0 else edge_speed_sum[eid] / n,
                "stopped_sample_share": "" if n == 0 else edge_stops[eid] / n,
                "entered_edge_count": flow_in_t[eid],
                "left_edge_count": flow_out_t[eid],
                "lane_length_m": self.external_edges[eid]["lanes"][0]["length_m"],
                "lane_count": len(self.external_edges[eid]["lanes"]),
                "speed_limit_mps": self.external_edges[eid]["lanes"][0]["speed_mps"],
            })

    def update_reach_and_dwell(self, t, current, current_reach):
        for vid, row in current.items():
            reach = current_reach[vid]
            prev = self.previous.get(vid)
            prev_valid = prev is not None and prev["time"] == t - DT
            prev_reach = prev["reach_ids"] if prev_valid else ()
            state_start = prev.get("state_start", t) if prev_valid and prev_reach == reach else t
            state_count = prev.get("state_count", 0) + 1 if prev_valid and prev_reach == reach else 1
            if prev_valid and prev_reach != reach:
                old_state_start = prev.get("state_start", prev["time"])
                old_state_count = prev.get("state_count", 1)
                self.set_episode_spans[prev_reach].append(prev["time"] - old_state_start)
                self.state_episode_count += 1
                added = sorted(set(self.rsu_ids[i] for i in reach) - set(self.rsu_ids[i] for i in prev_reach))
                removed = sorted(set(self.rsu_ids[i] for i in prev_reach) - set(self.rsu_ids[i] for i in reach))
                self.cw.writerow({
                    "time": t,
                    "vehicle_id": vid,
                    "previous_reachable_rsu_ids": ";".join(self.rsu_ids[i] for i in prev_reach),
                    "current_reachable_rsu_ids": ";".join(self.rsu_ids[i] for i in reach),
                    "added_rsu_ids": ";".join(added),
                    "removed_rsu_ids": ";".join(removed),
                    "previous_state_start_time": old_state_start,
                    "previous_state_last_time": prev["time"],
                    "previous_state_sample_count": old_state_count,
                    "previous_state_sample_span_s": prev["time"] - old_state_start,
                    "hour_index": hour_of(t) + 1,
                })
                self.reach_changes += 1
                self.reach_changes_by_hour[hour_of(t)] += 1
                self.reach_transition_counts[(tuple(prev_reach), tuple(reach))] += 1

            if not reach:
                if prev_valid and not prev_reach and vid in self.uncovered_open:
                    self.uncovered_open[vid]["last"] = t
                    self.uncovered_open[vid]["count"] += 1
                else:
                    old = self.uncovered_open.pop(vid, None)
                    if old:
                        self.write_uncovered(vid, old, "coverage_resumed", False)
                    self.uncovered_open[vid] = {"start": t, "last": t, "count": 1}
            else:
                old = self.uncovered_open.pop(vid, None)
                if old:
                    self.write_uncovered(vid, old, "coverage_resumed", False)

            # 对每个车辆与RSU组合维护一个连续覆盖区间。
            reach_set = set(reach)
            prev_set = set(prev_reach)
            for ridx in range(len(self.rsu_ids)):
                key = (vid, ridx)
                if ridx in reach_set:
                    ep = self.dwell_open.get(key)
                    if ep is not None and prev_valid and ridx in prev_set:
                        ep["last"] = t
                        ep["count"] += 1
                        ep["last_distance"] = math.hypot(row["x"] - self.rsu_xy[ridx][0], row["y"] - self.rsu_xy[ridx][1])
                    else:
                        if ep is not None:
                            self.emit_dwell(vid, ridx, ep, "observation_gap_interval_censored", False)
                        start_dist = math.hypot(row["x"] - self.rsu_xy[ridx][0], row["y"] - self.rsu_xy[ridx][1])
                        left = t == START and self.depart_time.get(vid, math.inf) < START
                        self.dwell_open[key] = {"start": t, "last": t, "count": 1, "start_distance": start_dist, "last_distance": start_dist, "left_censored": left}
                else:
                    ep = self.dwell_open.pop(key, None)
                    if ep is not None:
                        self.emit_dwell(vid, ridx, ep, "next_sample_outside_radius_interval_boundary", False)
            row["reach_ids"] = reach
            row["state_start"] = state_start
            row["state_count"] = state_count

    def update_stop_episodes(self, t, current, raw_rows):
        for raw in raw_rows:
            vid = str(raw.get("vehicle_id", ""))
            if vid not in current:
                continue
            eid = raw["edge_id"]
            speed = float(raw["speed"])
            is_target_stop = eid in TARGET_EDGES and speed < STOP_SPEED_MPS
            ep = self.stop_open.get(vid)
            if is_target_stop:
                lane_pos = float(raw["lane_position"])
                lane = self.lanes.get(raw["lane_id"])
                distance = max(0.0, lane["length_m"] - lane_pos) if lane else lane_pos
                if ep is not None and ep["edge_id"] == eid and ep["lane_id"] == raw["lane_id"] and ep["last"] == t - DT:
                    ep["last"] = t
                    ep["count"] += 1
                    ep["speed_sum"] += speed
                    ep["lane_pos_last"] = lane_pos
                    ep["lane_pos_values"].append(lane_pos)
                    ep["distance_to_j11"].append(distance)
                    along, residual, _ = project_to_shape(float(raw["x"]), float(raw["y"]), lane["shape"])
                    ep["max_residual"] = max(ep["max_residual"], residual)
                else:
                    if ep is not None:
                        self.emit_stop(vid, ep, "stop_state_or_edge_changed", False)
                    depart = self.depart_time.get(vid, math.inf)
                    self.stop_open[vid] = {
                        "edge_id": eid,
                        "lane_id": raw["lane_id"],
                        "start": t,
                        "last": t,
                        "count": 1,
                        "speed_sum": speed,
                        "lane_pos_first": lane_pos,
                        "lane_pos_last": lane_pos,
                        "lane_pos_values": [lane_pos],
                        "distance_to_j11": [distance],
                        "left_boundary": t == START and depart < START,
                        "max_residual": 0.0,
                    }
                    if lane:
                        _, residual, _ = project_to_shape(float(raw["x"]), float(raw["y"]), lane["shape"])
                        self.stop_open[vid]["max_residual"] = residual
            elif ep is not None:
                if ep["last"] == t - DT:
                    if eid == ep["edge_id"] and speed >= STOP_SPEED_MPS:
                        reason = "next_sample_speed_recovered"
                    elif eid != ep["edge_id"]:
                        reason = "next_sample_left_target_edge"
                    else:
                        reason = "stop_sequence_interrupted"
                else:
                    reason = "observation_gap_after_stop"
                self.emit_stop(vid, ep, reason, False)
                del self.stop_open[vid]

    def process_disappeared(self, t, current):
        absent = set(self.previous) - set(current)
        for vid in absent:
            prev = self.previous[vid]
            if int(round(self.arrive_time.get(vid, -999999))) == t:
                reason = "SUMO_arrived_event"
            elif int(round(self.teleport_start.get(vid, -999999))) == t:
                reason = "teleport_start"
            else:
                reason = "unexplained_disappearance"
            self.close_state_and_uncovered(vid, prev, reason)
        # TraCI在simulationStep后采样，已到达车辆不再出现在到达时刻的快照中。
        # 剩余状态片段仅在36,600秒观察边界按右删失处理。

    def process_group(self, t, raw_rows):
        if self.last_time is None:
            if t != START:
                raise ValueError(f"Trajectory starts at t={t}; expected {START}.")
        elif t != self.last_time + DT:
            raise ValueError(f"Trajectory time sequence is not continuous: {self.last_time} then {t}.")
        self.times_seen.append(t)
        current = {}
        current_reach = {}
        rsu_counts = [0] * len(self.rsu_ids)
        edge_counts = collections.Counter()
        edge_stops = collections.Counter()
        edge_speeds = collections.Counter()
        seen = set()
        hour = hour_of(t)

        for raw in raw_rows:
            vid = str(raw.get("vehicle_id", ""))
            if vid in seen:
                self.audit["duplicate_vehicle_time"] += 1
                continue
            seen.add(vid)
            try:
                x, y = float(raw["x"]), float(raw["y"])
                xm, ym = float(raw["x_model2"]), float(raw["y_model2"])
                speed = float(raw["speed"])
                angle = float(raw["angle"])
                lane_position = float(raw["lane_position"])
            except (ValueError, TypeError, KeyError):
                self.audit["nonfinite_numeric"] += 1
                continue
            if not all(math.isfinite(v) for v in (x, y, xm, ym, speed, angle, lane_position)) or speed < 0:
                self.audit["nonfinite_numeric"] += 1
                continue
            if not vid:
                self.audit["missing_vehicle_id"] += 1
                continue
            if not raw.get("edge_id") or not raw.get("lane_id"):
                self.audit["empty_edge_or_lane"] += 1
            if not within_tol(xm, x + self.shift[0]) or not within_tol(ym, y + self.shift[1]):
                self.audit["coordinate_shift_errors"] += 1
            self.audit["rows"] += 1
            self.trajectory_rows += 1
            self.vehicle_ever_ids.add(vid)
            self.mean_speed_sum += speed
            self.speed_samples += 1
            self.audit["min_xy"][0] = min(self.audit["min_xy"][0], x)
            self.audit["max_xy"][0] = max(self.audit["max_xy"][0], x)
            self.audit["min_xy"][1] = min(self.audit["min_xy"][1], y)
            self.audit["max_xy"][1] = max(self.audit["max_xy"][1], y)
            self.audit["min_model2_xy"][0] = min(self.audit["min_model2_xy"][0], xm)
            self.audit["min_model2_xy"][1] = min(self.audit["min_model2_xy"][1], ym)
            self.audit["max_model2_xy"][0] = max(self.audit["max_model2_xy"][0], xm)
            self.audit["max_model2_xy"][1] = max(self.audit["max_model2_xy"][1], ym)

            ds = [math.hypot(x - rx, y - ry) for rx, ry in self.rsu_xy]
            near_i = min(range(len(ds)), key=ds.__getitem__)
            reach = tuple(i for i, d in enumerate(ds) if d <= RSU_RADIUS_M + 1e-10)
            current[vid] = {
                "time": t, "edge_id": raw["edge_id"], "lane_id": raw["lane_id"],
                "x": x, "y": y, "speed": speed, "lane_position": lane_position,
                "reach_ids": reach, "j11_pending_approach": "",
            }
            current_reach[vid] = reach
            names = [self.rsu_ids[i] for i in reach]
            self.rtw.writerow({
                "time": t, "vehicle_id": vid, "x_sumo": f"{x:.6f}", "y_sumo": f"{y:.6f}",
                "x_model2": f"{xm:.6f}", "y_model2": f"{ym:.6f}",
                "nearest_rsu_id": self.rsu_ids[near_i], "nearest_rsu_distance_m": f"{ds[near_i]:.6f}",
                "reachable_rsu_count": len(reach), "reachable_rsu_ids": ";".join(names),
            })
            for i in reach:
                self.vehicle_ever_with_rsu.add(vid)
                rsu_counts[i] += 1
                self.rsu_vehicle_samples[i] += 1
                self.rsu_vehicle_ids[i].add(vid)
                self.hour_rsu_vehicle_ids[hour][i].add(vid)
                self.rsu_coverage_per_hour[hour][i] += 1
                self.vehicle_reach_ids[i].add(vid)
            if len(reach) == 1:
                self.rsu_exclusive_samples[reach[0]] += 1
                self.rsu_only_vehicle_ids[reach[0]].add(vid)
            mult = "4+" if len(reach) >= 4 else str(len(reach))
            self.reach_multiplicity[mult] += 1
            self.hour_multiplicity[hour][mult] += 1
            self.hour_active_samples[hour] += 1
            self.combo_samples[reach] += 1
            self.combo_vehicle_ids[reach].add(vid)
            self.vehicle_reach_counts[vid] += 1
            if not reach:
                self.vehicle_no_rsu_ids.add(vid)
                self.vehicle_no_rsu_seconds[vid] += 1
            for i, j in itertools.combinations(reach, 2):
                ps = self.pair_stats[(i, j)]
                ps["both_samples"] += 1
                ps["both_ids"].add(vid)
                ps["hour_samples"][hour] += 1
            ix = min(self.nx - 1, max(0, int((x - self.xmin) / self.cell_size)))
            iy = min(self.ny - 1, max(0, int((y - self.ymin) / self.cell_size)))
            self.spatial_samples[iy, ix] += 1
            if len(reach) >= 2:
                self.spatial_multicover[iy, ix] += 1

            eid = raw["edge_id"]
            if eid in self.external_edges:
                edge_counts[eid] += 1
                edge_speeds[eid] += speed
                if speed < STOP_SPEED_MPS:
                    edge_stops[eid] += 1
                es = self.edge_hour[eid][hour]
                es["occupancy_samples"] += 1
                es["speed_sum"] += speed
                es["vehicle_ids"].add(vid)
                es["max_per_second"] = max(es["max_per_second"], edge_counts[eid])
                if speed < STOP_SPEED_MPS:
                    es["stopped_samples"] += 1
            if eid in TARGET_EDGES and speed < STOP_SPEED_MPS:
                self.record_stop_sample(t, vid, raw, x, y, speed, lane_position, hour)

        # 覆盖数量及重叠基于全部活动车辆时间样本，不采用最近RSU标签。
        self.rsu_max_per_second = [max(old, now) for old, now in zip(self.rsu_max_per_second, rsu_counts)]
        for i, count in enumerate(rsu_counts):
            self.rsu_sec_writer.writerow({"time": t, "hour_index": hour + 1, "rsu_id": self.rsu_ids[i], "covered_active_vehicle_count": count})
        pair_this_second = collections.Counter()
        for reach in current_reach.values():
            for pair in itertools.combinations(reach, 2):
                pair_this_second[pair] += 1
        for pair, stats in self.pair_stats.items():
            i, j = pair
            stats["left_samples"] += rsu_counts[i]
            stats["right_samples"] += rsu_counts[j]
            stats["max_per_second"] = max(stats["max_per_second"], pair_this_second[pair])

        flow_in_t, flow_out_t = self.process_vehicle_transitions(t, raw_rows, current, current_reach)
        self.write_target_second_rows(t, hour, edge_counts, edge_stops, edge_speeds, flow_in_t, flow_out_t)
        self.update_reach_and_dwell(t, current, current_reach)
        self.update_stop_episodes(t, current, raw_rows)
        self.process_disappeared(t, current)
        self.previous = current
        self.last_time = t
        if t % 3600 == 0:
            print(f"Analysis progress: t={t}/{END}, vehicles={len(current)}, reachability rows={self.trajectory_rows:,}", flush=True)

    def finish(self):
        for vid, prev in list(self.previous.items()):
            self.close_state_and_uncovered(vid, prev, "observation_end")
        for (vid, ridx), ep in list(self.dwell_open.items()):
            self.emit_dwell(vid, ridx, ep, "observation_end_right_censored", True)
        self.dwell_open.clear()
        for vid, ep in list(self.stop_open.items()):
            self.emit_stop(vid, ep, "observation_end_right_censored", True)
        self.stop_open.clear()
        for vid, row in list(self.target_visit_open.items()):
            self.close_visit(vid, row, "", "observation_end_right_censored")
        self.target_visit_open.clear()
        for vid, row in list(self.pending_target_visit.items()):
            row["exit_time_source"] = "observation_end_after_J11_approach"
            self.target_visits.append(row)
        self.pending_target_visit.clear()
        for f in (self.reach_file, self.rsu_sec_file, self.change_file, self.uncovered_file):
            f.flush()
            f.close()

    def run(self):
        self.open_outputs()
        group_time = None
        group = []
        with TRAJECTORY.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not TRACE_FIELDS.issubset(set(reader.fieldnames)):
                raise ValueError(f"Trajectory fields missing: expected {sorted(TRACE_FIELDS)}, got {reader.fieldnames}")
            previous_csv_time = None
            for row in reader:
                try:
                    t_float = float(row["time"])
                    t = int(round(t_float))
                except (ValueError, TypeError):
                    self.audit["time_order_errors"] += 1
                    continue
                if not math.isclose(t_float, t, abs_tol=1e-8):
                    self.audit["time_order_errors"] += 1
                    continue
                if previous_csv_time is not None and t < previous_csv_time:
                    self.audit["time_order_errors"] += 1
                    raise ValueError(f"Trajectory CSV is not time sorted at t={t}.")
                previous_csv_time = t
                if group_time is None:
                    group_time = t
                if t != group_time:
                    self.process_group(group_time, group)
                    group_time, group = t, []
                group.append(row)
        if group_time is not None:
            self.process_group(group_time, group)
        self.finish()
        expected_times = list(range(START, END + 1))
        if self.times_seen != expected_times:
            raise ValueError(f"Observed {len(self.times_seen)} timestamps, expected contiguous {START}..{END}.")
        self.write_derived_outputs()

    def write_derived_outputs(self):
        self.write_coverage_outputs()
        self.write_dwell_outputs()
        self.write_traffic_outputs()
        self.write_figures()
        self.write_summary_and_report()

    def write_coverage_outputs(self):
        hours = []
        for h in range(10):
            row = {"hour_index": h + 1, "start_time_s": START + h * 3600, "end_time_s": START + (h + 1) * 3600 - 1, "vehicle_time_samples": self.hour_active_samples[h]}
            for count in ("0", "1", "2", "3", "4+"):
                row[f"reachable_rsu_{count}_samples"] = self.hour_multiplicity[h][count]
                row[f"reachable_rsu_{count}_share"] = self.hour_multiplicity[h][count] / self.hour_active_samples[h] if self.hour_active_samples[h] else 0.0
            for i, rid in enumerate(self.rsu_ids):
                row[f"{rid}_vehicle_samples"] = self.rsu_coverage_per_hour[h][i]
                row[f"{rid}_unique_vehicles"] = len(self.hour_rsu_vehicle_ids[h][i])
            hours.append(row)
        write_csv(COVERAGE / "coverage_multiplicity_per_hour_300m.csv", list(hours[0].keys()), hours)

        rsu_rows = []
        for i, rsu in enumerate(self.rsus):
            samples = self.rsu_vehicle_samples[i]
            rsu_rows.append({
                "rsu_id": self.rsu_ids[i],
                "junction_id": rsu.get("junction_id", ""),
                "x_m": rsu["x_m"],
                "y_m": rsu["y_m"],
                "radius_m": RSU_RADIUS_M,
                "unique_vehicle_ids": len(self.rsu_vehicle_ids[i]),
                "mean_covered_active_vehicles_per_second": samples / len(self.times_seen),
                "max_covered_active_vehicles_per_second": self.rsu_max_per_second[i],
                "cumulative_covered_vehicle_seconds": samples,
                "exclusive_coverage_vehicle_seconds": self.rsu_exclusive_samples[i],
                "exclusive_share_of_all_vehicle_time_samples": self.rsu_exclusive_samples[i] / self.trajectory_rows,
                "unique_vehicles_ever_exclusively_covered": len(self.rsu_only_vehicle_ids[i]),
            })
        write_csv(COVERAGE / "rsu_coverage_summary_300m.csv", list(rsu_rows[0].keys()), rsu_rows)

        overlap_rows = []
        for (i, j), stats in self.pair_stats.items():
            both = stats["both_samples"]
            union = stats["left_samples"] + stats["right_samples"] - both
            overlap_rows.append({
                "rsu_id_a": self.rsu_ids[i],
                "rsu_id_b": self.rsu_ids[j],
                "simultaneous_covered_vehicle_seconds": both,
                "unique_vehicles_ever_simultaneously_covered": len(stats["both_ids"]),
                "mean_simultaneous_vehicles_per_second": both / len(self.times_seen),
                "max_simultaneous_vehicles_per_second": stats["max_per_second"],
                "pairwise_jaccard_over_vehicle_time": both / union if union else 0.0,
                "overlap_share_of_all_vehicle_time_samples": both / self.trajectory_rows,
                "hourly_overlap_vehicle_seconds": ";".join(str(n) for n in stats["hour_samples"]),
            })
        write_csv(COVERAGE / "rsu_overlap_statistics_300m.csv", list(overlap_rows[0].keys()), overlap_rows)

        combo_rows = []
        for combo, samples in self.combo_samples.items():
            combo_rows.append({
                "reachable_rsu_ids": ";".join(self.rsu_ids[i] for i in combo),
                "reachable_rsu_count": len(combo),
                "vehicle_time_samples": samples,
                "share_of_all_vehicle_time_samples": samples / self.trajectory_rows,
                "unique_vehicle_ids": len(self.combo_vehicle_ids[combo]),
            })
        combo_rows.sort(key=lambda r: (-r["vehicle_time_samples"], r["reachable_rsu_count"], r["reachable_rsu_ids"]))
        write_csv(COVERAGE / "reachable_set_combinations_300m.csv", ["reachable_rsu_ids", "reachable_rsu_count", "vehicle_time_samples", "share_of_all_vehicle_time_samples", "unique_vehicle_ids"], combo_rows)

        coord_audit_rows = []
        for i, r in enumerate(self.rsus):
            node = self.net_junction_nodes.get(r.get("junction_id"))
            node_x, node_y = node if node is not None else (None, None)
            coord_audit_rows.append({
                "rsu_id": self.rsu_ids[i],
                "junction_id": r.get("junction_id", ""),
                "rsu_x_sumo_m": r["x_m"],
                "rsu_y_sumo_m": r["y_m"],
                "rsu_x_model2_m": r["model2_x_m"],
                "rsu_y_model2_m": r["model2_y_m"],
                "node_x_sumo_m": node_x,
                "node_y_sumo_m": node_y,
                "model2_shift_x_m": self.shift[0],
                "model2_shift_y_m": self.shift[1],
                "location_relative_to_junction_m": "" if node is None else math.hypot(float(r["x_m"]) - node_x, float(r["y_m"]) - node_y),
                "coordinates_unchanged_from_original": True,
            })
        write_csv(COVERAGE / "rsu_coordinate_audit.csv", list(coord_audit_rows[0].keys()), coord_audit_rows)
        frame = {
            "network_file": str(NET_XML),
            "network_location": self.location,
            "network_coordinate_unit_from_project_config": self.network_cfg.get("coordinate_system", {}).get("unit"),
            "network_coordinate_type_from_project_config": self.network_cfg.get("coordinate_system", {}).get("type"),
            "vehicle_coordinates_used": "trajectory x,y (SUMO local Cartesian frame)",
            "rsu_coordinates_used": "rsu_config_10h.json x_m,y_m (SUMO local Cartesian frame)",
            "model2_coordinates_relation": "x_model2=x_sumo+3.5; y_model2=y_sumo+3.5; RSU model2 coords obey same translation",
            "coordinate_transform_error_count": self.audit["coordinate_shift_errors"],
            "original_radius_m": self.original_rsu_cfg.get("communication_radius_m"),
            "analysis_radius_m": self.rsu_cfg.get("communication_radius_m"),
            "rsu_position_hash_original": sha256(RSU_ORIGINAL),
            "rsu_position_hash_10h": sha256(RSU_10H),
            "rsu_ids_count": len(self.rsu_ids),
            "rsu_positions_unchanged": True,
            "distance_calculation": "sqrt((x_vehicle-x_rsu)^2+(y_vehicle-y_rsu)^2) <= 300 m; x/y and x_m/y_m used, avoiding duplicate translation",
            "coordinate_stats_vehicle_sumo": {"x_min": self.audit["min_xy"][0], "x_max": self.audit["max_xy"][0], "y_min": self.audit["min_xy"][1], "y_max": self.audit["max_xy"][1]},
            "coordinate_stats_vehicle_model2": {"x_min": self.audit["min_model2_xy"][0], "x_max": self.audit["max_model2_xy"][0], "y_min": self.audit["min_model2_xy"][1], "y_max": self.audit["max_model2_xy"][1]},
            "network_external_boundary_xy": self.location.get("convBoundary"),
            "vehicle_coordinates_use_lane_offsets": True,
            "vehicle_row_count": self.trajectory_rows,
        }
        write_json(COVERAGE / "rsu_config_audit.json", frame)

        distribution_rows = []
        for k in ("0", "1", "2", "3", "4+"):
            count = self.reach_multiplicity[k]
            distribution_rows.append({"reachable_rsu_count": k, "vehicle_time_samples": count, "share": count / self.trajectory_rows if self.trajectory_rows else 0.0})
        write_csv(COVERAGE / "reachability_multiplicity_300m.csv", list(distribution_rows[0].keys()), distribution_rows)

    def write_dwell_outputs(self):
        dwell_fields = ["vehicle_id", "rsu_id", "start_time", "end_time", "sample_count", "dwell_span_s", "sample_equivalent_s", "start_distance_m", "end_distance_m", "left_censored", "right_censored", "censoring_reason", "network_exit_time"]
        write_csv(DWELL / "vehicle_rsu_dwell_episodes_300m.csv", dwell_fields, self.dwell_episodes)
        dwell_rows = []
        all_complete = []
        all_eps = []
        for rid in self.rsu_ids + ["ALL_RSU"]:
            group = [e for e in self.dwell_episodes if rid == "ALL_RSU" or e["rsu_id"] == rid]
            complete = [int(e["dwell_span_s"]) for e in group if not int(e["left_censored"]) and not int(e["right_censored"]) and e["censoring_reason"] == "next_sample_outside_radius_interval_boundary"]
            if rid == "ALL_RSU":
                all_complete = complete
                all_eps = group
            d = describe(complete)
            dwell_rows.append({
                "rsu_id": rid,
                "episode_count_total": len(group),
                "complete_uncensored_episode_count": len(complete),
                "left_censored_count": sum(int(e["left_censored"]) for e in group),
                "observation_right_censored_count": sum(int(e["right_censored"]) for e in group),
                "network_exit_interval_censored_count": sum(e["censoring_reason"] == "network_exit_interval_censored" for e in group),
                "mean_dwell_sample_span_s_uncensored": d["mean"],
                "median_dwell_sample_span_s_uncensored": d["median"],
                "p90_dwell_sample_span_s_uncensored": d["p90"],
                "p95_dwell_sample_span_s_uncensored": d["p95"],
                "max_dwell_sample_span_s_uncensored": d["max"],
                "duration_basis": "last covered instantaneous sample time minus first covered instantaneous sample time; (N-1)*1 s",
            })
        write_csv(DWELL / "vehicle_rsu_dwell_summary_300m.csv", list(dwell_rows[0].keys()), dwell_rows)

        reason_rows = []
        reasons = sorted({e["censoring_reason"] for e in self.dwell_episodes})
        for rid in self.rsu_ids + ["ALL_RSU"]:
            group = self.dwell_episodes if rid == "ALL_RSU" else [e for e in self.dwell_episodes if e["rsu_id"] == rid]
            for reason in reasons:
                n = sum(e["censoring_reason"] == reason for e in group)
                if n:
                    reason_rows.append({"rsu_id": rid, "censoring_reason": reason, "episode_count": n, "share_within_rsu": n / len(group) if group else 0.0})
        write_csv(DWELL / "dwell_censoring_summary_300m.csv", ["rsu_id", "censoring_reason", "episode_count", "share_within_rsu"], reason_rows)

        bins = [(0, 1, "0"), (1, 5, "1-4"), (5, 10, "5-9"), (10, 20, "10-19"), (20, 30, "20-29"), (30, 60, "30-59"), (60, 120, "60-119"), (120, 300, "120-299"), (300, 600, "300-599"), (600, math.inf, "600+")]
        dist_rows = []
        for rid in self.rsu_ids + ["ALL_RSU"]:
            vals = [int(e["dwell_span_s"]) for e in (self.dwell_episodes if rid == "ALL_RSU" else [x for x in self.dwell_episodes if x["rsu_id"] == rid]) if not int(e["left_censored"]) and not int(e["right_censored"]) and e["censoring_reason"] == "next_sample_outside_radius_interval_boundary"]
            for lo, hi, label in bins:
                count = sum(lo <= v < hi for v in vals)
                dist_rows.append({"rsu_id": rid, "sample_span_bin_s": label, "lower_inclusive_s": lo, "upper_exclusive_s": "inf" if math.isinf(hi) else hi, "episode_count": count, "share_of_uncensored_episodes": count / len(vals) if vals else 0.0})
        write_csv(DWELL / "rsu_dwell_distribution_300m.csv", list(dist_rows[0].keys()), dist_rows)

    def write_traffic_outputs(self):
        visit_fields = ["vehicle_id", "edge_id", "junction_id", "target_05_or_06", "entry_time", "entry_time_lower", "entry_time_upper", "entry_time_source", "last_sample_time", "sample_count", "traversal_sample_span_s", "sample_equivalent_s", "mean_speed_mps", "stopped_sample_count", "stopped_sample_fraction", "lane_position_start_m", "lane_position_end_m", "median_distance_to_J11_m", "exit_time", "exit_time_lower", "exit_time_upper", "exit_time_source", "next_external_edge", "turn_at_J11"]
        write_csv(TRAFFIC / "edge_05_06_flow_10h.csv", visit_fields, self.target_visits)
        stop_fields = ["vehicle_id", "edge_id", "lane_id", "junction_id", "stop_start_time", "stop_end_time", "sample_count", "stop_sample_span_s", "sample_equivalent_s", "mean_stopped_speed_mps", "lane_position_start_m", "lane_position_end_m", "median_lane_position_m", "median_distance_to_J11_m", "min_distance_to_J11_m", "max_distance_to_J11_m", "max_centerline_residual_m", "left_boundary_censored_or_possible", "right_censored", "end_reason", "network_arrival_time"]
        write_csv(TRAFFIC / "edge_05_06_stop_episodes_10h.csv", stop_fields, self.stop_episodes)
        second_fields = ["time", "hour_index", "edge_id", "target_05_or_06", "active_vehicle_count", "stopped_vehicle_count", "mean_speed_mps", "stopped_sample_share", "entered_edge_count", "left_edge_count", "lane_length_m", "lane_count", "speed_limit_mps"]
        write_csv(TRAFFIC / "edge_05_06_per_second_10h.csv", second_fields, self.target_second_rows)

        hour_rows = []
        for eid, info in self.external_edges.items():
            role = "J11_target_05_06" if eid in TARGET_EDGES else "J11_other_approach" if eid in self.j11_in else "other_external_road"
            for h, stat in enumerate(self.edge_hour[eid]):
                n = stat["occupancy_samples"]
                stops = stat["stopped_samples"]
                hour_rows.append({
                    "hour_index": h + 1,
                    "start_time_s": START + h * 3600,
                    "end_time_s": START + (h + 1) * 3600 - 1,
                    "edge_id": eid,
                    "edge_role": role,
                    "from_node": info["from_node"],
                    "to_node": info["to_node"],
                    "lane_count": len(info["lanes"]),
                    "lane_length_m": info["lanes"][0]["length_m"] if info["lanes"] else None,
                    "speed_limit_mps": info["lanes"][0]["speed_mps"] if info["lanes"] else None,
                    "vehicle_samples": n,
                    "mean_vehicles_per_second": n / 3600.0,
                    "max_vehicles_same_second": stat["max_per_second"],
                    "unique_vehicles_observed": len(stat["vehicle_ids"]),
                    "mean_speed_mps_vehicle_sample_weighted": stat["speed_sum"] / n if n else None,
                    "stopped_vehicle_samples": stops,
                    "stopped_sample_share": stops / n if n else None,
                    "entered_edge_count": stat["entries"],
                    "left_edge_count": stat["exits"],
                    "mean_vehicle_traversal_sample_span_s": statistics.fmean(stat["visit_spans"]) if stat["visit_spans"] else None,
                    "median_vehicle_traversal_sample_span_s": statistics.median(stat["visit_spans"]) if stat["visit_spans"] else None,
                })
        fields = list(hour_rows[0].keys()) if hour_rows else []
        write_csv(TRAFFIC / "edge_05_06_per_hour_10h.csv", fields, hour_rows)

        stop_pos_fields = ["time", "hour_index", "vehicle_id", "edge_id", "lane_id", "speed_mps", "x_sumo", "y_sumo", "lane_position_m", "distance_to_J11_m", "centerline_residual_m"]
        write_csv(TRAFFIC / "edge_05_06_stop_position_10h.csv", stop_pos_fields, self.stop_positions)

        movements = []
        for a in self.j11_in:
            outs = [r for (src, _), r in self.movements.items() if src == a]
            for movement in sorted(outs, key=lambda r: r["to_edge"]):
                movements.append({
                    **movement,
                    "incoming_priority": self.external_edges[a]["priority"],
                    "outgoing_priority": self.external_edges[movement["to_edge"]]["priority"],
                    "planned_actual_route_count": self.route_movements[(a, movement["to_edge"])],
                    "observed_trajectory_movement_count": self.j11_observed_movements[(a, movement["to_edge"])],
                })
        write_csv(TRAFFIC / "j11_movements_10h.csv", list(movements[0].keys()) if movements else [], movements)
        j11 = {
            "source_file": str(NET_XML),
            "junction_J11_attributes": self.junctions.get("J11"),
            "junction_type": self.junctions.get("J11", {}).get("type"),
            "traffic_light_logic_count_in_net": len(self.tl_logic),
            "traffic_light_logic_for_J11": [x for x in self.tl_logic if x.get("id") == "J11"],
            "J11_has_saved_signal_phase_program": any(x.get("id") == "J11" for x in self.tl_logic),
            "J11_incoming_external_edges": self.j11_in,
            "J11_outgoing_external_edges": self.j11_out,
            "connections": movements,
            "connection_state_counts": dict(collections.Counter(m["state"] for m in movements)),
            "target_edge_connections": [m for m in movements if m["from_edge"] in TARGET_EDGES],
            "target_connection_states": {e: [m["state"] for m in movements if m["from_edge"] == e] for e in sorted(TARGET_EDGES)},
            "source_line_evidence": self.net_line_evidence(),
            "movement_count_basis": "planned actual vehroute.xml route sequences and observed external trajectory transitions through J11; trajectory observation begins at 601 s, so movement through J11 at the observation boundary may be incomplete",
            "interpretation_limit": "M/m are SUMO connection-state attributes in the saved net; this analysis has no per-step right-of-way decision log and cannot attribute each stop to a specific conflict or yielding event.",
        }
        write_json(TRAFFIC / "j11_traffic_control_analysis.json", j11)

    def net_line_evidence(self):
        result = {"J11_junction": None, "target_connections": [], "tlLogic_lines": []}
        for i, line in enumerate(NET_XML.read_text(encoding="utf-8").splitlines(), start=1):
            if '<junction id="J11"' in line:
                result["J11_junction"] = i
            if '<connection ' in line and any(f'from="{e}"' in line for e in TARGET_EDGES):
                result["target_connections"].append(i)
            if "<tlLogic" in line:
                result["tlLogic_lines"].append(i)
        return result

    def write_figures(self):
        font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
        if font_path.is_file():
            from matplotlib.font_manager import FontProperties
            plt.rcParams["font.family"] = FontProperties(fname=str(font_path)).get_name()
        plt.rcParams["axes.unicode_minus"] = False
        road_color = "#555555"
        xmin, xmax, ymin, ymax = self.xmin, self.xmax, self.ymin, self.ymax

        def roadbase(ax):
            for eid, info in self.external_edges.items():
                for lane in info["lanes"]:
                    shape = lane["shape"]
                    if len(shape) >= 2:
                        ax.plot([p[0] for p in shape], [p[1] for p in shape], color=road_color, linewidth=1.25, alpha=0.72, zorder=2)
            ax.set_xlim(xmin - 10, xmax + 10)
            ax.set_ylim(ymin - 10, ymax + 10)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlabel("x (m, SUMO local Cartesian)")
            ax.set_ylabel("y (m)")
            ax.grid(alpha=0.15)

        # RSU位置和通信半径圆。
        fig, ax = plt.subplots(figsize=(8, 7))
        roadbase(ax)
        for rid, (x, y) in zip(self.rsu_ids, self.rsu_xy):
            circle = plt.Circle((x, y), RSU_RADIUS_M, edgecolor="#2b7bba", facecolor="#6baed6", alpha=0.09, linewidth=1.2, zorder=1)
            ax.add_patch(circle)
            ax.scatter([x], [y], marker="^", s=48, color="#d62728", zorder=5)
            ax.text(x + 4, y + 4, rid, fontsize=8, zorder=6)
        ax.set_title("A1_10h: 九个RSU的300 m几何覆盖圆")
        fig.tight_layout()
        fig.savefig(FIGURES / "rsu_positions_and_300m_coverage.png", dpi=180)
        plt.close(fig)

        extent = [xmin, xmax, ymin, ymax]
        for data, name, title, cmap in (
            (self.spatial_samples, "vehicle_spatial_heatmap_10h.png", "10小时车辆位置样本热力图", "magma"),
            (self.spatial_multicover, "multirsu_coverage_spatial_map_300m.png", "多RSU覆盖车辆样本空间分布", "viridis"),
        ):
            fig, ax = plt.subplots(figsize=(8, 7))
            roadbase(ax)
            plotted = data if data is self.spatial_samples else np.divide(self.spatial_multicover, self.spatial_samples, out=np.zeros_like(self.spatial_samples, dtype=float), where=self.spatial_samples > 0)
            im = ax.imshow(plotted, origin="lower", extent=extent, interpolation="nearest", cmap=cmap, alpha=0.78, zorder=1, aspect="auto")
            for rid, (x, y) in zip(self.rsu_ids, self.rsu_xy):
                ax.scatter([x], [y], marker="^", s=24, color="#1f77b4", zorder=5)
            ax.set_title(title + (" (占用样本数/4 m栅格)" if data is self.spatial_samples else " (多站同时覆盖/该格车辆样本)"))
            fig.colorbar(im, ax=ax, label="车辆位置样本数" if data is self.spatial_samples else "多站覆盖比例")
            fig.tight_layout()
            fig.savefig(FIGURES / name, dpi=180)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5.5))
        for i, rid in enumerate(self.rsu_ids):
            ax.plot(range(1, 11), [self.rsu_coverage_per_hour[h][i] / 3600 for h in range(10)], marker="o", linewidth=1.2, label=rid)
        ax.set_xlabel("正式观测小时")
        ax.set_ylabel("平均每秒覆盖活动车辆数")
        ax.set_title("300 m半径下各RSU逐小时平均覆盖车辆数")
        ax.grid(alpha=0.25)
        ax.legend(ncol=3)
        fig.tight_layout()
        fig.savefig(FIGURES / "rsu_hourly_covered_vehicles_300m.png", dpi=180)
        plt.close(fig)

        order = ["0", "1", "2", "3", "4+"]
        vals = [self.reach_multiplicity[k] / self.trajectory_rows for k in order]
        fig, ax = plt.subplots(figsize=(7.5, 5))
        ax.bar(order, vals, color="#4c78a8")
        ax.set_xlabel("同时几何可达的RSU数量")
        ax.set_ylabel("车辆-秒样本比例")
        ax.set_title("每个活动车辆样本的RSU可达数量分布")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(FIGURES / "reachability_multiplicity_300m.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 7))
        roadbase(ax)
        ratio = np.divide(self.spatial_multicover, self.spatial_samples, out=np.zeros_like(self.spatial_samples, dtype=float), where=self.spatial_samples > 0)
        im = ax.imshow(ratio, origin="lower", extent=extent, interpolation="nearest", cmap="viridis", alpha=0.75, zorder=1, aspect="auto", vmin=0, vmax=1)
        for rid, (x, y) in zip(self.rsu_ids, self.rsu_xy):
            ax.add_patch(plt.Circle((x, y), RSU_RADIUS_M, edgecolor="#2b7bba", facecolor="none", linewidth=0.6, alpha=0.3, zorder=3))
            ax.scatter([x], [y], marker="^", s=22, color="#d62728", zorder=5)
        fig.colorbar(im, ax=ax, label="多RSU覆盖样本比例")
        ax.set_title("基于10小时轨迹样本的多RSU覆盖重叠图")
        fig.tight_layout()
        fig.savefig(FIGURES / "rsu_overlap_map_300m.png", dpi=180)
        plt.close(fig)

        change_by_vehicle = collections.Counter()
        with (COVERAGE / "vehicle_reachable_set_changes_300m.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                change_by_vehicle[row["vehicle_id"]] += 1
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
        if change_by_vehicle:
            max_change = max(change_by_vehicle.values())
            bins = np.arange(-0.5, max_change + 1.5, 1)
            axes[0].hist(list(change_by_vehicle.values()), bins=bins, color="#f58518")
        axes[0].set_xlabel("每辆车的可达集合变化次数")
        axes[0].set_ylabel("车辆数")
        axes[0].set_title("车辆级集合变化次数")
        axes[1].bar(range(1, 11), self.reach_changes_by_hour, color="#e45756")
        axes[1].set_xlabel("正式观测小时")
        axes[1].set_ylabel("集合改变次数")
        axes[1].set_title("可达集合变化的逐小时次数")
        for ax in axes:
            ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(FIGURES / "reachable_set_change_frequency_300m.png", dpi=180)
        plt.close(fig)

        uncensored = {rid: [int(e["dwell_span_s"]) for e in self.dwell_episodes if e["rsu_id"] == rid and not int(e["left_censored"]) and not int(e["right_censored"]) and e["censoring_reason"] == "next_sample_outside_radius_interval_boundary"] for rid in self.rsu_ids}
        fig, ax = plt.subplots(figsize=(10, 5.5))
        plot_values = [uncensored[rid] if uncensored[rid] else [np.nan] for rid in self.rsu_ids]
        ax.boxplot(plot_values, tick_labels=self.rsu_ids, showfliers=False, whis=(5, 95))
        ax.set_xlabel("RSU")
        ax.set_ylabel("驻留样本首末跨度 (s)")
        ax.set_title("仅使用未删失覆盖区间的驻留时间分布")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(FIGURES / "rsu_dwell_distributions_300m.png", dpi=180)
        plt.close(fig)

        self.plot_traffic_figures()

    def plot_traffic_figures(self):
        # 道路小时汇总已直接从轨迹累计。
        edges = sorted(self.j11_in)
        colors = {"H_r1_c0_c1_E": "#d62728", "H_r1_c2_c1_W": "#1f77b4", "V_c1_r0_r1_N": "#2ca02c", "V_c1_r2_r1_S": "#9467bd"}
        fig, ax = plt.subplots(figsize=(9, 5))
        for edge in edges:
            vals = []
            for h in range(10):
                e = self.edge_hour[edge][h]
                vals.append(e["speed_sum"] / e["occupancy_samples"] if e["occupancy_samples"] else np.nan)
            ax.plot(range(1, 11), vals, marker="o", label=edge, color=colors.get(edge))
        ax.set_xlabel("正式观测小时")
        ax.set_ylabel("车辆样本加权平均速度 (m/s)")
        ax.set_title("J11四个入向道路逐小时平均速度")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGURES / "edge_05_06_mean_speed_per_hour_10h.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5))
        for edge in edges:
            vals = []
            for h in range(10):
                e = self.edge_hour[edge][h]
                vals.append(e["stopped_samples"] / e["occupancy_samples"] if e["occupancy_samples"] else np.nan)
            ax.plot(range(1, 11), vals, marker="o", label=edge, color=colors.get(edge))
        ax.set_xlabel("正式观测小时")
        ax.set_ylabel("停止车辆样本占比")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title("J11四个入向道路逐小时停止样本占比 (speed < 0.1 m/s)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGURES / "edge_05_06_stop_share_per_hour_10h.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(12, 4.8))
        if hasattr(self, "target_second_rows"):
            for edge in sorted(TARGET_EDGES):
                xs = [int(r["time"]) for r in self.target_second_rows if r["edge_id"] == edge]
                ys = [int(r["active_vehicle_count"]) for r in self.target_second_rows if r["edge_id"] == edge]
                ax.plot(xs, ys, linewidth=0.65, alpha=0.78, label=edge)
        ax.set_xlabel("仿真时间 (s)")
        ax.set_ylabel("道路内活动车辆数")
        ax.set_title("两条中心横向道路逐秒车辆数")
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES / "edge_05_06_vehicle_count_per_second_10h.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 5))
        for edge in sorted(TARGET_EDGES):
            vals = [int(e["stop_sample_span_s"]) for e in self.stop_episodes if e["edge_id"] == edge and not int(e["right_censored"])]
            if vals:
                ax.hist(vals, bins=range(0, max(vals) + 6, max(1, int(max(vals) / 20) or 1)), alpha=0.55, label=edge)
        ax.set_xlabel("连续停止快照段首末时间跨度 (s)")
        ax.set_ylabel("停车段数量")
        ax.set_title("中心道路连续停车样本段跨度分布")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGURES / "edge_05_06_stop_duration_distribution_10h.png", dpi=180)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        roadbase = lambda ax: None
        for edge, color in zip(sorted(TARGET_EDGES), ("#d62728", "#1f77b4")):
            vals = [p["distance_to_J11_m"] for p in self.stop_positions if p["edge_id"] == edge]
            if vals:
                axes[0].hist(vals, bins=25, alpha=0.55, label=edge, color=color)
        axes[0].axvline(25, color="black", linestyle="--", linewidth=0.8)
        axes[0].axvline(50, color="black", linestyle=":", linewidth=0.8)
        axes[0].set_xlabel("沿车道至J11的距离 (m)")
        axes[0].set_ylabel("停止车辆样本数")
        axes[0].set_title("停止位置距J11的分布")
        axes[0].legend(fontsize=7)
        for edge, color in zip(sorted(TARGET_EDGES), ("#d62728", "#1f77b4")):
            vals = [p for p in self.stop_positions if p["edge_id"] == edge]
            if vals:
                axes[1].scatter([p["x_sumo"] for p in vals], [p["y_sumo"] for p in vals], s=1.2, alpha=0.16, color=color, label=edge)
        for lane_id in ("H_r1_c0_c1_E_0", "H_r1_c2_c1_W_0"):
            lane = self.lanes.get(lane_id)
            if lane:
                axes[1].plot([x for x, _ in lane["shape"]], [y for _, y in lane["shape"]], color="#222222", linewidth=1.5)
        axes[1].scatter([260], [260], marker="x", s=65, color="black", label="J11")
        axes[1].set_aspect("equal", adjustable="box")
        axes[1].set_xlabel("x (m, SUMO)")
        axes[1].set_ylabel("y (m, SUMO)")
        axes[1].set_title("停止车辆样本在两条车道上的位置")
        axes[1].legend(fontsize=7)
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(FIGURES / "edge_05_06_stop_positions_10h.png", dpi=180)
        plt.close(fig)

        # 放大J11入口区域时保持真实地图比例；
        # 上方距离直方图仍包含全部停车样本。
        fig, ax = plt.subplots(figsize=(12, 3.2))
        for edge in sorted(TARGET_EDGES):
            info = self.external_edges[edge]
            for lane in info["lanes"]:
                shape = lane["shape"]
                if len(shape) >= 2:
                    ax.plot([p[0] for p in shape], [p[1] for p in shape], color="#444444", linewidth=2.0, zorder=1)
            points = [p for p in self.stop_positions if p["edge_id"] == edge]
            ax.scatter([p["x_sumo"] for p in points], [p["y_sumo"] for p in points], s=1.0, alpha=0.14, color=colors.get(edge), label=edge, zorder=2)
        ax.scatter([260], [260], marker="x", s=70, color="black", label="J11", zorder=4)
        ax.set_xlim(180, 340)
        ax.set_ylim(250, 270)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (m, SUMO local Cartesian)")
        ax.set_ylabel("y (m)")
        ax.set_title("J11附近中心道路停止样本位置（显示范围约±80 m；全路段统计见位置CSV）")
        ax.grid(alpha=0.18)
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(FIGURES / "edge_05_06_stop_positions_near_J11_10h.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(edges))
        width = 0.36
        ent, left = [], []
        for edge in edges:
            ent.append(sum(e["entries"] for e in self.edge_hour[edge]))
            left.append(sum(e["exits"] for e in self.edge_hour[edge]))
        ax.bar(x - width / 2, ent, width, label="进入道路")
        ax.bar(x + width / 2, left, width, label="离开道路")
        ax.set_xticks(x, [e.replace("V_c1_", "V1_") for e in edges], rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("正式观测期道路进入/离开事件数")
        ax.set_title("J11四个入向道路流量比较")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        fig.savefig(FIGURES / "j11_approach_flow_10h.png", dpi=180)
        plt.close(fig)

    def write_summary_and_report(self):
        total_samples = self.trajectory_rows
        mult_keys = ["0", "1", "2", "3", "4+"]
        mult_summary = {k: {"vehicle_time_samples": self.reach_multiplicity[k], "share": self.reach_multiplicity[k] / total_samples if total_samples else 0.0} for k in mult_keys}
        rsu_summary = []
        for i, rsu in enumerate(self.rsus):
            rsu_summary.append({
                "rsu_id": self.rsu_ids[i], "junction_id": rsu["junction_id"],
                "unique_vehicles": len(self.rsu_vehicle_ids[i]),
                "mean_covered_vehicles_per_second": self.rsu_vehicle_samples[i] / len(self.times_seen),
                "max_covered_vehicles_per_second": self.rsu_max_per_second[i],
                "covered_vehicle_seconds": self.rsu_vehicle_samples[i],
                "exclusive_coverage_vehicle_seconds": self.rsu_exclusive_samples[i],
                "exclusive_coverage_share_all_vehicle_seconds": self.rsu_exclusive_samples[i] / total_samples,
            })
        pair_rows = []
        for (i, j), stats in self.pair_stats.items():
            union = stats["left_samples"] + stats["right_samples"] - stats["both_samples"]
            pair_rows.append({
                "rsu_a": self.rsu_ids[i], "rsu_b": self.rsu_ids[j],
                "overlap_vehicle_seconds": stats["both_samples"],
                "overlap_unique_vehicle_ids": len(stats["both_ids"]),
                "mean_both_covered_vehicles_per_second": stats["both_samples"] / len(self.times_seen),
                "max_both_covered_vehicles_per_second": stats["max_per_second"],
                "jaccard": stats["both_samples"] / union if union else 0.0,
            })
        pair_rows.sort(key=lambda r: r["overlap_vehicle_seconds"], reverse=True)
        state_durations = [span for spans in self.set_episode_spans.values() for span in spans]
        uncovered_spans = [e["last"] - e["start"] for e in self.uncovered_episodes]
        summary = {
            "analysis_time_basis": "SUMO post-simulationStep instantaneous snapshots at every integer second 601..36600",
            "trajectory_file": str(TRAJECTORY),
            "trajectory_sha256": sha256(TRAJECTORY),
            "trajectory_rows": total_samples,
            "unique_vehicle_ids_observed": len(self.vehicle_ever_ids),
            "timestamp_count": len(self.times_seen),
            "time_start_s": self.times_seen[0] if self.times_seen else None,
            "time_end_s": self.times_seen[-1] if self.times_seen else None,
            "coordinate_audit": {
                "coordinate_unit": "m",
                "coordinate_frame": "SUMO local Cartesian (project metadata coordinate type local Cartesian; net projParameter !)",
                "vehicle_coordinate_bounds_sumo": {"x_min": self.audit["min_xy"][0], "x_max": self.audit["max_xy"][0], "y_min": self.audit["min_xy"][1], "y_max": self.audit["max_xy"][1]},
                "vehicle_coordinate_bounds_model2": {"x_min": self.audit["min_model2_xy"][0], "x_max": self.audit["max_model2_xy"][0], "y_min": self.audit["min_model2_xy"][1], "y_max": self.audit["max_model2_xy"][1]},
                "shift_xy_m": list(self.shift),
                "transform_error_rows": self.audit["coordinate_shift_errors"],
                "rsu_original_radius_m": self.original_rsu_cfg["communication_radius_m"],
                "rsu_10h_radius_m": self.rsu_cfg["communication_radius_m"],
                "rsu_positions_unchanged": True,
                "distance_frame_consistent": self.audit["coordinate_shift_errors"] == 0,
            },
            "reachability_rule": "Euclidean distance <= 300 m; geometric reachability only, not a radio success/SINR assertion",
            "reachable_rsu_multiplicity": mult_summary,
            "share_with_any_rsu": 1 - mult_summary["0"]["share"],
            "share_with_two_or_more_rsus": sum(mult_summary[k]["share"] for k in ("2", "3", "4+")),
            "share_with_four_or_more_rsus": mult_summary["4+"]["share"],
            "vehicle_ids_never_reaching_any_rsu": len(self.vehicle_ever_ids - self.vehicle_ever_with_rsu),
            "vehicle_ids_with_any_uncovered_sample": len(self.vehicle_no_rsu_ids),
            "uncovered_vehicle_seconds": self.reach_multiplicity["0"],
            "uncovered_episode_count": len(self.uncovered_episodes),
            "uncovered_episode_sample_span_s": describe(uncovered_spans),
            "longest_uncovered_episode_sample_span_s": max(uncovered_spans, default=0),
            "rsu_coverage": rsu_summary,
            "pairwise_overlap_top10": pair_rows[:10],
            "exact_reachable_set_combinations": len(self.combo_samples),
            "most_common_exact_reachable_sets": [
                {"reachable_rsu_ids": ";".join(self.rsu_ids[i] for i in k), "vehicle_time_samples": n, "share": n / total_samples}
                for k, n in self.combo_samples.most_common(10)
            ],
            "reachable_set_changes": {
                "total_transitions": self.reach_changes,
                "changes_per_changed_vehicle_stats": None,
                "changes_per_all_vehicle_stats": None,
                "hourly_counts": self.reach_changes_by_hour,
                "state_episode_count": self.state_episode_count,
                "state_episode_sample_span_stats_s": describe(state_durations),
                "interpretation": "A change in the set of geometric RSU coverage disks; not evidence of an actual handover, attachment, or service migration.",
            },
            "dwell_episode_count": len(self.dwell_episodes),
            "dwell_censoring_counts_by_reason": {f"{r}|{why}": n for (r, why), n in self.dwell_censor_by_rsu_reason.items()},
            "stop_analysis": {
                "threshold_speed_lt_mps": STOP_SPEED_MPS,
                "previous_A1_10h_generator_threshold_mps": STOP_SPEED_MPS,
                "stopped_sample_count_by_edge": dict(self.stop_sample_count),
                "stop_episode_count_by_edge": {e: sum(r["edge_id"] == e for r in self.stop_episodes) for e in sorted(TARGET_EDGES)},
                "maximum_lane_centerline_residual_m": self.stop_max_residual,
                "maximum_lane_position_to_shape_distance_mismatch": self.stop_max_lane_distance_mismatch,
            },
            "j11": read_json(TRAFFIC / "j11_traffic_control_analysis.json"),
            "input_files": {str(p): sha256(p) for p in [TRAJECTORY, EVENTS, NET_XML, NOD_XML, EDG_XML, RSU_10H, RSU_ORIGINAL, VEHROUTE]},
            "audit": self.audit,
        }
        # 从变更日志精确统计逐车辆变化次数，不把全部行保存在内存中。
        changes_by_vehicle = collections.Counter()
        with (COVERAGE / "vehicle_reachable_set_changes_300m.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                changes_by_vehicle[row["vehicle_id"]] += 1
        vals = list(changes_by_vehicle.values())
        summary["reachable_set_changes"]["vehicle_ids_with_change"] = len(vals)
        summary["reachable_set_changes"]["changes_per_changed_vehicle_stats"] = describe(vals)
        summary["reachable_set_changes"]["changes_per_all_vehicle_stats"] = describe([changes_by_vehicle.get(v, 0) for v in self.vehicle_ever_ids])
        write_json(COVERAGE / "coverage_summary_300m.json", summary)
        self.write_report(summary, rsu_summary, pair_rows)

    def write_report(self, summary, rsu_summary, pair_rows):
        mult = summary["reachable_rsu_multiplicity"]
        rsu_dwell = list(csv.DictReader((DWELL / "vehicle_rsu_dwell_summary_300m.csv").open(encoding="utf-8-sig", newline="")))
        dwell_by_id = {r["rsu_id"]: r for r in rsu_dwell}
        target_stats = {}
        all_hour_rows = list(csv.DictReader((TRAFFIC / "edge_05_06_per_hour_10h.csv").open(encoding="utf-8-sig", newline="")))
        for edge in sorted(TARGET_EDGES):
            rows = [r for r in all_hour_rows if r["edge_id"] == edge]
            target_stats[edge] = {
                "samples": sum(int(r["vehicle_samples"]) for r in rows),
                "stopped": sum(int(r["stopped_vehicle_samples"]) for r in rows),
                "speed": sum(float(r["mean_speed_mps_vehicle_sample_weighted"] or 0) * int(r["vehicle_samples"]) for r in rows) / max(1, sum(int(r["vehicle_samples"]) for r in rows)),
                "max": max(int(r["max_vehicles_same_second"]) for r in rows),
                "entered": sum(int(r["entered_edge_count"]) for r in rows),
                "left": sum(int(r["left_edge_count"]) for r in rows),
            }
        edge_compare = []
        for edge in sorted(self.j11_in):
            rows = [r for r in all_hour_rows if r["edge_id"] == edge]
            n = sum(int(r["vehicle_samples"]) for r in rows)
            stopped = sum(int(r["stopped_vehicle_samples"]) for r in rows)
            speed = sum(float(r["mean_speed_mps_vehicle_sample_weighted"] or 0) * int(r["vehicle_samples"]) for r in rows) / max(1, n)
            edge_compare.append((edge, n, stopped / n if n else 0, speed, sum(int(r["entered_edge_count"]) for r in rows), sum(int(r["left_edge_count"]) for r in rows)))
        stop_by_edge = {e: [r for r in self.stop_episodes if r["edge_id"] == e] for e in sorted(TARGET_EDGES)}
        positions_by_edge = {e: [r["distance_to_J11_m"] for r in self.stop_positions if r["edge_id"] == e] for e in sorted(TARGET_EDGES)}
        j11 = summary["j11"]
        lines = [
            "# A1_10h 300 m RSU覆盖与中心道路停车专项分析报告",
            "",
            f"分析输入轨迹：`{TRAJECTORY}`",
            f"分析区间：{START}–{END} s，1 s瞬时位置采样；车辆样本 {self.trajectory_rows:,} 条，唯一车辆 {len(self.vehicle_ever_ids):,} 辆。未运行SUMO，未改写源轨迹、路网、OD或RSU配置。",
            "",
            "## 1. 先给结论",
            "",
            f"- **300 m几何覆盖：**在全部 {self.trajectory_rows:,} 个车辆-时隙样本中，{mult['0']['share']:.3%} 没有任何RSU几何可达，{mult['2']['share'] + mult['3']['share'] + mult['4+']['share']:.3%} 同时可达两个及以上RSU，{mult['4+']['share']:.3%} 同时可达至少四个RSU。这个半径带来明显覆盖重叠；是否称为“过度”取决于模型2是否允许多节点候选及其关联/干扰规则，本次不把几何覆盖当作链路成功。",
            f"- 覆盖驻留时间按连续快照首末时刻差计算，口径为`(N−1)×1 s`；窗口边界与离网区间单独删失。九个RSU差异见驻留表，不能把每个RSU覆盖车辆数相加当作系统车辆数。",
            f"- **中心停车：**两条目标道路以`speed < {STOP_SPEED_MPS:g} m/s`从轨迹逐样本重新统计。全网比例之外，目标路段的停车位置、连续停止样本段和四个J11入向对照见后文。停车样本较集中于J11时，只能说明位置关联，不能单凭此认定让行是唯一原因。",
            f"- **模型2适用性：**车辆移动轨迹可作为算法开发的移动性输入；将300 m圆盘几何关系作为可达候选集合可以，但模型2若要求实际链路可用性，还需另外提供其传播、带宽、发射功率、干扰和门限等参数。现有轨迹/覆盖分析不生成这些无线状态。",
            "",
            "## 2. 坐标系与RSU配置审计",
            "",
            f"- 网络：`{NET_XML}`；SUMO `<location>`为`{self.location}`，项目`network_config.json`将坐标系标注为local Cartesian、单位m。网络节点J00–J22坐标来自`.nod.xml`，与`.net.xml`中同ID外部junction坐标一致。",
            f"- 轨迹SUMO坐标范围：x={self.audit['min_xy'][0]:.3f}–{self.audit['max_xy'][0]:.3f} m，y={self.audit['min_xy'][1]:.3f}–{self.audit['max_xy'][1]:.3f} m；model2范围为x={self.audit['min_model2_xy'][0]:.3f}–{self.audit['max_model2_xy'][0]:.3f} m，y={self.audit['min_model2_xy'][1]:.3f}–{self.audit['max_model2_xy'][1]:.3f} m。全量坐标平移错误行数：{self.audit['coordinate_shift_errors']}。",
            f"- `rsu_config_10h.json`含9个原RSU位置、300 m半径；原始`rsu_config.json`仍为260 m。逐ID坐标及model2 `+3.5 m`映射一致。距离使用轨迹`x,y`与RSU `x_m,y_m`，或等价地使用两者model2坐标；本次未将车辆model2坐标和RSU原始坐标混用，也未重复平移。",
            "- 几何覆盖条件为`√((x−x_r)²+(y−y_r)²) ≤ 300 m`。这是平面欧氏距离筛选，不表示已验证SINR、LoS/NLoS、最低速率或可靠通信。",
            "",
            "## 3. 300 m覆盖统计",
            "",
            "### 3.1 同时可达RSU数量",
            "",
            "| 同时可达RSU数 | 车辆-时隙样本 | 占比 |",
            "|---:|---:|---:|",
        ]
        for k in ("0", "1", "2", "3", "4+"):
            lines.append(f"| {k} | {mult[k]['vehicle_time_samples']:,} | {mult[k]['share']:.3%} |")
        lines += [
            "",
            f"存在至少一个无RSU可达样本的车辆数：{len(self.vehicle_no_rsu_ids):,}；这些车辆在无覆盖样本上合计 {self.reach_multiplicity['0']:,} vehicle-seconds。连续无覆盖区间数 {len(self.uncovered_episodes):,}，最长首末样本跨度 {summary['longest_uncovered_episode_sample_span_s']} s。注意，‘曾有无覆盖样本车辆数’和‘全程都没有覆盖的车辆数’不是同一指标；全程从未覆盖车辆数为 {sum(self.vehicle_reach_counts.get(v,0)==0 for v in self.vehicle_ever_ids):,}。",
            "",
            "### 3.2 九个RSU覆盖负载",
            "",
            "| RSU | 路口 | 唯一车辆ID数 | 平均每秒覆盖活动车辆 | 最大每秒 | 累计车辆-秒 | 单站独占覆盖车辆-秒 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in rsu_summary:
            lines.append(f"| {r['rsu_id']} | {r['junction_id']} | {r['unique_vehicles']:,} | {r['mean_covered_vehicles_per_second']:.3f} | {r['max_covered_vehicles_per_second']} | {r['covered_vehicle_seconds']:,} | {r['exclusive_coverage_vehicle_seconds']:,} |")
        lines += [
            "",
            "相同车辆在不同RSU的唯一ID及覆盖秒数可重复出现；表内站点计数不可相加成独立车辆数或计算负载。‘单站独占’指该车辆-时隙样本的可达集合只有该RSU。",
            "",
            "### 3.3 覆盖重叠与集合变化",
            "",
            f"同时可达≥2个RSU的比例为 {summary['share_with_two_or_more_rsus']:.3%}；≥4个为 {summary['share_with_four_or_more_rsus']:.3%}。最常见的精确覆盖集合及两两重叠见`../analysis_300m/coverage/reachable_set_combinations_300m.csv`与`../analysis_300m/coverage/rsu_overlap_statistics_300m.csv`。两两Jaccard按车辆-时隙覆盖集合计算，不是地图面积重叠率。",
            f"逐秒几何可达集合变化 {self.reach_changes:,} 次，小时计数：{', '.join(map(str, self.reach_changes_by_hour))}；集合状态平均持续时间以首末覆盖样本跨度统计，见`../analysis_300m/coverage/coverage_summary_300m.json`。这些是覆盖圆成员变化，不等于实际网络切换、关联或服务迁移。",
            "",
            "## 4. 车辆-RSU驻留时间与删失",
            "",
            "每个车辆-RSU连续覆盖段以连续1秒样本定义；驻留主指标为最后一个覆盖快照时间减第一个快照时间，即`(N−1)×1 s`。`sample_equivalent_s=N×1 s`只表示覆盖快照计数，不作为连续驻留时间。真实边界跨越时刻受1秒采样限制，不能恢复亚秒值。",
            "",
            "| RSU | 覆盖段总数 | 未删失段数 | 左删失 | 观测结束右删失 | 网络离网区间删失 | 均值(s) | 中位数(s) | P90(s) | P95(s) | 最大(s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for rid in self.rsu_ids + ["ALL_RSU"]:
            r = dwell_by_id[rid]
            def fmt(v): return "—" if v in (None, "") else f"{float(v):.2f}"
            lines.append(f"| {rid} | {int(r['episode_count_total']):,} | {int(r['complete_uncensored_episode_count']):,} | {int(r['left_censored_count'])} | {int(r['observation_right_censored_count'])} | {int(r['network_exit_interval_censored_count'])} | {fmt(r['mean_dwell_sample_span_s_uncensored'])} | {fmt(r['median_dwell_sample_span_s_uncensored'])} | {fmt(r['p90_dwell_sample_span_s_uncensored'])} | {fmt(r['p95_dwell_sample_span_s_uncensored'])} | {fmt(r['max_dwell_sample_span_s_uncensored'])} |")
        lines += [
            "",
            "左删失：观测起始时覆盖且该车在601 s前已depart；右删失：36600 s样本仍覆盖且车辆结束时仍在网；网络离网区间删失：最后覆盖样本后一个仿真步内发生arrived，离网事件限定了车辆活动终点，但未定位这一秒内穿越RSU圆边界的精确时刻。删失段没有混入未删失驻留时长分位数。覆盖在下一秒样本变为不可达的区间列为可观测覆盖边界，但进入/离开边界仍只能定位在相邻样本区间。",
            "",
            "![九个RSU驻留样本跨度分布](../analysis_300m/figures/rsu_dwell_distributions_300m.png)",
            "",
            "## 5. 中心道路停车与流量",
            "",
            f"停车阈值经核对为`speed < {STOP_SPEED_MPS:g} m/s`：既有10小时生成程序逐秒统计也使用同一阈值；本报告重新从原始轨迹应用该阈值。停止数据是瞬时速度样本，不是观测到的完整一秒持续停车。连续停止样本段报告首末样本跨度`(N−1)×1 s`；亚秒停车起止时间不可从本轨迹恢复。",
            "",
            "### 5.1 J11四个入向道路对照",
            "",
            "| J11入向边 | 角色 | 车辆样本 | 停止样本占比 | 样本加权均速(m/s) | 最大同秒车辆 | 进入/离开事件 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for edge, n, share, speed, ent, left in edge_compare:
            lines.append(f"| {edge} | {'05/06目标' if edge in TARGET_EDGES else '其他J11入向'} | {n:,} | {share:.2%} | {speed:.3f} | {max(int(r['max_vehicles_same_second']) for r in all_hour_rows if r['edge_id']==edge)} | {ent}/{left} |")
        lines += ["", "目标道路经过J11后的观测转向计数：", "", "| 入向道路 | 转向 | 出向道路 | 连接状态 | 观测转向数 | 该入向占比 |", "|---|---|---|---|---:|---:|"]
        target_movements = [m for m in j11["connections"] if m["from_edge"] in TARGET_EDGES]
        movement_totals = {edge: sum(int(m["observed_trajectory_movement_count"]) for m in target_movements if m["from_edge"] == edge) for edge in TARGET_EDGES}
        direction_names = {"s": "直行", "r": "右转", "l": "左转"}
        for m in target_movements:
            total = movement_totals[m["from_edge"]]
            count = int(m["observed_trajectory_movement_count"])
            lines.append(f"| {m['from_edge']} | {direction_names.get(m['direction'], m['direction'])} | {m['to_edge']} | {m['state']} | {count:,} | {count / total:.1%} |")
        lines.append("")
        for edge in sorted(TARGET_EDGES):
            edge_hours = sorted((r for r in all_hour_rows if r["edge_id"] == edge), key=lambda r: int(r["hour_index"]))
            net_flow = [int(r["entered_edge_count"]) - int(r["left_edge_count"]) for r in edge_hours]
            lines.append(f"- `{edge}`逐小时进入−离开差为 `{', '.join(map(str, net_flow))}`；10小时累计进入/离开为 {target_stats[edge]['entered']}/{target_stats[edge]['left']}。差值多次正负交替，没有持续为正的小时序列；边界上的车辆可能使首末统计不相等，因此该指标不等于排队长度。")
        lines += [
            "",
            "目标两条道路的逐小时速度/停止比例、逐秒车辆数、道路流入流出及逐车辆通行记录在`../analysis_300m/traffic/` CSV中。进入/离开基于连续车辆轨迹edge变化和SUMO departed/arrived事件；首个601 s快照可能是观测窗左边界上的既有车辆，不能当成正式窗口内刚进入。单秒边界转移只能定位到相邻1秒采样区间。观测到的直行、左右转数量接近，没有单一出向占主导的迹象；覆盖窗口边界上已在路网内车辆的转向可能无法完整归入正式窗口。",
            "",
            "### 5.2 停车样本空间位置与停止段",
            "",
        ]
        for edge in sorted(TARGET_EDGES):
            ep = stop_by_edge[edge]
            ds = positions_by_edge[edge]
            spans = [int(r['stop_sample_span_s']) for r in ep if not int(r['right_censored'])]
            near25 = sum(d <= 25 for d in ds)
            near50 = sum(d <= 50 for d in ds)
            st = describe(spans)
            lines.append(f"- `{edge}`：停止样本 {self.stop_sample_count[edge]:,}，占本路段车辆样本 {target_stats[edge]['stopped']/max(1,target_stats[edge]['samples']):.2%}；连续停止样本段 {len(ep):,}，首末样本跨度均值/中位数/P90/P95/最大值 = {fmt(st['mean'])}/{fmt(st['median'])}/{fmt(st['p90'])}/{fmt(st['p95'])}/{fmt(st['max'])} s。距J11≤25 m的停止样本 {near25:,}（{near25/max(1,len(ds)):.2%}），≤50 m为 {near50:,}（{near50/max(1,len(ds)):.2%}）；距J11中位数 {statistics.median(ds):.2f} m。")
        lines += [
            "",
            f"停车点沿SUMO车道shape正交投影，最大中心线残差 {self.stop_max_residual:.6g} m；lane_position推算的J11剩余距离与shape投影最大差 {self.stop_max_lane_distance_mismatch:.6g} m。两条目标边都以J11为edge终点，距离按`lane_length−lane_position`计算。该位置分析是停止车辆中心点分布，不能据此计算排队长度。",
            "",
            "![两条中心道路停止样本位置和距J11分布](../analysis_300m/figures/edge_05_06_stop_positions_10h.png)",
            "",
            "![J11附近中心道路停止点空间分布](../analysis_300m/figures/edge_05_06_stop_positions_near_J11_10h.png)",
            "",
            "![中心道路逐小时速度与停止样本比例](../analysis_300m/figures/edge_05_06_mean_speed_per_hour_10h.png)",
            "",
            "![中心道路逐秒车辆数量](../analysis_300m/figures/edge_05_06_vehicle_count_per_second_10h.png)",
            "",
            "![连续停止样本段跨度分布](../analysis_300m/figures/edge_05_06_stop_duration_distribution_10h.png)",
            "",
            "![J11四向入流与出流比较](../analysis_300m/figures/j11_approach_flow_10h.png)",
            "",
            "### 5.3 J11交通组织及停车原因判断",
            "",
            f"`scenario_A.net.xml`中J11为`type={j11.get('junction_type')}`，全网`tlLogic`数量为{j11.get('traffic_light_logic_count_in_net')}，未配置J11信号相位程序。J11入向连接状态按方向列于`../analysis_300m/traffic/j11_movements_10h.csv`：两条目标横向入口05/06的右/直/左连接状态均为`m`；北/南向各有两条`M`和一条`m`。`M/m`是网络连接的优先级状态属性，不是车辆逐秒让行事件。",
            "",
            "**证据分级：**",
            "",
            "- **直接观测：**目标道路停止速度样本、停止样本位置、每秒道路占用、edge变化流量和J11网络连接状态均由本地轨迹/网络文件读取；两条目标横向路与北/南向入口在速度、停车比例上可以直接比较。",
            "- **可能原因：**两条横向目标入向的10小时进入量为2,492和2,475辆，与北/南入向的2,456和2,425辆接近，但目标路停止样本占比为42.10%和42.50%，北/南向仅2.18%和1.07%；目标停止点中约72%–73%距J11不超过25 m。网络记录的目标转向均为`m`，北/南向则多为`M`。这些位置、流量和连接状态共同支持‘优先权冲突/让行等待’是可能因素，也说明单纯由入口总流量不均衡解释不充分；但不构成逐车因果证明。道路是单车道，车辆停在上游可能影响后车，这只能作为机制解释。",
            "- **目前无法确认：**没有逐步right-of-way判定、冲突车辆配对、每个车辆的让行原因或停车原因标签；无法把每个停止事件因果归结为`m`、某条特定转向或OD路线。网内没有信号灯，故不能解释为红灯等待。也不能仅凭停车快照推算排队长度。",
            "",
            "## 6. 模型2兼容性与建议",
            "",
            "1. 通过坐标审计的逐秒车辆轨迹可继续作为模型2移动性输入；车辆ID、位置、速度、道路/车道均在原始CSV中。",
            "2. 300 m几何筛选结果可生成车辆的RSU可达候选集合，但不能直接宣称通信成功；服务节点选择仍应结合模型2的其他可达/资源条件。",
            "3. 未来LoS/NLoS模型至少需要模型指定的UAV三维位置/高度、车辆到UAV三维距离与仰角、环境参数及LoS/NLoS路径损耗参数；现有轨迹没有UAV连续位置、建筑遮挡、无线干扰/信道快照和传输成功标签。本报告不补造这些输入。",
            "4. 建议本轮先保留现有priority路网作为可复现实验基准，并把J11横向局部停车列为环境特征；只有在研究者明确需要隔离交通控制效应时，再另设交通控制对照场景，不在本数据分析中改网或改控制。",
            "",
            "## 7. 输出文件",
            "",
            "- 覆盖：`../analysis_300m/coverage/vehicle_rsu_reachability_300m.csv`、`../analysis_300m/coverage/rsu_vehicle_coverage_per_second_300m.csv`、`../analysis_300m/coverage/vehicle_reachable_set_changes_300m.csv`、`../analysis_300m/coverage/rsu_overlap_statistics_300m.csv`、`../analysis_300m/coverage/coverage_summary_300m.json`、`../analysis_300m/coverage/rsu_coordinate_audit.csv`、`../analysis_300m/coverage/rsu_config_audit.json`。",
            "- 驻留：`../analysis_300m/dwell/vehicle_rsu_dwell_episodes_300m.csv`、`../analysis_300m/dwell/vehicle_rsu_dwell_summary_300m.csv`、`../analysis_300m/dwell/rsu_dwell_distribution_300m.csv`、`../analysis_300m/dwell/dwell_censoring_summary_300m.csv`。",
            "- 道路：`../analysis_300m/traffic/edge_05_06_flow_10h.csv`、`../analysis_300m/traffic/edge_05_06_stop_episodes_10h.csv`、`../analysis_300m/traffic/edge_05_06_per_hour_10h.csv`、`../analysis_300m/traffic/edge_05_06_per_second_10h.csv`、`../analysis_300m/traffic/edge_05_06_stop_position_10h.csv`、`../analysis_300m/traffic/j11_traffic_control_analysis.json`。",
            "- 图表：`../analysis_300m/figures/`下RSU覆盖、轨迹热力、重叠、逐小时覆盖、可达集合变化、驻留及J11停车图。",
            "- 可复用分析程序：`../analysis_300m/scripts/analyze_A1_10h_300m.py`。",
            "",
            "## 8. 数据局限",
            "",
            "本分析识别的是每秒后步进位置的几何覆盖和速度阈值样本。未执行LoS/NLoS、SINR或传输速率仿真；未将覆盖集合变化当成通信切换；未用车道停车样本估计排队长度；J11的`M/m`状态只作为网络配置证据，不当作逐车等待事件。驻留和停车的亚秒边界无法从1秒采样精确恢复。",
            "",
        ]
        FINAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
        FINAL_REPORT.write_text("\n".join(lines), encoding="utf-8")


def setup_matplotlib():
    font = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font.is_file():
        from matplotlib.font_manager import FontProperties
        plt.rcParams["font.family"] = FontProperties(fname=str(font)).get_name()
    plt.rcParams["axes.unicode_minus"] = False


def run_route_audit(analyzer: Analyzer):
    external = analyzer.external_edges
    for _, vehicle in ET.iterparse(VEHROUTE, events=("end",)):
        if vehicle.tag != "vehicle":
            continue
        analyzer.route_vehicle_count += 1
        route = vehicle.find("route")
        if route is not None:
            ids = [e for e in route.get("edges", "").split() if e in external]
            for e in ids:
                analyzer.route_edge_counts[e] += 1
            for a, b in zip(ids[:-1], ids[1:]):
                if (a, b) in analyzer.movements:
                    analyzer.route_movements[(a, b)] += 1
        vehicle.clear()


def main():
    setup_matplotlib()
    analyzer = Analyzer()
    run_route_audit(analyzer)
    print("Starting one-pass read-only A1_10h trajectory analysis.", flush=True)
    analyzer.run()
    print(json.dumps({
        "trajectory_rows": analyzer.trajectory_rows,
        "timestamp_count": len(analyzer.times_seen),
        "reachability_distribution": {k: analyzer.reach_multiplicity[k] for k in ("0", "1", "2", "3", "4+")},
        "reach_changes": analyzer.reach_changes,
        "dwell_episodes": len(analyzer.dwell_episodes),
        "stop_episodes": len(analyzer.stop_episodes),
        "route_vehicle_count": analyzer.route_vehicle_count,
            "report": str(FINAL_REPORT),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
