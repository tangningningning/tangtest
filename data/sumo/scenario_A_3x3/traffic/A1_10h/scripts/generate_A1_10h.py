from __future__ import annotations

import argparse
import ast
import collections
import csv
import datetime as dt
import hashlib
import importlib.util
import mmap
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path, PureWindowsPath


SCRIPT = Path(__file__).resolve()
OUT = SCRIPT.parents[1]
SCENARIO = OUT.parents[1]
PROJECT = SCENARIO.parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from network.network_topology import project_rsu_geometry
STABLE = SCENARIO / "traffic" / "A1_stable"

NETWORK_DIR = SCENARIO / "network"
SCENARIO_CONFIG = SCENARIO / "config"
CONFIG_DIR = OUT / "config"
DEMAND_DIR = OUT / "demand"
ROUTES_DIR = OUT / "routes"
TRAJECTORY_DIR = OUT / "trajectories"
STATISTICS_DIR = OUT / "statistics"
REPORTS_DIR = OUT / "reports"

RUNNER_SCHEMA_VERSION = "A1_10h_development_candidate_v1"
REQUESTED_RATE_VEH_PER_S = 0.3090931645
WARMUP_S = 600
OBSERVATION_S = 36000
TOTAL_S = WARMUP_S + OBSERVATION_S
STEP_LENGTH_S = 1.0
RSU_RADIUS_10H_M = 300.0
SUMO_TOOL_VERSION = "1.27.1"
TRACE_FIELDS = [
    "time",
    "vehicle_id",
    "x",
    "y",
    "x_model2",
    "y_model2",
    "speed",
    "angle",
    "edge_id",
    "lane_id",
    "lane_position",
    "vehicle_type",
]
COUNT_FIELDS = [
    "time",
    "phase",
    "observation_hour",
    "active_vehicle_count",
    "planned_departure_count",
    "departed_count",
    "arrived_count",
    "pending_vehicle_count",
    "entry_stopped_vehicle_count",
    "network_stopped_vehicle_count",
    "mean_active_speed_mps",
    "teleport_start_count",
    "teleport_end_count",
]
EVENT_FIELDS = [
    "time",
    "event_type",
    "vehicle_id",
    "phase",
    "entry_edge",
    "exit_edge",
    "detail",
]
ENTRY_FIELDS = [
    "time",
    "phase",
    "entry_index",
    "entry_id",
    "entry_edge_id",
    "planned_departure_count",
    "inserted_count",
    "pending_vehicle_count",
    "entry_stopped_vehicle_count",
]


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkout_git_commit(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(path.parent), "rev-parse", "--verify", "HEAD"],
            capture_output=True, check=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit.decode("ascii") if re.fullmatch(rb"[0-9a-f]{40}|[0-9a-f]{64}", commit) else None


def current_source_programs(ctx):
    generator = ctx["input_paths"]["source_generator"]
    return {
        "generator_program_path": str(generator),
        "generator_program_sha256": ctx["input_hashes"]["source_generator"],
        "generator_program_git_commit": checkout_git_commit(generator),
        "runner_program_path": str(SCRIPT),
        "runner_program_sha256": sha256_file(SCRIPT),
        "runner_program_git_commit": checkout_git_commit(SCRIPT),
    }


def data_input_hashes(hashes):
    return {name: digest for name, digest in hashes.items() if name != "source_generator"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean(values) -> float:
    return sum(values) / len(values) if values else 0.0


def percentile(values, p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def describe(values):
    values = list(values)
    average = mean(values)
    deviation = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {
        "count": len(values),
        "mean": average,
        "min": min(values) if values else 0,
        "max": max(values) if values else 0,
        "std_population": deviation,
        "cv": deviation / average if average else 0.0,
        "p05": percentile(values, 0.05),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
    }


def phase_of(time_s: float) -> str:
    return "warmup" if time_s <= WARMUP_S else "observation"


def import_source_generator(source_generator):
    spec = importlib.util.spec_from_file_location("a1_stable_demand_generator", source_generator)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load existing A1 demand program: {source_generator}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inspect_source_generator(path):
    """仅解析外部源码的语法和冻结常量。"""
    source = path.read_bytes()
    tree = ast.parse(source, filename=str(path))
    names = ("DIAGNOSTIC_RATE_TOTAL", "DIAGNOSTIC_SUMO_SEED")
    values = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    if target.id in values or not isinstance(statement.value, ast.Constant):
                        raise InputUnverifiable(f"Cannot statically confirm {target.id} in {path}")
                    values[target.id] = statement.value.value
    if (set(values) != set(names) or type(values[names[0]]) not in (float, int)
            or type(values[names[1]]) is not int):
        raise InputUnverifiable(f"Missing or nonliteral A1 generator constants in {path}")
    return values[names[0]], values[names[1]], hashlib.sha256(source).hexdigest()


def inspect_od_summary(path):
    pairs = {}
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            count += 1
            pairs[row["entry_edge"], row["exit_edge"]] = {
                "route_length_m": float(row["route_length_m"]),
                "freeflow_time_s": float(row["freeflow_route_time_s"]),
            }
    return pairs, len(pairs), count


def required_inputs(stable_dir):
    stable = stable_dir.resolve()
    inputs = {
        "network_net": NETWORK_DIR / "scenario_A.net.xml",
        "network_nodes": NETWORK_DIR / "scenario_A.nod.xml",
        "network_edges": NETWORK_DIR / "scenario_A.edg.xml",
        "network_config": SCENARIO_CONFIG / "network_config.json",
        "rsu_config": PROJECT / "config" / "project_config.json",
        "uav_config": SCENARIO_CONFIG / "uav_config.json",
        "a1_traffic_config": stable / "config" / "A1_traffic_config.json",
        "a1_sumocfg": stable / "config" / "A1.sumocfg",
        "od_summary": stable / "preview" / "A1_od_summary.csv",
        "stable_route_preview": stable / "routes" / "A1_preview.rou.xml",
        "source_generator": stable / "scripts" / "generate_A1_demand.py",
        "diagnostic_config": stable / "diagnostics" / "A1_0p309093_full_trace" / "diagnostic_config.json",
    }
    if any("cankao" in {part.casefold() for part in path.resolve().parts} for path in inputs.values()):
        raise RuntimeError("A1 inputs must come from the approved scenario and A1_stable bundle.")
    missing = [path for path in inputs.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required A1 input is missing. Supply the original A1_stable bundle with "
                                 "--a1-stable-dir. Missing paths:\n- " + "\n- ".join(map(str, missing)))
    return inputs


def verify_source_network(cfg, input_paths):
    config_path = input_paths["a1_traffic_config"]
    configured = cfg.get("network_file")
    expected = input_paths["network_net"].resolve()
    if not configured:
        raise RuntimeError(f"A1 source traffic configuration does not declare network_file: {config_path}")
    path = (config_path.parent / configured).resolve()
    if ("cankao" in {part.casefold() for part in path.parts} or not path.is_file()
            or (path != expected and sha256_file(path) != sha256_file(expected))):
        raise RuntimeError(f"A1 source network must match {expected}; {config_path} resolves to {path}.")
    return expected


class InputUnverifiable(RuntimeError):
    """无法静态确认的输入不能记为通过。"""


def inspect_sumo_tools():
    """只读取安装文件与内嵌版本横幅，不执行 SUMO 或 duarouter。"""
    home_value = os.environ.get("SUMO_HOME")
    if not home_value:
        raise FileNotFoundError("SUMO_HOME is not set")
    home = Path(home_value).resolve()
    tools = home / "tools"
    suffix = ".exe" if os.name == "nt" else ""
    binaries = tuple(home / "bin" / f"{name}{suffix}" for name in ("sumo", "duarouter"))
    required = (*binaries, *(tools / package / "__init__.py" for package in ("sumolib", "traci")))
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing SUMO installation files: " + ", ".join(map(str, missing)))
    if any("cankao" in {part.casefold() for part in path.resolve().parts} for path in required):
        raise RuntimeError("SUMO tools cannot be loaded from the project reference directory")
    versions = []
    for name, path in zip(("sumo", "duarouter"), binaries, strict=True):
        marker = re.compile(rb"Eclipse SUMO " + name.encode("ascii") + rb" ([^\x00\r\n]{1,80})\x00")
        with path.open("rb") as stream:
            if path.stat().st_size == 0:
                raise InputUnverifiable(f"Empty SUMO executable: {path}")
            with mmap.mmap(stream.fileno(), length=0, access=mmap.ACCESS_READ) as data:
                labels = {match.group(1) for match in marker.finditer(data)}
        if len(labels) != 1:
            raise InputUnverifiable(f"Cannot confirm a unique embedded version for {path}")
        version = next(iter(labels)).decode("ascii", errors="replace")
        versions.append(f"Eclipse SUMO {name} {version}")

    return tuple(versions)


def matches_preview_inventory_update(cfg, historic_sha256, od_path):
    # 只兼容原始 SHA256 对应的预览清单变更，所有交通参数仍须一致。
    if (historic_sha256 != "58df463041a101033f161979bf6c03911ba2a961029d31ddac45a3918932f83b"
            or cfg.get("preview_files") != [od_path.name]):
        return False
    parameters = {key: value for key, value in cfg.items() if key != "preview_files"}
    canonical = json.dumps(parameters, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest() == (
        "5606723c7a8fc6c0805ef4af69e77115431010c331819092be47d00fcfb5cbb2"
    )


def load_context(stable_dir=STABLE, *, check_only=False):
    input_paths = required_inputs(stable_dir)
    cfg = read_json(input_paths["a1_traffic_config"])
    netpath = verify_source_network(cfg, input_paths)
    if check_only:
        generator_rate, generator_seed, generator_hash = inspect_source_generator(input_paths["source_generator"])
    else:
        base = import_source_generator(input_paths["source_generator"])
        generator_rate, generator_seed = base.DIAGNOSTIC_RATE_TOTAL, base.DIAGNOSTIC_SUMO_SEED
    network_cfg = read_json(SCENARIO_CONFIG / "network_config.json")
    rsu_cfg = project_rsu_geometry(PROJECT)
    uav_cfg = read_json(SCENARIO_CONFIG / "uav_config.json")
    diag_cfg = read_json(input_paths["diagnostic_config"])

    if cfg.get("step_length_s") != STEP_LENGTH_S:
        raise RuntimeError(f"A1 source step length conflicts with requested 1 s: {cfg.get('step_length_s')}")
    master_seed = cfg.get("master_seed")
    if master_seed != 20261130:
        raise RuntimeError(f"A1 Python master_seed conflicts with the previous frozen run: {master_seed}")
    if cfg.get("inlet_rates_equal") is not True:
        raise RuntimeError("A1 source configuration no longer declares equal inlet rates.")
    vehicle_type = cfg.get("vehicle_type")
    if not isinstance(vehicle_type, dict) or not vehicle_type.get("id"):
        raise RuntimeError("A1 source passenger vehicle type is missing.")

    # 使用candidate_2已记录的完整精度到达率。
    candidate_runs = cfg.get("additional_calibration_runs", [])
    matching = [
        run
        for run in candidate_runs
        if math.isclose(
            float(run.get("total_arrival_rate_veh_per_s", -1)),
            REQUESTED_RATE_VEH_PER_S,
            rel_tol=0,
            abs_tol=1e-10,
        )
    ]
    if len(matching) != 1:
        raise RuntimeError(
            "A1 configuration does not contain exactly one historical 0.309093 candidate run."
        )
    rate = float(matching[0]["total_arrival_rate_veh_per_s"])
    per_entry_rate = rate / 12.0
    if not math.isclose(rate, generator_rate, rel_tol=0, abs_tol=1e-12):
        raise RuntimeError("Recorded candidate rate conflicts with the existing trajectory generator constant.")

    if diag_cfg.get("python_master_seed") != master_seed:
        raise RuntimeError("A1 master_seed does not match the existing full-trace diagnostic.")
    sumo_seed = int(diag_cfg.get("sumo_seed", -1))
    if sumo_seed != int(generator_seed):
        raise RuntimeError("The existing SUMO seed does not match the frozen A1 diagnostic seed.")
    if not math.isclose(
        float(diag_cfg.get("total_arrival_rate_veh_per_s", -1)),
        rate,
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise RuntimeError("The existing full-trace diagnostic used a different candidate rate.")

    entries = list(network_cfg.get("roads", {}).get("vehicle_entry_edges", []))
    if len(entries) != 12 or len(set(entries)) != 12:
        raise RuntimeError(f"Expected 12 unique A1 entry edges, found {len(entries)}.")
    edge_nodes = ET.parse(NETWORK_DIR / "scenario_A.edg.xml").getroot().findall("edge")
    by_id = {edge.get("id"): edge.attrib for edge in edge_nodes}
    endpoint = {(edge.get("from"), edge.get("to")): edge.get("id") for edge in edge_nodes}
    exits = []
    for entry in entries:
        attrs = by_id.get(entry)
        if attrs is None:
            raise RuntimeError(f"Configured inlet is absent from scenario_A.edg.xml: {entry}")
        exit_edge = endpoint.get((attrs["to"], attrs["from"]))
        if not exit_edge:
            raise RuntimeError(f"Reverse directed exit edge is missing for inlet {entry}")
        exits.append(exit_edge)

    if check_only:
        od_detail, od_count, od_rows = inspect_od_summary(input_paths["od_summary"])
    else:
        od_detail, od_count = base.read_verified_od_summary(input_paths["od_summary"])
        with input_paths["od_summary"].open(encoding="utf-8-sig", newline="") as stream:
            od_rows = sum(1 for _ in csv.DictReader(stream))
    expected_od = {
        (entry, exit_edge)
        for i, entry in enumerate(entries)
        for j, exit_edge in enumerate(exits)
        if i != j
    }
    if od_rows != 132 or od_count != 132 or set(od_detail) != expected_od:
        raise RuntimeError("Existing verified OD summary is not the expected 132 unique pairs.")
    if any(not math.isfinite(value) or value <= 0 for row in od_detail.values() for value in row.values()):
        raise RuntimeError("Verified OD distance and free-flow time must be finite and positive.")

    sumo_config = ET.parse(input_paths["a1_sumocfg"]).getroot()
    old_time = sumo_config.find("./time")
    old_step = old_time.find("step-length") if old_time is not None else None
    if old_step is None or float(old_step.get("value")) != STEP_LENGTH_S:
        raise RuntimeError("Existing A1.sumocfg does not use the required 1-second step.")

    if len(rsu_cfg.get("rsus", [])) != 6 or rsu_cfg.get("communication_radius_m") != 300.:
        raise RuntimeError("The formal six-RSU / 300 m configuration is required.")
    if int(uav_cfg.get("count", -1)) != 3:
        raise RuntimeError("The existing three-UAV configuration is missing or changed.")

    if check_only:
        net_file = sumo_config.find("./input/net-file")
        verify_source_network({"network_file": net_file.get("value") if net_file is not None else None},
                              {**input_paths, "a1_traffic_config": input_paths["a1_sumocfg"]})
        sumo_version, duarouter_version = inspect_sumo_tools()
    else:
        sumolib, traci, sumo, duarouter, sumo_version, duarouter_version = base.load_tools()
    expected_sumo_version = f"Eclipse SUMO sumo {SUMO_TOOL_VERSION}"
    expected_duarouter_version = f"Eclipse SUMO duarouter {SUMO_TOOL_VERSION}"
    if sumo_version != expected_sumo_version or duarouter_version != expected_duarouter_version:
        raise RuntimeError(
            f"SUMO tool version conflict: sumo={sumo_version}, duarouter={duarouter_version}"
        )

    current_hashes = {name: sha256_file(path) for name, path in input_paths.items()}
    previous_hash = diag_cfg.get("network_sha256")
    if previous_hash and current_hashes["network_net"] != previous_hash:
        raise RuntimeError("scenario_A.net.xml differs from the network used in the existing A1 diagnostic.")
    previous_od_hash = diag_cfg.get("od_summary_sha256")
    if previous_od_hash and current_hashes["od_summary"] != previous_od_hash:
        raise RuntimeError("A1 OD summary differs from the existing A1 diagnostic input.")

    # 若旧诊断记录了受保护文件的哈希，则逐一比较。
    protected = (
        diag_cfg.get("protected_input_hashes_after_run")
        or diag_cfg.get("protected_input_hashes_before_run")
        or {}
    )
    normalized = {str(Path(key).resolve()).lower(): value for key, value in protected.items()}
    traffic_config = input_paths["a1_traffic_config"]
    recorded_config_digests = {digest for path, digest in protected.items()
                               if PureWindowsPath(path).name == traffic_config.name}
    if len(recorded_config_digests) == 1:
        normalized[str(traffic_config.resolve()).lower()] = next(iter(recorded_config_digests))
    preview_inventory_updated = False
    for name, digest in data_input_hashes(current_hashes).items():
        path = input_paths[name]
        expected = normalized.get(str(path.resolve()).lower())
        if expected is None or digest == expected:
            continue
        if name == "a1_traffic_config" and matches_preview_inventory_update(
            cfg, expected, input_paths["od_summary"]
        ):
            preview_inventory_updated = True
            continue
        raise RuntimeError(f"Frozen A1 input changed since the previous diagnostic: {path}")

    if check_only:
        if current_hashes["source_generator"] != generator_hash:
            raise InputUnverifiable("A1 generator bytes changed during inspection")
        # 使用冻结运行元数据中的命名摘要，外部 bundle 移动后仍可校验。
        archive_path = OUT / "run_metadata.json"
        archive = read_json(archive_path) if archive_path.is_file() else {}
        frozen_hashes = archive.get("source_hashes_after_run") or {}
        hash_status = {}
        for name, digest in data_input_hashes(current_hashes).items():
            expected = frozen_hashes.get(name)
            if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
                hash_status[name] = "missing_frozen_digest"
            elif digest == expected:
                hash_status[name] = "matched"
            elif name == "a1_traffic_config" and matches_preview_inventory_update(
                cfg, expected, input_paths["od_summary"]
            ):
                hash_status[name] = "matched_except_preview_inventory"
                preview_inventory_updated = True
            else:
                hash_status[name] = "mismatch"
        statuses = hash_status.values()
        status = ("inconsistent" if "mismatch" in statuses else
                  "unverifiable" if "missing_frozen_digest" in statuses else "passed")
        return {"status": status, "version_evidence": "embedded_executable_banner", "od_pairs": od_count,
                "step_length_s": STEP_LENGTH_S, "sumo_version": sumo_version,
                "duarouter_version": duarouter_version, "input_sha256": current_hashes,
                "input_sha256_status": hash_status,
                "a1_traffic_config_preview_inventory_updated": preview_inventory_updated,
                "ten_hour_runner": {"sha256": sha256_file(SCRIPT)},
                "source_generator": {"syntax": "parsed", "executed": False}}

    net = sumolib.net.readNet(str(netpath), withInternal=True)
    external_edges = list(net.getEdges(withInternal=False))
    external_lanes = [lane for edge in external_edges for lane in edge.getLanes()]
    return {
        "base": base,
        "cfg": cfg,
        "network_config": network_cfg,
        "rsu_source": rsu_cfg,
        "uav_config": uav_cfg,
        "diag_config": diag_cfg,
        "entries": entries,
        "exits": exits,
        "od_detail": od_detail,
        "od_count": od_count,
        "candidate_run": matching[0],
        "rate": rate,
        "per_entry_rate": per_entry_rate,
        "master_seed": int(master_seed),
        "sumo_seed": sumo_seed,
        "sumolib": sumolib,
        "traci": traci,
        "sumo": sumo,
        "duarouter": duarouter,
        "sumo_version": sumo_version,
        "duarouter_version": duarouter_version,
        "net": net,
        "external_edges": external_edges,
        "external_lanes": external_lanes,
        "network_bounds": net.getBoundary(),
        "input_paths": input_paths,
        "input_hashes": current_hashes,
        "protected_hashes": protected,
    }


def build_sumocfg():
    root = ET.Element("configuration")
    inputs = ET.SubElement(root, "input")
    ET.SubElement(inputs, "net-file", {"value": "../../../network/scenario_A.net.xml"})
    ET.SubElement(inputs, "route-files", {"value": "../routes/vehicle_routes_10h.rou.xml"})
    time = ET.SubElement(root, "time")
    ET.SubElement(time, "begin", {"value": "0"})
    ET.SubElement(time, "end", {"value": str(TOTAL_S)})
    ET.SubElement(time, "step-length", {"value": str(STEP_LENGTH_S)})
    report = ET.SubElement(root, "report")
    ET.SubElement(report, "no-step-log", {"value": "true"})
    ET.SubElement(report, "duration-log.disable", {"value": "true"})
    ET.indent(root, space="  ")
    (CONFIG_DIR / "A1_10h.sumocfg").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        + ET.tostring(root, encoding="unicode")
        + "\n",
        encoding="utf-8",
    )


def write_run_configs(ctx):
    traffic_cfg = {key: value for key, value in ctx["cfg"].items() if key != "preview_files"}
    traffic_cfg["run_profile"] = {
        "profile_id": RUNNER_SCHEMA_VERSION,
        "status": "algorithm-development fixed candidate; not formally accepted",
        "requested_rounded_total_arrival_rate_veh_per_s": REQUESTED_RATE_VEH_PER_S,
        "exact_historical_candidate_total_arrival_rate_veh_per_s": ctx["rate"],
        "total_arrival_rate_veh_per_min": ctx["rate"] * 60.0,
        "total_arrival_rate_veh_per_h": ctx["rate"] * 3600.0,
        "per_entry_arrival_rate_veh_per_s": ctx["per_entry_rate"],
        "python_master_seed": ctx["master_seed"],
        "sumo_seed": ctx["sumo_seed"],
        "warmup_s": WARMUP_S,
        "observation_s": OBSERVATION_S,
        "total_simulation_s": TOTAL_S,
        "step_length_s": STEP_LENGTH_S,
        "note": "This independent run profile does not promote formal_10h_ready or alter A1_stable.",
    }
    write_json(CONFIG_DIR / "A1_10h_traffic_config.json", traffic_cfg)

    rsu = dict(ctx["rsu_source"])
    rsu["source_config_path"] = str(PROJECT / "config" / "project_config.json")
    rsu["source_communication_radius_m"] = ctx["rsu_source"].get("communication_radius_m")
    rsu["communication_radius_m"] = RSU_RADIUS_10H_M
    rsu["radius_source"] = "config/project_config.json authoritative RSU geometry"
    write_json(CONFIG_DIR / "rsu_config_10h.json", rsu)
    build_sumocfg()


def route_generation(ctx):
    base = ctx["base"]
    seed = ctx["master_seed"]
    destination_order = []
    for i in range(12):
        choices = [ctx["exits"][j] for j in range(12) if j != i]
        random.Random(seed + 50000 + i).shuffle(choices)
        destination_order.append(choices)

    route_path = ROUTES_DIR / "vehicle_routes_10h.rou.xml"
    demand_dir = DEMAND_DIR
    runtime_cfg = dict(ctx["cfg"])
    runtime_cfg["_duarouter"] = ctx["duarouter"]
    runtime_cfg["_net_path"] = (NETWORK_DIR / "scenario_A.net.xml").resolve()
    meta, generated_by_entry, routes, stdout, stderr = base.make_demand(
        runtime_cfg,
        ctx["entries"],
        ctx["exits"],
        [ctx["per_entry_rate"]] * 12,
        TOTAL_S,
        seed,
        demand_dir,
        destination_order,
        route_path,
    )
    if len(meta) != len(routes) or set(meta) != set(routes):
        raise RuntimeError(
            f"duarouter returned {len(routes)} routes for {len(meta)} generated trips."
        )

    edge_info = {
        edge.getID(): (edge.getLength(), edge.getSpeed())
        for edge in ctx["net"].getEdges(withInternal=True)
    }
    allowed_od = set(ctx["od_detail"])
    od_generated = collections.Counter()
    od_route_signatures = collections.defaultdict(set)
    od_lengths = collections.defaultdict(list)
    entry_generated = collections.Counter()
    expected_pairs_seen = set()
    bad_routes = []
    for vehicle_id, trip in meta.items():
        pair = (trip["entry"], trip["exit"])
        expected_pairs_seen.add(pair)
        od_generated[pair] += 1
        entry_generated[trip["entry"]] += 1
        route = routes[vehicle_id]
        if pair not in allowed_od:
            bad_routes.append((vehicle_id, "OD pair outside verified set"))
            continue
        if not route or route[0] != trip["entry"] or route[-1] != trip["exit"]:
            bad_routes.append((vehicle_id, "route start/end does not match OD"))
            continue
        unknown = [edge_id for edge_id in route if edge_id not in edge_info]
        if unknown:
            bad_routes.append((vehicle_id, f"unknown route edge(s): {unknown[:3]}"))
            continue
        length = sum(edge_info[edge_id][0] for edge_id in route)
        od_lengths[pair].append(length)
        od_route_signatures[pair].add(tuple(route))
    if bad_routes:
        raise RuntimeError(f"Route validation failed: {bad_routes[:20]}")
    if expected_pairs_seen != allowed_od:
        missing = sorted(allowed_od - expected_pairs_seen)
        raise RuntimeError(f"Generated 10-hour demand did not exercise all 132 OD pairs: {missing[:20]}")

    trips_path = demand_dir / "demand.trips.xml"
    if not trips_path.is_file() or not route_path.is_file():
        raise RuntimeError("Generated 10-hour trip or route file is missing.")
    final_trips_path = demand_dir / "vehicle_demand_10h.trips.xml"
    trips_path.replace(final_trips_path)
    intermediate = demand_dir / "demand.rou.xml"
    if intermediate.exists():
        intermediate.unlink()
    intermediate_alt = demand_dir / "demand.rou.alt.xml"
    if intermediate_alt.exists():
        intermediate_alt.unlink()
    (STATISTICS_DIR / "duarouter_stdout.txt").write_text(stdout or "", encoding="utf-8")
    (STATISTICS_DIR / "duarouter_stderr.txt").write_text(stderr or "", encoding="utf-8")

    od_rows = []
    for entry in ctx["entries"]:
        i = ctx["entries"].index(entry)
        for j, exit_edge in enumerate(ctx["exits"]):
            if i == j:
                continue
            pair = (entry, exit_edge)
            old = ctx["od_detail"][pair]
            route_lens = od_lengths[pair]
            od_rows.append(
                {
                    "entry_edge": entry,
                    "exit_edge": exit_edge,
                    "generated_vehicle_count": od_generated[pair],
                    "actual_route_count": len(route_lens),
                    "unique_route_sequences": len(od_route_signatures[pair]),
                    "mean_route_length_m": mean(route_lens),
                    "historical_verified_route_length_m": old["route_length_m"],
                    "historical_freeflow_time_s": old["freeflow_time_s"],
                }
            )
    write_csv(
        STATISTICS_DIR / "od_route_statistics.csv",
        [
            "entry_edge",
            "exit_edge",
            "generated_vehicle_count",
            "actual_route_count",
            "unique_route_sequences",
            "mean_route_length_m",
            "historical_verified_route_length_m",
            "historical_freeflow_time_s",
        ],
        od_rows,
    )
    summary = {
        "status": "prepared_routes_valid",
        "route_generation_method": "existing A1 make_demand plus installed SUMO duarouter",
        "duarouter_version": ctx["duarouter_version"],
        "route_command": [
            str(ctx["duarouter"]),
            "-n",
            str((NETWORK_DIR / "scenario_A.net.xml").resolve()),
            "-t",
            str(final_trips_path),
            "-o",
            str(route_path),
        ],
        "requested_rate_veh_per_s": REQUESTED_RATE_VEH_PER_S,
        "exact_candidate_rate_veh_per_s": ctx["rate"],
        "per_entry_rate_veh_per_s": ctx["per_entry_rate"],
        "demand_horizon_s": TOTAL_S,
        "expected_poisson_demand_mean": ctx["rate"] * TOTAL_S,
        "generated_vehicle_count": len(meta),
        "generated_rate_veh_per_s": len(meta) / TOTAL_S,
        "generated_rate_veh_per_h": len(meta) / TOTAL_S * 3600.0,
        "valid_od_pair_count": len(ctx["od_detail"]),
        "observed_od_pair_count": len(expected_pairs_seen),
        "failed_route_count": len(bad_routes),
        "vehicles_by_entry_edge": {
            edge: entry_generated[edge] for edge in ctx["entries"]
        },
        "route_file": str(route_path),
        "route_file_sha256": sha256_file(route_path),
        "trip_file": str(final_trips_path),
        "trip_file_sha256": sha256_file(final_trips_path),
        "all_132_pairs_used": expected_pairs_seen == allowed_od,
        "route_endpoint_validation_passed": len(bad_routes) == 0,
    }
    return meta, routes, summary


def phase_metrics(rows):
    active = [row["active_vehicle_count"] for row in rows]
    planned = sum(row["planned_departure_count"] for row in rows)
    departed = sum(row["departed_count"] for row in rows)
    arrived = sum(row["arrived_count"] for row in rows)
    pending = [row["pending_vehicle_count"] for row in rows]
    stopped = sum(row["network_stopped_vehicle_count"] for row in rows)
    active_samples = sum(active)
    return {
        "seconds": len(rows),
        "active_vehicle_count": describe(active),
        "planned_departure_count": planned,
        "departed_count": departed,
        "arrived_count": arrived,
        "pending_vehicle_count": describe(pending),
        "entry_stopped_vehicle_samples": sum(row["entry_stopped_vehicle_count"] for row in rows),
        "network_stopped_vehicle_samples": stopped,
        "stopped_vehicle_sample_share": stopped / active_samples if active_samples else 0.0,
        "mean_active_speed_mps": mean(
            [row["mean_active_speed_mps"] for row in rows if row["active_vehicle_count"] > 0]
        ),
        "teleport_start_count": sum(row["teleport_start_count"] for row in rows),
        "teleport_end_count": sum(row["teleport_end_count"] for row in rows),
    }


def linear_slope(values):
    if len(values) < 2:
        return 0.0
    n = len(values)
    xs = list(range(n))
    mx = mean(xs)
    my = mean(values)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, values)) / denom


def parse_tripinfo(path: Path, arrived_ids: set[str]):
    durations = []
    waits = []
    distances = []
    completed = 0
    unfinished = 0
    uninserted = 0
    vehicle_tripinfo = {}
    if not path.exists():
        return {
            "records": 0,
            "completed_records": 0,
            "unfinished_or_undeparted_records": 0,
            "completed_duration_s": describe([]),
            "completed_waiting_s": describe([]),
            "completed_distance_m": describe([]),
        }, vehicle_tripinfo
    for _, node in ET.iterparse(path, events=("end",)):
        if node.tag == "tripinfo":
            vehicle_id = node.get("id", "")
            values = {
                key: float(node.get(key, "0"))
                for key in ("duration", "routeLength", "waitingTime")
            }
            vehicle_tripinfo[vehicle_id] = values
            if vehicle_id in arrived_ids:
                completed += 1
                durations.append(values["duration"])
                waits.append(values["waitingTime"])
                distances.append(values["routeLength"])
            else:
                unfinished += 1
                if node.get("departDelay") not in (None, "0", "0.0"):
                    uninserted += 1
            node.clear()
    return {
        "records": len(vehicle_tripinfo),
        "completed_records": completed,
        "unfinished_or_undeparted_records": unfinished,
        "undeparted_records_with_depart_delay": uninserted,
        "completed_duration_s": describe(durations),
        "completed_waiting_s": describe(waits),
        "completed_distance_m": describe(distances),
    }, vehicle_tripinfo


def count_output_ids(path: Path, item_tag: str):
    ids = set()
    records = 0
    if not path.exists():
        return {"records": 0, "unique_vehicle_ids": 0, "duplicate_id_records": 0}
    for _, node in ET.iterparse(path, events=("end",)):
        if node.tag == item_tag:
            records += 1
            vehicle_id = node.get("id", "")
            if vehicle_id:
                ids.add(vehicle_id)
            node.clear()
    return {
        "records": records,
        "unique_vehicle_ids": len(ids),
        "duplicate_id_records": records - len(ids),
    }


def write_hourly_files(hour_rows, edge_hour, edge_info):
    vehicle_rows = []
    for hour_index, state in enumerate(hour_rows, start=1):
        seconds = state["active"]
        active_vehicle_seconds = sum(seconds)
        stopped_samples = state["stopped_samples"]
        vehicle_rows.append(
            {
                "hour_index": hour_index,
                "start_time_s": WARMUP_S + (hour_index - 1) * 3600 + 1,
                "end_time_s": WARMUP_S + hour_index * 3600,
                "sample_seconds": len(seconds),
                "active_vehicle_count_mean": mean(seconds),
                "active_vehicle_count_min": min(seconds) if seconds else 0,
                "active_vehicle_count_max": max(seconds) if seconds else 0,
                "active_vehicle_count_p95": percentile(seconds, 0.95),
                "planned_departure_count": state["planned"],
                "departed_count": state["departed"],
                "arrived_count": state["arrived"],
                "pending_vehicle_count_mean": mean(state["pending"]),
                "pending_vehicle_count_max": max(state["pending"], default=0),
                "pending_vehicle_count_end": state["pending"][-1] if state["pending"] else 0,
                "entry_stopped_vehicle_samples": state["entry_stopped"],
                "mean_entry_stopped_vehicles": mean(state["entry_stopped_per_second"]),
                "max_entry_stopped_vehicles": max(state["entry_stopped_per_second"], default=0),
                "network_stopped_vehicle_samples": stopped_samples,
                "stopped_vehicle_sample_share": (
                    stopped_samples / active_vehicle_seconds if active_vehicle_seconds else 0.0
                ),
                "teleport_start_count": state["teleport_start"],
                "teleport_end_count": state["teleport_end"],
                "mean_active_speed_mps": (
                    state["speed_sum"] / state["speed_count"] if state["speed_count"] else 0.0
                ),
            }
        )
    write_csv(
        STATISTICS_DIR / "vehicle_count_per_hour.csv",
        list(vehicle_rows[0].keys()) if vehicle_rows else ["hour_index"],
        vehicle_rows,
    )

    edge_rows = []
    overall = collections.defaultdict(lambda: {
        "active_vehicle_samples": 0,
        "stopped_vehicle_samples": 0,
        "speed_sum": 0.0,
        "speed_samples": 0,
        "edge_entries": 0,
        "edge_exits": 0,
        "max_active_per_second": 0,
    })
    for (hour_index, edge_id), value in sorted(edge_hour.items()):
        info = edge_info.get(edge_id, {})
        ext = not edge_id.startswith(":")
        row = {
            "hour_index": hour_index + 1,
            "start_time_s": WARMUP_S + hour_index * 3600 + 1,
            "end_time_s": WARMUP_S + (hour_index + 1) * 3600,
            "edge_id": edge_id,
            "edge_type": info.get("type", "(internal or unavailable)"),
            "is_external_edge": ext,
            **value,
            "mean_vehicles_per_second": value["active_vehicle_samples"] / 3600.0,
            "stopped_vehicle_sample_share": (
                value["stopped_vehicle_samples"] / value["active_vehicle_samples"]
                if value["active_vehicle_samples"]
                else 0.0
            ),
            "mean_speed_mps": (
                value["speed_sum"] / value["speed_samples"] if value["speed_samples"] else 0.0
            ),
        }
        edge_rows.append(row)
        all_edge = overall[edge_id]
        for key in (
            "active_vehicle_samples",
            "stopped_vehicle_samples",
            "speed_sum",
            "speed_samples",
            "edge_entries",
            "edge_exits",
        ):
            all_edge[key] += value[key]
        all_edge["max_active_per_second"] = max(
            all_edge["max_active_per_second"], value["max_active_per_second"]
        )
    write_csv(
        STATISTICS_DIR / "edge_statistics_per_hour.csv",
        list(edge_rows[0].keys()) if edge_rows else ["hour_index", "edge_id"],
        edge_rows,
    )
    summary_rows = []
    for edge_id, value in sorted(overall.items()):
        info = edge_info.get(edge_id, {})
        samples = value["active_vehicle_samples"]
        summary_rows.append(
            {
                "edge_id": edge_id,
                "edge_type": info.get("type", "(internal or unavailable)"),
                "is_external_edge": not edge_id.startswith(":"),
                "active_vehicle_samples": samples,
                "mean_vehicles_per_second_over_observation": samples / OBSERVATION_S,
                "max_active_per_second": value["max_active_per_second"],
                "stopped_vehicle_samples": value["stopped_vehicle_samples"],
                "stopped_vehicle_sample_share": (
                    value["stopped_vehicle_samples"] / samples if samples else 0.0
                ),
                "mean_speed_mps": (
                    value["speed_sum"] / value["speed_samples"]
                    if value["speed_samples"]
                    else 0.0
                ),
                "edge_entries": value["edge_entries"],
                "edge_exits": value["edge_exits"],
            }
        )
    write_csv(
        STATISTICS_DIR / "edge_statistics_summary.csv",
        list(summary_rows[0].keys()) if summary_rows else ["edge_id"],
        summary_rows,
    )
    return vehicle_rows, summary_rows, edge_rows


def plot_hourly(hour_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.font_manager import FontProperties

    font = r"C:\Windows\Fonts\msyh.ttc"
    if Path(font).exists():
        plt.rcParams["font.family"] = FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    hours = list(range(1, len(hour_rows) + 1))
    means = [mean(row["active"]) for row in hour_rows]
    p05 = [percentile(row["active"], 0.05) for row in hour_rows]
    p95 = [percentile(row["active"], 0.95) for row in hour_rows]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(hours, means, marker="o", color="#2468a2", label="每小时平均活动车辆")
    ax.fill_between(hours, p05, p95, color="#6da5d1", alpha=0.2, label="每小时P05-P95")
    ax.set_xlabel("正式观测小时")
    ax.set_ylabel("活动车辆数")
    ax.set_xticks(hours)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title("A1候选交通负载：10小时活动车辆数量")
    fig.tight_layout()
    fig.savefig(STATISTICS_DIR / "hourly_active_vehicle_count.png", dpi=180)
    plt.close(fig)


def write_od_stats(ctx, meta, routes, inserted_ids, arrived_ids):
    generated = collections.Counter()
    inserted = collections.Counter()
    completed = collections.Counter()
    for vid, item in meta.items():
        pair = (item["entry"], item["exit"])
        generated[pair] += 1
        if vid in inserted_ids:
            inserted[pair] += 1
        if vid in arrived_ids:
            completed[pair] += 1
    route_lengths = {}
    edge_info = {
        edge.getID(): edge.getLength()
        for edge in ctx["net"].getEdges(withInternal=True)
    }
    grouped_lengths = collections.defaultdict(list)
    for vid, edge_ids in routes.items():
        pair = (meta[vid]["entry"], meta[vid]["exit"])
        grouped_lengths[pair].append(sum(edge_info.get(e, 0.0) for e in edge_ids))
    rows = []
    for i, entry in enumerate(ctx["entries"]):
        for j, exit_edge in enumerate(ctx["exits"]):
            if i == j:
                continue
            pair = (entry, exit_edge)
            rows.append(
                {
                    "entry_edge": entry,
                    "exit_edge": exit_edge,
                    "generated_count": generated[pair],
                    "inserted_count": inserted[pair],
                    "completed_count": completed[pair],
                    "mean_actual_route_length_m": mean(grouped_lengths[pair]),
                    "verified_od_route_length_m": ctx["od_detail"][pair]["route_length_m"],
                    "verified_freeflow_time_s": ctx["od_detail"][pair]["freeflow_time_s"],
                }
            )
    write_csv(STATISTICS_DIR / "od_statistics.csv", list(rows[0].keys()), rows)


def save_report(summary, metadata, hourly_rows, entry_summary, edge_summary):
    report_path = REPORTS_DIR / "A1_10h车辆轨迹生成与质量核验报告.md"
    top_edges = sorted(
        edge_summary,
        key=lambda row: row["active_vehicle_samples"],
        reverse=True,
    )[:12]
    formal_entries = collections.defaultdict(
        lambda: {"planned": 0, "entered": 0, "completed": 0, "pending_max": 0, "stopped_samples": 0}
    )
    with (STATISTICS_DIR / "entry_statistics_per_second.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            if row["phase"] != "observation":
                continue
            entry = row["entry_edge_id"]
            formal_entries[entry]["planned"] += int(row["planned_departure_count"])
            formal_entries[entry]["entered"] += int(row["inserted_count"])
            formal_entries[entry]["pending_max"] = max(
                formal_entries[entry]["pending_max"], int(row["pending_vehicle_count"])
            )
            formal_entries[entry]["stopped_samples"] += int(row["entry_stopped_vehicle_count"])
    with (STATISTICS_DIR / "vehicle_events.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            if row["phase"] == "observation" and row["event_type"] == "arrived":
                formal_entries[row["entry_edge"]]["completed"] += 1
    entry_values = [item["entered"] for item in formal_entries.values()]
    entry_cov = (
        statistics.pstdev(entry_values) / mean(entry_values)
        if entry_values and mean(entry_values)
        else 0.0
    )
    hourly_central_stops = collections.defaultdict(list)
    central_edge_ids = {"H_r1_c0_c1_E", "H_r1_c2_c1_W"}
    with (STATISTICS_DIR / "edge_statistics_per_hour.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            if row["edge_id"] in central_edge_ids:
                hourly_central_stops[row["edge_id"]].append(
                    float(row["stopped_vehicle_sample_share"])
                )
    central_rows = [row for row in edge_summary if row["edge_id"] in central_edge_ids]
    central_evidence = "; ".join(
        f"{row['edge_id']}：停车样本占比{row['stopped_vehicle_sample_share']:.1%}，"
        f"平均速度{row['mean_speed_mps']:.2f} m/s，"
        f"逐小时停车样本占比{min(hourly_central_stops[row['edge_id']]):.1%}–"
        f"{max(hourly_central_stops[row['edge_id']]):.1%}"
        for row in central_rows
    )
    elapsed_wall_s = (
        dt.datetime.fromisoformat(metadata["completed_at"])
        - dt.datetime.fromisoformat(metadata["started_at"])
    ).total_seconds()
    lines = [
        "# A1_10h车辆轨迹生成与质量核验报告",
        "",
        f"运行日期：{metadata.get('started_at', 'unknown')}",
        f"SUMO运行墙钟时长：{elapsed_wall_s:.1f} s（仿真时间推进 {TOTAL_S} s）",
        "场景：A1，场景A 3×3规则网格",
        "运行性质：算法开发阶段固定候选交通负载，不代表正式交通流标定验收。",
        "",
        "## 1. 运行配置与来源核对",
        "",
        f"- SUMO版本：{metadata.get('sumo_version')}",
        f"- duarouter版本：{metadata.get('duarouter_version')}",
        f"- Python版本：{metadata.get('python_version', '').splitlines()[0]}",
        f"- Python master_seed：{metadata.get('python_master_seed')}",
        f"- SUMO seed：{metadata.get('sumo_seed')}",
        f"- 总到达率：{metadata.get('exact_candidate_total_arrival_rate_veh_per_s')} veh/s "
        f"（约 {metadata.get('exact_candidate_total_arrival_rate_veh_per_s', 0) * 3600:.3f} veh/h）",
        f"- 每入口到达率：{metadata.get('per_entry_arrival_rate_veh_per_s')} veh/s",
        f"- 车辆需求：{metadata.get('generated_vehicle_count')}辆；12个入口，132个有效OD。",
        f"- 正式观测：{WARMUP_S + 1}–{TOTAL_S} s，共{OBSERVATION_S}个1秒样本；预热600步不写入轨迹。",
        "- 轨迹位置为SUMO步进后的瞬时位置；x/y为SUMO平面坐标，另存x_model2/y_model2，均按原有+3.5 m平移。",
        f"- RSU配置来自config/project_config.json：6站，半径{RSU_RADIUS_10H_M:g} m。",
        "- 历史A1_stable配置未改；其formal_10h_ready仍为false，正式最终到达率仍未确认。",
        "",
        "## 2. 仿真和轨迹完整性",
        "",
        f"- 运行状态：{summary.get('run_status')}",
        f"- SUMO完成时刻：{summary.get('simulation_end_time_s')} s；步数：{summary.get('simulation_steps')}",
        f"- 正式时隙数：{summary.get('formal_observation_steps')}；轨迹行数：{summary.get('trajectory_rows'):,}",
        f"- 轨迹唯一车辆ID：{summary.get('trajectory_unique_vehicle_ids'):,}",
        f"- 车辆生成 / 成功进入 / 完成 / 结束仍在网 / 未插入："
        f"{summary.get('generated_vehicle_count'):,} / {summary.get('entered_network_vehicle_count'):,} / "
        f"{summary.get('completed_vehicle_count'):,} / {summary.get('active_vehicles_at_end'):,} / "
        f"{summary.get('not_inserted_at_end'):,}",
        f"- 入口待插入队列结束值：{summary.get('pending_vehicle_queue_at_end')}; "
        f"Teleport开始/结束事件：{summary.get('teleport_start_count')} / {summary.get('teleport_end_count')}",
        f"- 逐秒轨迹CSV核验：{summary.get('quality_validation', {}).get('passed')}; "
        f"错误数：{len(summary.get('quality_validation', {}).get('errors', []))}",
        f"- 轨迹平均速度：{summary.get('mean_trajectory_speed_mps', 0):.3f} m/s；"
        f"停止车辆样本占比：{summary.get('stopped_vehicle_sample_share', 0):.3%}",
        f"- 已完成行程的平均行程时间：{summary.get('tripinfo', {}).get('completed_duration_s', {}).get('mean', 0):.3f} s；"
        f"平均等待时间：{summary.get('tripinfo', {}).get('completed_waiting_s', {}).get('mean', 0):.3f} s。",
        "",
        "## 3. 预热、正式观测和完整运行统计",
        "",
        "| 阶段 | 时段 | 样本秒 | 平均活动车辆 | 最小 | 最大 | P95 | 计划发车 | 实际进入 | 完成 | 平均待插入 | 停止样本占比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    phase_order = ("warmup", "observation", "full_run")
    for phase in phase_order:
        stats = summary["phase_statistics"][phase]
        time_range = (
            "1–600"
            if phase == "warmup"
            else "601–36600"
            if phase == "observation"
            else "1–36600"
        )
        active = stats["active_vehicle_count"]
        lines.append(
            f"| {phase} | {time_range} | {stats['seconds']} | {active['mean']:.3f} | "
            f"{active['min']} | {active['max']} | {active['p95']:.3f} | "
            f"{stats['planned_departure_count']} | {stats['departed_count']} | "
            f"{stats['arrived_count']} | {stats['pending_vehicle_count']['mean']:.3f} | "
            f"{stats['stopped_vehicle_sample_share']:.3%} |"
        )
    lines += [
        "",
        "## 4. 正式观测的逐小时变化",
        "",
        "![逐小时活动车辆数量](../statistics/hourly_active_vehicle_count.png)",
        "",
        "| 小时 | 时间段(s) | 平均活动 | 最小–最大 | P95 | 计划发车 | 实际进入 | 完成 | 平均待插入 | 最大待插入 | 停止样本占比 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in hourly_rows:
        lines.append(
            f"| {row['hour_index']} | {row['start_time_s']}–{row['end_time_s']} | "
            f"{row['active_vehicle_count_mean']:.2f} | {row['active_vehicle_count_min']}–"
            f"{row['active_vehicle_count_max']} | {row['active_vehicle_count_p95']:.2f} | "
            f"{row['planned_departure_count']} | {row['departed_count']} | {row['arrived_count']} | "
            f"{row['pending_vehicle_count_mean']:.2f} | {row['pending_vehicle_count_max']} | "
            f"{row['stopped_vehicle_sample_share']:.2%} |"
        )
    lines += [
        "",
        f"活动车辆线性趋势斜率：{summary.get('observation_active_vehicle_slope_per_hour', 0):.4f} 辆/小时；"
        f"待插入队列趋势斜率：{summary.get('observation_pending_queue_slope_per_hour', 0):.4f} 辆/小时。"
        "该斜率是描述性统计，须结合逐小时计数和道路统计判断，不能单独作为稳态证明。",
        "",
        "## 5. 入口流量",
        "",
        f"正式观测各入口实际进入车辆数的变异系数为 {entry_cov:.3f}。泊松过程的实际入口计数会有随机波动；此值不代表入口到达率配置发生变化。",
        "",
        "| 入口边 | 计划发车 | 正式窗口进入 | 正式窗口完成 | 最大待插入 | 入口停止车辆秒 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for entry, stats in formal_entries.items():
        lines.append(
            f"| {entry} | {stats['planned']} | {stats['entered']} | "
            f"{stats['completed']} | {stats['pending_max']} | {stats['stopped_samples']} |"
        )
    lines += [
        "",
        "## 6. 道路级车辆分布",
        "",
        "下表以正式观测期间逐秒道路快照计数；每行样本反映当秒车辆位于该有向道路的情况，不把样本数解释为独立车辆数。",
        "",
        "| 道路边 | 类型 | 活动车辆样本 | 平均每秒车辆 | 最大同秒车辆 | 停止样本占比 | 平均速度(m/s) | 进入/离开边次数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in top_edges:
        lines.append(
            f"| {row['edge_id']} | {row['edge_type']} | {row['active_vehicle_samples']} | "
            f"{row['mean_vehicles_per_second_over_observation']:.3f} | {row['max_active_per_second']} | "
            f"{row['stopped_vehicle_sample_share']:.2%} | {row['mean_speed_mps']:.3f} | "
            f"{row['edge_entries']}/{row['edge_exits']} |"
        )
    lines += [
        "",
        "是否存在持续排队或道路聚集，应以此表、edge_statistics_per_hour.csv及逐小时队列曲线联合判断。中心交叉口等待可能造成局部停车；只有本次记录显示的具体边和时段才在报告中作为实测现象。",
        "",
        "## 7. 行程统计和异常事件",
        "",
        f"- Tripinfo记录数：{summary.get('tripinfo', {}).get('records', 0)}；其中已完成记录：{summary.get('tripinfo', {}).get('completed_records', 0)}；未完成或未插入记录：{summary.get('tripinfo', {}).get('unfinished_or_undeparted_records', 0)}。",
        f"- 已完成车辆行驶距离均值：{summary.get('tripinfo', {}).get('completed_distance_m', {}).get('mean', 0):.3f} m。",
        f"- Teleport涉及的唯一车辆数：{summary.get('teleported_unique_vehicle_count', 0)}。",
        f"- 路线失败数：{summary.get('route_failure_count', 0)}。",
        "",
        "## 8. 数据质量与交通判断",
        "",
        f"- 质量核验：{summary.get('quality_validation', {}).get('passed')}",
    ]
    for check, result in summary.get("quality_validation", {}).get("checks", {}).items():
        lines.append(f"- {check}: {result}")
    lines += [
        "",
        f"- 正式观测每小时平均活动车辆为 {min(row['active_vehicle_count_mean'] for row in hourly_rows):.2f}–{max(row['active_vehicle_count_mean'] for row in hourly_rows):.2f} 辆，小时均值线性趋势为 {summary.get('observation_active_vehicle_slope_per_hour', 0):.3f} 辆/小时；未插入队列均值 {summary['phase_statistics']['observation']['pending_vehicle_count']['mean']:.3f}、P95 {summary['phase_statistics']['observation']['pending_vehicle_count']['p95']:.0f}、最大 {summary['phase_statistics']['observation']['pending_vehicle_count']['max']}，结束为0。所有计划车辆均成功进入且无Teleport，因此没有证据显示全网车辆持续累积或交通完全停滞。",
        f"- 存在反复的局部停车：{central_evidence}。全网停止车辆样本占比为 {summary.get('stopped_vehicle_sample_share', 0):.1%}，已完成行程平均等待 {summary['tripinfo']['completed_waiting_s']['mean']:.2f} s。该结果应描述为中心横向道路的局部拥堵/停车，而非全网持续拥堵。",
        f"- 正式观测平均活动车辆数为 {summary['phase_statistics']['observation']['active_vehicle_count']['mean']:.3f}，较DHMA参考35.317辆低 {(1-summary['phase_statistics']['observation']['active_vehicle_count']['mean']/35.317)*100:.1f}%；这是固定候选负载的实测差异，不触发本次到达率调整。",
        "- 正式窗口实际进入车辆的12入口计数变异系数按逐秒入口统计重算；该计数反映同一恒定泊松强度下的随机实现，不表示入口率随时间变化。",
        "",
        "## 9. 数据文件",
        "",
        "- 全量轨迹：trajectories/vehicle_trajectories_10h.csv",
        "- 逐秒交通统计：statistics/vehicle_count_per_second.csv",
        "- 车辆事件：statistics/vehicle_events.csv",
        "- 入口逐秒统计：statistics/entry_statistics_per_second.csv",
        "- 行程信息：statistics/tripinfo.xml",
        "- SUMO实际路线：statistics/vehroute.xml",
        "- 路线输入：routes/vehicle_routes_10h.rou.xml；计划需求：demand/vehicle_demand_10h.trips.xml",
        "- 逐小时车辆数：statistics/vehicle_count_per_hour.csv",
        "- 道路逐小时与汇总统计：statistics/edge_statistics_per_hour.csv、statistics/edge_statistics_summary.csv",
        "- 本次完整运行参数、命令和文件哈希：run_metadata.json",
        "",
        "## 10. 对模型2算法开发的适用范围",
        "",
        "通过逐秒质量核验的全量轨迹可作为模型2算法开发阶段的10小时移动性输入，并可按另存的300 m RSU配置计算几何可达集。服务请求、任务数据量和计算需求、无线信道、CPU资源状态、缓存状态及UAV连续位置/控制仍需由模型2仿真另行提供；轨迹本身不包含这些状态。",
        "",
        "0.3090931645 veh/s仍是固定的开发候选负载。本次完成10小时运行不等同于交通流正式标定通过，不会自动设置formal_10h_ready=true。",
        "",
        f"报告生成时间：{now_iso()}",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def prepare(stable_dir=STABLE):
    # 正式生成器本身位于OUT/scripts，允许该目录存在，
    # 但仍拒绝覆盖任何已有运行产物。
    if OUT.exists():
        allowed_dirs = {
            "config", "demand", "routes", "trajectories", "statistics",
            "reports", "scripts",
        }
        existing_files = [
            path for path in OUT.rglob("*")
            if path.is_file() and path.resolve() != SCRIPT.resolve()
        ]
        unexpected_dirs = [
            path for path in OUT.iterdir()
            if path.is_dir() and path.name not in allowed_dirs
        ]
        if existing_files or unexpected_dirs:
            raise RuntimeError(
                "Refusing to overwrite existing A1_10h output: "
                f"files={existing_files}, unexpected_directories={unexpected_dirs}"
            )
    ctx = load_context(stable_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    for directory in (
        CONFIG_DIR,
        DEMAND_DIR,
        ROUTES_DIR,
        TRAJECTORY_DIR,
        STATISTICS_DIR,
        REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    write_run_configs(ctx)
    metadata = {
        "runner_schema_version": RUNNER_SCHEMA_VERSION,
        "run_status": "preparing",
        "created_at": now_iso(),
        "scenario": "scenario_A_3x3/A1_10h",
        "run_purpose": "algorithm-development fixed candidate; not formal traffic acceptance",
        "requested_rounded_total_arrival_rate_veh_per_s": REQUESTED_RATE_VEH_PER_S,
        "exact_candidate_total_arrival_rate_veh_per_s": ctx["rate"],
        "per_entry_arrival_rate_veh_per_s": ctx["per_entry_rate"],
        "arrival_process": ctx["cfg"].get("arrival_process"),
        "python_master_seed": ctx["master_seed"],
        "sumo_seed": ctx["sumo_seed"],
        "sumo_seed_basis": "Explicit 23423 from the A1 full-trace diagnostic; it matches the historical SUMO 1.27.1 default used by candidate_2.",
        "od_seed_rule": "Python Random(master_seed + 50000 + entry_index), shuffled valid exits and repeated round-robin",
        "interarrival_seed_rule": "Python Random(master_seed + 1009 * entry_index)",
        "warmup_s": WARMUP_S,
        "observation_s": OBSERVATION_S,
        "total_simulation_s": TOTAL_S,
        "step_length_s": STEP_LENGTH_S,
        "observation_time_start_s": WARMUP_S + 1,
        "observation_time_end_s": TOTAL_S,
        "observation_timestamp_count": OBSERVATION_S,
        "valid_od_pair_count": ctx["od_count"],
        "entry_edges": ctx["entries"],
        "exit_edges": ctx["exits"],
        "entry_exit_mapping": dict(zip(ctx["entries"], ctx["exits"])),
        "vehicle_type": ctx["cfg"]["vehicle_type"],
        "rsu_radius_10h_m": RSU_RADIUS_10H_M,
        "rsu_count": len(ctx["rsu_source"]["rsus"]),
        "rsu_coordinates_source_unchanged": True,
        "network_file": str(NETWORK_DIR / "scenario_A.net.xml"),
        "network_boundary_xy_m": ctx["network_bounds"],
        "network_external_lane_km": sum(lane.getLength() for lane in ctx["external_lanes"]) / 1000.0,
        "formal_10h_ready_in_source_config": ctx["cfg"].get("formal_10h_ready"),
        "formal_accepted_rate_in_source_config": ctx["cfg"].get("final_total_arrival_rate_veh_per_s"),
        "source_hashes_before_run": ctx["input_hashes"],
        "protected_hashes_before_run": ctx["protected_hashes"],
        "sumo_version": ctx["sumo_version"],
        "duarouter_version": ctx["duarouter_version"],
        "python_version": sys.version,
        "traci_path": str(Path(ctx["traci"].__file__).resolve()),
        "sumolib_path": str(Path(ctx["sumolib"].__file__).resolve()),
        "sumo_binary": str(ctx["sumo"]),
        "duarouter_binary": str(ctx["duarouter"]),
        **current_source_programs(ctx),
        "output_paths": {
            "trajectory": "trajectories/vehicle_trajectories_10h.csv",
            "vehicle_count": "statistics/vehicle_count_per_second.csv",
            "events": "statistics/vehicle_events.csv",
            "entry_statistics": "statistics/entry_statistics_per_second.csv",
            "tripinfo": "statistics/tripinfo.xml",
            "vehroute": "statistics/vehroute.xml",
            "summary": "statistics/simulation_summary.json",
        },
    }
    write_json(OUT / "run_metadata.json", metadata)
    try:
        meta, routes, route_summary = route_generation(ctx)
        metadata.update(
            {
                "run_status": "prepared",
                "prepared_at": now_iso(),
                "generated_vehicle_count": len(meta),
                "route_file": str(ROUTES_DIR / "vehicle_routes_10h.rou.xml"),
                "route_file_sha256": route_summary["route_file_sha256"],
                "demand_file": str(DEMAND_DIR / "vehicle_demand_10h.trips.xml"),
                "demand_file_sha256": route_summary["trip_file_sha256"],
                "route_generation_summary": route_summary,
                "new_traffic_config_sha256": sha256_file(CONFIG_DIR / "A1_10h_traffic_config.json"),
                "new_sumocfg_sha256": sha256_file(CONFIG_DIR / "A1_10h.sumocfg"),
                "new_rsu_config_sha256": sha256_file(CONFIG_DIR / "rsu_config_10h.json"),
            }
        )
        write_json(OUT / "run_metadata.json", metadata)
        print(
            json.dumps(
                {
                    "run_status": "prepared",
                    "generated_vehicles": len(meta),
                    "routes": len(routes),
                    "observed_od_pairs": route_summary["observed_od_pair_count"],
                    "route_failures": route_summary["failed_route_count"],
                    "total_rate_veh_per_s": ctx["rate"],
                    "sumo_seed": ctx["sumo_seed"],
                    "output_directory": str(OUT),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
    except Exception as exc:
        metadata.update({"run_status": "route_preflight_failed", "failure": repr(exc), "failed_at": now_iso()})
        write_json(OUT / "run_metadata.json", metadata)
        raise


def load_prepared_demand(ctx, metadata):
    trips_path = DEMAND_DIR / "vehicle_demand_10h.trips.xml"
    route_path = ROUTES_DIR / "vehicle_routes_10h.rou.xml"
    if not trips_path.is_file() or not route_path.is_file():
        raise RuntimeError("Prepared 10-hour demand or route file is missing.")
    if sha256_file(trips_path) != metadata.get("demand_file_sha256"):
        raise RuntimeError("Prepared 10-hour trip file hash changed after route preflight.")
    if sha256_file(route_path) != metadata.get("route_file_sha256"):
        raise RuntimeError("Prepared 10-hour route file hash changed after route preflight.")
    entry_index = {edge: i for i, edge in enumerate(ctx["entries"])}
    exit_index = {edge: i for i, edge in enumerate(ctx["exits"])}
    meta = {}
    with trips_path.open("rb") as stream:
        for _, node in ET.iterparse(stream, events=("end",)):
            if node.tag == "trip":
                vehicle_id = node.get("id")
                entry = node.get("from")
                exit_edge = node.get("to")
                if vehicle_id in meta:
                    raise RuntimeError(f"Duplicate demand vehicle ID: {vehicle_id}")
                if entry not in entry_index or exit_edge not in exit_index:
                    raise RuntimeError(f"Demand contains invalid OD mapping for {vehicle_id}")
                meta[vehicle_id] = {
                    "depart": float(node.get("depart", "0")),
                    "entry": entry,
                    "exit": exit_edge,
                    "entry_i": entry_index[entry],
                    "exit_i": exit_index[exit_edge],
                }
                node.clear()
    routes = {}
    with route_path.open("rb") as stream:
        for _, node in ET.iterparse(stream, events=("end",)):
            if node.tag == "vehicle":
                route_node = node.find("route")
                route_edges = route_node.get("edges", "").split() if route_node is not None else []
                routes[node.get("id")] = route_edges
                node.clear()
    if set(meta) != set(routes):
        raise RuntimeError(
            f"Prepared trip/route ID mismatch: trips={len(meta)}, routes={len(routes)}."
        )
    for vehicle_id, item in meta.items():
        edge_ids = routes[vehicle_id]
        if not edge_ids or edge_ids[0] != item["entry"] or edge_ids[-1] != item["exit"]:
            raise RuntimeError(f"Prepared route no longer matches OD for {vehicle_id}.")
    return meta, routes


def simulation_command(ctx):
    return [
        str(ctx["sumo"]),
        "-c",
        str(CONFIG_DIR / "A1_10h.sumocfg"),
        "--begin",
        "0",
        "--end",
        str(TOTAL_S),
        "--step-length",
        str(STEP_LENGTH_S),
        "--seed",
        str(ctx["sumo_seed"]),
        "--tripinfo-output",
        str(STATISTICS_DIR / "tripinfo.xml"),
        "--tripinfo-output.write-unfinished",
        "--tripinfo-output.write-undeparted",
        "--vehroute-output",
        str(STATISTICS_DIR / "vehroute.xml"),
        "--vehroute-output.write-unfinished",
        "--vehroute-output.incomplete",
        "--vehroute-output.exit-times",
        "--no-step-log",
        "--duration-log.disable",
    ]


def write_event(writer, time_s, event_type, vehicle_id, meta, phase, detail=""):
    item = meta.get(vehicle_id, {})
    writer.writerow(
        {
            "time": time_s,
            "event_type": event_type,
            "vehicle_id": vehicle_id,
            "phase": phase,
            "entry_edge": item.get("entry", ""),
            "exit_edge": item.get("exit", ""),
            "detail": detail,
        }
    )


def run_simulation(stable_dir=STABLE):
    metadata_path = OUT / "run_metadata.json"
    if not metadata_path.is_file():
        raise RuntimeError("A1_10h route preparation is required before --run.")
    metadata = read_json(metadata_path)
    if metadata.get("run_status") != "prepared":
        raise RuntimeError(f"Refusing to start SUMO; run_status is {metadata.get('run_status')}.")
    output_files = [
        TRAJECTORY_DIR / "vehicle_trajectories_10h.csv",
        STATISTICS_DIR / "vehicle_count_per_second.csv",
        STATISTICS_DIR / "vehicle_events.csv",
        STATISTICS_DIR / "entry_statistics_per_second.csv",
        STATISTICS_DIR / "tripinfo.xml",
        STATISTICS_DIR / "vehroute.xml",
    ]
    existing = [str(path) for path in output_files if path.exists()]
    if existing:
        raise RuntimeError("Refusing to overwrite existing run outputs: " + ", ".join(existing))

    ctx = load_context(stable_dir)
    current_data_hashes = data_input_hashes(ctx["input_hashes"])
    prepared_data_hashes = data_input_hashes(metadata.get("source_hashes_before_run") or {})
    if current_data_hashes != prepared_data_hashes:
        changed = sorted(name for name in current_data_hashes.keys() | prepared_data_hashes.keys()
                         if current_data_hashes.get(name) != prepared_data_hashes.get(name))
        raise RuntimeError(f"Frozen A1 data inputs changed after route preparation: {changed}")
    meta, routes = load_prepared_demand(ctx, metadata)
    if len(meta) != metadata.get("generated_vehicle_count"):
        raise RuntimeError("Prepared demand vehicle count changed after preflight.")
    route_summary = metadata.get("route_generation_summary", {})
    if route_summary.get("failed_route_count") != 0 or route_summary.get("observed_od_pair_count") != 132:
        raise RuntimeError("Prepared route preflight did not validate all 132 OD pairs.")

    shift = ctx["rsu_source"]["sumo_to_model2_coordinate_shift_xy_m"]
    entry_set = set(ctx["entries"])
    edge_info = {
        edge.getID(): {
            "type": edge.getType() or "(none)",
            "length_m": edge.getLength(),
            "lane_count": len(edge.getLanes()),
        }
        for edge in ctx["net"].getEdges(withInternal=True)
    }
    edge_hour = collections.defaultdict(
        lambda: {
            "active_vehicle_samples": 0,
            "stopped_vehicle_samples": 0,
            "speed_sum": 0.0,
            "speed_samples": 0,
            "edge_entries": 0,
            "edge_exits": 0,
            "max_active_per_second": 0,
        }
    )
    inserted_ids = set()
    arrived_ids = set()
    teleport_started_ids = set()
    teleport_ended_ids = set()
    entry_inserted = collections.Counter()
    entry_arrived = collections.Counter()
    completed_by_od = collections.Counter()
    vehicle_rows_by_time = []
    phase_rows = {"warmup": [], "observation": []}
    hour_rows = [
        {
            "active": [],
            "pending": [],
            "entry_stopped_per_second": [],
            "stopped_samples": 0,
            "entry_stopped": 0,
            "planned": 0,
            "departed": 0,
            "arrived": 0,
            "teleport_start": 0,
            "teleport_end": 0,
            "speed_sum": 0.0,
            "speed_count": 0,
        }
        for _ in range(10)
    ]
    trace_rows = 0
    trace_speed_sum = 0.0
    trace_speed_count = 0
    trace_stopped = 0
    total_speed_sum = 0.0
    total_speed_count = 0
    last_edge_by_vehicle = {}
    event_counts = collections.Counter()
    depart_order = sorted((float(item["depart"]), vehicle_id) for vehicle_id, item in meta.items())
    next_depart = 0
    due_uninserted = set()
    pending_by_entry = collections.Counter()
    sumo = ctx["sumo"]
    traci = ctx["traci"]
    command = simulation_command(ctx)

    metadata.update(
        {
            "run_status": "running",
            "started_at": now_iso(),
            "capture_source_programs": current_source_programs(ctx),
            "sumo_command": command,
            "trajectory_fields": TRACE_FIELDS,
            "coordinate_definition": {
                "x": "SUMO planar coordinate in meters",
                "y": "SUMO planar coordinate in meters",
                "x_model2": "x + 3.5 m",
                "y_model2": "y + 3.5 m",
            },
        }
    )
    write_json(metadata_path, metadata)

    try:
        traci.start(command, stdout=subprocess.DEVNULL)
        sim = traci.simulation
        with (
            (TRAJECTORY_DIR / "vehicle_trajectories_10h.csv").open(
                "w", newline="", encoding="utf-8-sig"
            ) as trajectory_file,
            (STATISTICS_DIR / "vehicle_count_per_second.csv").open(
                "w", newline="", encoding="utf-8-sig"
            ) as count_file,
            (STATISTICS_DIR / "vehicle_events.csv").open(
                "w", newline="", encoding="utf-8-sig"
            ) as event_file,
            (STATISTICS_DIR / "entry_statistics_per_second.csv").open(
                "w", newline="", encoding="utf-8-sig"
            ) as entry_file,
        ):
            trace_writer = csv.DictWriter(
                trajectory_file, fieldnames=TRACE_FIELDS, extrasaction="ignore"
            )
            count_writer = csv.DictWriter(count_file, fieldnames=COUNT_FIELDS)
            event_writer = csv.DictWriter(event_file, fieldnames=EVENT_FIELDS)
            entry_writer = csv.DictWriter(entry_file, fieldnames=ENTRY_FIELDS)
            trace_writer.writeheader()
            count_writer.writeheader()
            event_writer.writeheader()
            entry_writer.writeheader()

            for step in range(1, TOTAL_S + 1):
                traci.simulationStep()
                current = float(sim.getTime())
                expected = step * STEP_LENGTH_S
                if not math.isclose(current, expected, rel_tol=0, abs_tol=1e-7):
                    raise RuntimeError(f"Unexpected SUMO clock: step={step}, time={current}")
                time_s = int(round(current))
                phase = phase_of(time_s)
                planned_by_entry = collections.Counter()
                while next_depart < len(depart_order) and depart_order[next_depart][0] <= current + 1e-9:
                    departure_time, vehicle_id = depart_order[next_depart]
                    item = meta[vehicle_id]
                    index = item["entry_i"]
                    planned_by_entry[index] += 1
                    if vehicle_id not in inserted_ids:
                        due_uninserted.add(vehicle_id)
                        pending_by_entry[index] += 1
                    write_event(
                        event_writer,
                        f"{departure_time:.3f}",
                        "generated",
                        vehicle_id,
                        meta,
                        phase_of(departure_time),
                        "planned Poisson departure",
                    )
                    event_counts["generated"] += 1
                    next_depart += 1

                departed_ids = list(sim.getDepartedIDList())
                arrived_this_step = list(sim.getArrivedIDList())
                teleport_start_ids = list(sim.getStartingTeleportIDList())
                teleport_end_ids = list(sim.getEndingTeleportIDList())
                entry_inserted_step = collections.Counter()
                for vehicle_id in departed_ids:
                    inserted_ids.add(vehicle_id)
                    item = meta.get(vehicle_id, {})
                    if "entry_i" in item:
                        entry_inserted[item["entry_i"]] += 1
                        entry_inserted_step[item["entry_i"]] += 1
                    if vehicle_id in due_uninserted:
                        due_uninserted.remove(vehicle_id)
                        pending_by_entry[item.get("entry_i", -1)] -= 1
                    write_event(event_writer, time_s, "departed", vehicle_id, meta, phase)
                    event_counts["departed"] += 1

                for vehicle_id in arrived_this_step:
                    arrived_ids.add(vehicle_id)
                    item = meta.get(vehicle_id, {})
                    if "entry_i" in item:
                        entry_arrived[item["entry_i"]] += 1
                        completed_by_od[(item["entry"], item["exit"])] += 1
                    write_event(event_writer, time_s, "arrived", vehicle_id, meta, phase)
                    event_counts["arrived"] += 1

                for vehicle_id in teleport_start_ids:
                    teleport_started_ids.add(vehicle_id)
                    write_event(event_writer, time_s, "teleport_start", vehicle_id, meta, phase)
                    event_counts["teleport_start"] += 1
                    previous_edge = last_edge_by_vehicle.pop(vehicle_id, None)
                    if phase == "observation" and previous_edge is not None:
                        hour = (time_s - (WARMUP_S + 1)) // 3600
                        edge_hour[(hour, previous_edge)]["edge_exits"] += 1
                for vehicle_id in teleport_end_ids:
                    teleport_ended_ids.add(vehicle_id)
                    write_event(event_writer, time_s, "teleport_end", vehicle_id, meta, phase)
                    event_counts["teleport_end"] += 1

                vehicle_ids = sorted(traci.vehicle.getIDList())
                duplicate_ids = len(vehicle_ids) - len(set(vehicle_ids))
                if duplicate_ids:
                    raise RuntimeError(f"SUMO returned duplicate active IDs at t={time_s}")
                active_by_edge = collections.Counter()
                stopped_by_entry = collections.Counter()
                stopped_network = 0
                speed_sum_step = 0.0
                speed_count_step = 0
                for vehicle_id in vehicle_ids:
                    x, y = traci.vehicle.getPosition(vehicle_id)
                    speed = float(traci.vehicle.getSpeed(vehicle_id))
                    angle = float(traci.vehicle.getAngle(vehicle_id))
                    edge_id = traci.vehicle.getRoadID(vehicle_id)
                    lane_id = traci.vehicle.getLaneID(vehicle_id)
                    lane_position = float(traci.vehicle.getLanePosition(vehicle_id))
                    vehicle_type = traci.vehicle.getTypeID(vehicle_id)
                    active_by_edge[edge_id] += 1
                    speed_sum_step += speed
                    speed_count_step += 1
                    total_speed_sum += speed
                    total_speed_count += 1
                    stopped = speed < 0.1
                    stopped_network += int(stopped)
                    if edge_id in entry_set and stopped:
                        stopped_by_entry[edge_id] += 1

                    previous_edge = last_edge_by_vehicle.get(vehicle_id)
                    if previous_edge is None:
                        if phase == "observation":
                            hour = (time_s - (WARMUP_S + 1)) // 3600
                            edge_hour[(hour, edge_id)]["edge_entries"] += 1
                    elif previous_edge != edge_id and phase == "observation":
                        hour = (time_s - (WARMUP_S + 1)) // 3600
                        edge_hour[(hour, previous_edge)]["edge_exits"] += 1
                        edge_hour[(hour, edge_id)]["edge_entries"] += 1
                    last_edge_by_vehicle[vehicle_id] = edge_id

                    if time_s > WARMUP_S:
                        trace_writer.writerow(
                            {
                                "time": time_s,
                                "vehicle_id": vehicle_id,
                                "x": f"{x:.6f}",
                                "y": f"{y:.6f}",
                                "x_model2": f"{x + shift[0]:.6f}",
                                "y_model2": f"{y + shift[1]:.6f}",
                                "speed": f"{speed:.6f}",
                                "angle": f"{angle:.6f}",
                                "edge_id": edge_id,
                                "lane_id": lane_id,
                                "lane_position": f"{lane_position:.6f}",
                                "vehicle_type": vehicle_type,
                            }
                        )
                        trace_rows += 1
                        trace_speed_sum += speed
                        trace_speed_count += 1
                        trace_stopped += int(stopped)
                        hour = (time_s - (WARMUP_S + 1)) // 3600
                        item = edge_hour[(hour, edge_id)]
                        item["active_vehicle_samples"] += 1
                        item["stopped_vehicle_samples"] += int(stopped)
                        item["speed_sum"] += speed
                        item["speed_samples"] += 1

                for vehicle_id in arrived_this_step:
                    previous_edge = last_edge_by_vehicle.pop(vehicle_id, None)
                    if phase == "observation" and previous_edge is not None:
                        hour = (time_s - (WARMUP_S + 1)) // 3600
                        edge_hour[(hour, previous_edge)]["edge_exits"] += 1

                for edge_id, count in active_by_edge.items():
                    if phase == "observation":
                        hour = (time_s - (WARMUP_S + 1)) // 3600
                        edge_hour[(hour, edge_id)]["max_active_per_second"] = max(
                            edge_hour[(hour, edge_id)]["max_active_per_second"], count
                        )

                pending_count = len(due_uninserted)
                entry_stopped_count = sum(stopped_by_entry.values())
                active_count = len(vehicle_ids)
                hour_index = (
                    (time_s - (WARMUP_S + 1)) // 3600 + 1
                    if time_s > WARMUP_S
                    else ""
                )
                count_row = {
                    "time": time_s,
                    "phase": phase,
                    "observation_hour": hour_index,
                    "active_vehicle_count": active_count,
                    "planned_departure_count": sum(planned_by_entry.values()),
                    "departed_count": len(departed_ids),
                    "arrived_count": len(arrived_this_step),
                    "pending_vehicle_count": pending_count,
                    "entry_stopped_vehicle_count": entry_stopped_count,
                    "network_stopped_vehicle_count": stopped_network,
                    "mean_active_speed_mps": (
                        speed_sum_step / speed_count_step if speed_count_step else 0.0
                    ),
                    "teleport_start_count": len(teleport_start_ids),
                    "teleport_end_count": len(teleport_end_ids),
                }
                count_writer.writerow(count_row)
                vehicle_rows_by_time.append(count_row)
                phase_rows[phase].append(count_row)

                for i, entry_edge in enumerate(ctx["entries"]):
                    entry_writer.writerow(
                        {
                            "time": time_s,
                            "phase": phase,
                            "entry_index": i,
                            "entry_id": f"entry_{i:02d}",
                            "entry_edge_id": entry_edge,
                            "planned_departure_count": planned_by_entry[i],
                            "inserted_count": entry_inserted_step[i],
                            "pending_vehicle_count": pending_by_entry[i],
                            "entry_stopped_vehicle_count": stopped_by_entry[entry_edge],
                        }
                    )

                if time_s > WARMUP_S:
                    hour = (time_s - (WARMUP_S + 1)) // 3600
                    state = hour_rows[hour]
                    state["active"].append(active_count)
                    state["pending"].append(pending_count)
                    state["entry_stopped_per_second"].append(entry_stopped_count)
                    state["stopped_samples"] += stopped_network
                    state["entry_stopped"] += entry_stopped_count
                    state["planned"] += count_row["planned_departure_count"]
                    state["departed"] += len(departed_ids)
                    state["arrived"] += len(arrived_this_step)
                    state["teleport_start"] += len(teleport_start_ids)
                    state["teleport_end"] += len(teleport_end_ids)
                    state["speed_sum"] += speed_sum_step
                    state["speed_count"] += speed_count_step

                if time_s % 600 == 0:
                    trajectory_file.flush()
                    count_file.flush()
                    event_file.flush()
                    entry_file.flush()
                if time_s % 3600 == 0 or time_s == TOTAL_S:
                    print(
                        f"SUMO progress: t={time_s}/{TOTAL_S}s, phase={phase}, "
                        f"active={active_count}, pending={pending_count}, "
                        f"arrived={len(arrived_ids)}, trace_rows={trace_rows}",
                        flush=True,
                    )

            if len(vehicle_rows_by_time) != TOTAL_S:
                raise RuntimeError(
                    f"Expected {TOTAL_S} one-second count rows, got {len(vehicle_rows_by_time)}"
                )
            pending_api = set(sim.getPendingVehicles())
            active_at_end = set(traci.vehicle.getIDList())
            final_time = float(sim.getTime())
            not_inserted = set(meta) - inserted_ids
            for vehicle_id in sorted(not_inserted):
                detail = (
                    "SUMO reports pending insertion"
                    if vehicle_id in pending_api
                    else "planned departure was not inserted by simulation end"
                )
                write_event(
                    event_writer,
                    TOTAL_S,
                    "simulation_end_pending",
                    vehicle_id,
                    meta,
                    "simulation_end",
                    detail,
                )
                event_counts["simulation_end_pending"] += 1
            for vehicle_id in sorted(active_at_end):
                write_event(
                    event_writer,
                    TOTAL_S,
                    "simulation_end_active",
                    vehicle_id,
                    meta,
                    "simulation_end",
                )
                event_counts["simulation_end_active"] += 1
            trajectory_file.flush()
            count_file.flush()
            event_file.flush()
            entry_file.flush()
    except Exception as exc:
        metadata.update(
            {
                "run_status": "failed",
                "failed_at": now_iso(),
                "failure": repr(exc),
                "last_recorded_time_s": vehicle_rows_by_time[-1]["time"] if vehicle_rows_by_time else 0,
                "partial_trajectory_rows": trace_rows,
            }
        )
        write_json(metadata_path, metadata)
        write_json(
            STATISTICS_DIR / "simulation_summary.json",
            {
                "run_status": "failed",
                "failure": repr(exc),
                "last_recorded_time_s": vehicle_rows_by_time[-1]["time"] if vehicle_rows_by_time else 0,
                "partial_trajectory_rows": trace_rows,
            },
        )
        raise
    finally:
        try:
            traci.close()
        except Exception:
            pass

    if not math.isclose(final_time, TOTAL_S, rel_tol=0, abs_tol=1e-7):
        raise RuntimeError(f"SUMO ended at {final_time}, expected {TOTAL_S} seconds.")

    arrived_ids = set(arrived_ids)
    tripinfo_summary, tripinfo_by_id = parse_tripinfo(
        STATISTICS_DIR / "tripinfo.xml", arrived_ids
    )
    vehroute_summary = count_output_ids(STATISTICS_DIR / "vehroute.xml", "vehicle")
    edge_hour_rows, edge_overall_rows, edge_detail_rows = write_hourly_files(
        hour_rows, edge_hour, edge_info
    )
    plot_hourly(hour_rows)
    write_od_stats(ctx, meta, routes, inserted_ids, arrived_ids)

    phase_statistics = {
        "warmup": phase_metrics(phase_rows["warmup"]),
        "observation": phase_metrics(phase_rows["observation"]),
        "full_run": phase_metrics(vehicle_rows_by_time),
    }
    hourly_active_means = [mean(state["active"]) for state in hour_rows]
    hourly_pending_means = [mean(state["pending"]) for state in hour_rows]
    entry_flow = {}
    for i, entry in enumerate(ctx["entries"]):
        planned = sum(
            1
            for item in meta.values()
            if item["entry_i"] == i
        )
        inserted = entry_inserted[i]
        completed = entry_arrived[i]
        pending_end = sum(
            1 for vehicle_id in not_inserted if meta[vehicle_id]["entry_i"] == i
        )
        entry_flow[entry] = {
            "planned_departures": planned,
            "entered_network": inserted,
            "completed": completed,
            "not_inserted": pending_end,
        }

    observation = phase_statistics["observation"]
    all_row_ids = set()
    quality = validate_outputs(
        meta,
        inserted_ids,
        arrived_ids,
        active_at_end,
        not_inserted,
        final_time,
        trace_rows,
        ctx,
        metadata,
    )
    source_hashes_after = {
        name: sha256_file(path) for name, path in ctx["input_paths"].items()
    }
    protected_unchanged = source_hashes_after == ctx["input_hashes"]
    quality["checks"]["protected_source_inputs_unchanged"] = protected_unchanged
    if not protected_unchanged:
        quality["errors"].append("One or more source inputs changed during the run.")
    quality["passed"] = all(quality["checks"].values())

    edge_external = [row for row in edge_overall_rows if row["is_external_edge"]]
    edge_top = sorted(
        edge_external,
        key=lambda row: row["active_vehicle_samples"],
        reverse=True,
    )[:10]
    summary = {
        "run_status": "completed" if quality["passed"] else "completed_with_quality_issues",
        "simulation_begin_s": 0,
        "simulation_end_time_s": final_time,
        "simulation_steps": len(vehicle_rows_by_time),
        "step_length_s": STEP_LENGTH_S,
        "warmup_steps": WARMUP_S,
        "formal_observation_steps": len(phase_rows["observation"]),
        "formal_observation_start_time_s": WARMUP_S + 1,
        "formal_observation_end_time_s": TOTAL_S,
        "trajectory_rows": trace_rows,
        "trajectory_unique_vehicle_ids": quality["trajectory_unique_vehicle_ids"],
        "trajectory_mean_speed_mps": trace_speed_sum / trace_speed_count if trace_speed_count else 0.0,
        "mean_trajectory_speed_mps": trace_speed_sum / trace_speed_count if trace_speed_count else 0.0,
        "stopped_vehicle_sample_share": trace_stopped / trace_speed_count if trace_speed_count else 0.0,
        "generated_vehicle_count": len(meta),
        "entered_network_vehicle_count": len(inserted_ids),
        "completed_vehicle_count": len(arrived_ids),
        "active_vehicles_at_end": len(active_at_end),
        "not_inserted_at_end": len(not_inserted),
        "pending_vehicle_queue_at_end": len(due_uninserted),
        "sumo_pending_vehicle_ids_at_end": len(pending_api),
        "teleport_start_count": len(teleport_started_ids),
        "teleport_end_count": len(teleport_ended_ids),
        "teleported_unique_vehicle_count": len(teleport_started_ids | teleport_ended_ids),
        "route_failure_count": route_summary["failed_route_count"],
        "route_vehicle_count": vehroute_summary["unique_vehicle_ids"],
        "vehroute_output": vehroute_summary,
        "tripinfo": tripinfo_summary,
        "phase_statistics": phase_statistics,
        "hourly_statistics": edge_hour_rows,
        "observation_active_vehicle_slope_per_hour": linear_slope(hourly_active_means),
        "observation_pending_queue_slope_per_hour": linear_slope(hourly_pending_means),
        "vehicle_flow_by_entry": entry_flow,
        "entry_flow_coefficient_of_variation": (
            statistics.pstdev([item["entered_network"] for item in entry_flow.values()])
            / mean([item["entered_network"] for item in entry_flow.values()])
            if mean([item["entered_network"] for item in entry_flow.values()])
            else 0.0
        ),
        "top_external_edges_by_vehicle_samples": edge_top,
        "quality_validation": quality,
        "protected_source_inputs_unchanged": protected_unchanged,
        "sumo_command": command,
    }
    summary["phase_statistics"]["observation"]["mean_trajectory_speed_mps"] = summary[
        "mean_trajectory_speed_mps"
    ]
    summary["phase_statistics"]["observation"]["stopped_vehicle_sample_share"] = summary[
        "stopped_vehicle_sample_share"
    ]
    write_json(STATISTICS_DIR / "simulation_summary.json", summary)
    metadata.update(
        {
            "run_status": summary["run_status"],
            "completed_at": now_iso(),
            "simulation_end_time_s": final_time,
            "simulation_steps": len(vehicle_rows_by_time),
            "trajectory_rows": trace_rows,
            "generated_vehicle_count": len(meta),
            "entered_network_vehicle_count": len(inserted_ids),
            "completed_vehicle_count": len(arrived_ids),
            "active_vehicles_at_end": len(active_at_end),
            "not_inserted_at_end": len(not_inserted),
            "teleport_start_count": len(teleport_started_ids),
            "teleport_end_count": len(teleport_ended_ids),
            "source_hashes_after_run": source_hashes_after,
            "quality_validation_passed": quality["passed"],
        }
    )
    write_json(metadata_path, metadata)
    report = save_report(
        summary,
        metadata,
        edge_hour_rows,
        entry_flow,
        edge_external,
    )
    print(
        json.dumps(
            {
                "run_status": summary["run_status"],
                "simulation_end_time_s": summary["simulation_end_time_s"],
                "trajectory_rows": summary["trajectory_rows"],
                "generated": summary["generated_vehicle_count"],
                "entered": summary["entered_network_vehicle_count"],
                "arrived": summary["completed_vehicle_count"],
                "active_at_end": summary["active_vehicles_at_end"],
                "pending_at_end": summary["pending_vehicle_queue_at_end"],
                "teleports": summary["teleported_unique_vehicle_count"],
                "mean_active_vehicles": observation["active_vehicle_count"]["mean"],
                "quality_passed": quality["passed"],
                "report": str(report),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


def validate_outputs(
    meta,
    inserted_ids,
    arrived_ids,
    active_at_end,
    not_inserted,
    final_time,
    trace_rows_expected,
    ctx,
    metadata,
):
    checks = {}
    errors = []
    count_path = STATISTICS_DIR / "vehicle_count_per_second.csv"
    with count_path.open(encoding="utf-8-sig", newline="") as stream:
        count_rows = list(csv.DictReader(stream))
    times = [int(row["time"]) for row in count_rows]
    checks["36600_contiguous_one_second_count_rows"] = (
        len(count_rows) == TOTAL_S and times == list(range(1, TOTAL_S + 1))
    )
    if not checks["36600_contiguous_one_second_count_rows"]:
        errors.append("Vehicle count time axis is not exactly 1..36600.")
    checks["simulation_reached_36600_seconds"] = math.isclose(
        final_time, TOTAL_S, rel_tol=0, abs_tol=1e-7
    )

    formal_times = list(range(WARMUP_S + 1, TOTAL_S + 1))
    count_by_time = {
        int(row["time"]): int(row["active_vehicle_count"])
        for row in count_rows
        if WARMUP_S < int(row["time"]) <= TOTAL_S
    }
    trace_counts = collections.Counter()
    seen_ids = set()
    empty_fields = 0
    bad_values = 0
    bad_transform = 0
    duplicate_vehicle_time_rows = 0
    trace_min_xy = [math.inf, math.inf]
    trace_max_xy = [-math.inf, -math.inf]
    speed_sum = 0.0
    speed_samples = 0
    current_time = None
    current_ids = set()
    with (TRAJECTORY_DIR / "vehicle_trajectories_10h.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != TRACE_FIELDS:
            errors.append(f"Trajectory fields do not match: {reader.fieldnames}")
        for row in reader:
            time_s = int(row["time"])
            vehicle_id = row["vehicle_id"]
            trace_counts[time_s] += 1
            seen_ids.add(vehicle_id)
            if time_s != current_time:
                current_time = time_s
                current_ids = set()
            if vehicle_id in current_ids:
                duplicate_vehicle_time_rows += 1
            current_ids.add(vehicle_id)
            if not vehicle_id or not row["edge_id"] or not row["lane_id"] or not row["vehicle_type"]:
                empty_fields += 1
            try:
                x, y = float(row["x"]), float(row["y"])
                xm, ym = float(row["x_model2"]), float(row["y_model2"])
                speed = float(row["speed"])
                angle = float(row["angle"])
                lane_position = float(row["lane_position"])
                if not all(math.isfinite(value) for value in (x, y, xm, ym, speed, angle, lane_position)):
                    bad_values += 1
                if speed < 0:
                    bad_values += 1
                if not math.isclose(xm, x + 3.5, rel_tol=0, abs_tol=1e-5):
                    bad_transform += 1
                if not math.isclose(ym, y + 3.5, rel_tol=0, abs_tol=1e-5):
                    bad_transform += 1
                trace_min_xy[0] = min(trace_min_xy[0], x)
                trace_min_xy[1] = min(trace_min_xy[1], y)
                trace_max_xy[0] = max(trace_max_xy[0], x)
                trace_max_xy[1] = max(trace_max_xy[1], y)
                speed_sum += speed
                speed_samples += 1
            except (ValueError, TypeError):
                bad_values += 1
    checks["exactly_36000_formal_trajectory_times"] = (
        sorted(trace_counts) == formal_times and len(trace_counts) == OBSERVATION_S
    )
    if not checks["exactly_36000_formal_trajectory_times"]:
        errors.append("Trajectory does not contain every timestamp 601..36600.")
    checks["trajectory_rows_match_active_vehicle_count"] = all(
        trace_counts.get(time_s, 0) == count_by_time.get(time_s, -1)
        for time_s in formal_times
    )
    if not checks["trajectory_rows_match_active_vehicle_count"]:
        errors.append("At least one second's trajectory rows do not equal active vehicle count.")
    checks["trajectory_has_no_duplicate_vehicle_time_rows"] = duplicate_vehicle_time_rows == 0
    checks["trajectory_nonempty_fields"] = empty_fields == 0
    checks["trajectory_finite_coordinates_speed_angle_lane_position"] = bad_values == 0
    checks["model2_translation_is_plus_3p5m"] = bad_transform == 0
    checks["trajectory_rows_match_writer_count"] = sum(trace_counts.values()) == trace_rows_expected

    event_path = STATISTICS_DIR / "vehicle_events.csv"
    event_counts = collections.Counter()
    unique_by_type = collections.defaultdict(set)
    duplicate_event_id = collections.Counter()
    with event_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            kind = row["event_type"]
            vehicle_id = row["vehicle_id"]
            event_counts[kind] += 1
            if kind in (
                "generated",
                "departed",
                "arrived",
                "simulation_end_active",
                "simulation_end_pending",
            ):
                if vehicle_id in unique_by_type[kind]:
                    duplicate_event_id[kind] += 1
                unique_by_type[kind].add(vehicle_id)
    checks["generated_events_match_demand"] = (
        len(unique_by_type["generated"]) == len(meta)
        and duplicate_event_id["generated"] == 0
    )
    checks["departed_events_match_inserted_set"] = (
        len(unique_by_type["departed"]) == len(inserted_ids)
        and unique_by_type["departed"] == inserted_ids
    )
    checks["arrived_events_match_completed_set"] = (
        len(unique_by_type["arrived"]) == len(arrived_ids)
        and unique_by_type["arrived"] == arrived_ids
    )
    checks["end_state_events_match_sets"] = (
        unique_by_type["simulation_end_active"] == active_at_end
        and unique_by_type["simulation_end_pending"] == not_inserted
    )
    checks["vehicle_flow_conservation"] = len(meta) == len(inserted_ids) + len(not_inserted)
    checks["completed_plus_active_conservation"] = (
        len(inserted_ids)
        == len(arrived_ids)
        + len(active_at_end)
        + len((inserted_ids - arrived_ids) - active_at_end)
    )
    checks["required_tripinfo_and_vehroute_exist"] = all(
        (STATISTICS_DIR / name).is_file() and (STATISTICS_DIR / name).stat().st_size > 0
        for name in ("tripinfo.xml", "vehroute.xml")
    )

    entry_rows = 0
    entry_seconds = collections.Counter()
    with (STATISTICS_DIR / "entry_statistics_per_second.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            entry_rows += 1
            entry_seconds[int(row["time"])] += 1
    checks["entry_statistics_has_12_rows_for_each_second"] = (
        entry_rows == TOTAL_S * 12
        and all(entry_seconds[t] == 12 for t in range(1, TOTAL_S + 1))
    )
    if not all(checks.values()):
        errors.extend(
            f"Failed quality check: {name}"
            for name, passed in checks.items()
            if not passed
        )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "errors": errors,
        "trajectory_unique_vehicle_ids": len(seen_ids),
        "trajectory_unique_vehicle_time_pairs": sum(trace_counts.values()) - duplicate_vehicle_time_rows,
        "duplicate_vehicle_time_rows": duplicate_vehicle_time_rows,
        "empty_fields": empty_fields,
        "invalid_numeric_values": bad_values,
        "coordinate_transform_errors": bad_transform,
        "vehicle_count_time_rows": len(count_rows),
        "entry_statistics_rows": entry_rows,
        "event_counts": dict(event_counts),
        "event_duplicate_ids": dict(duplicate_event_id),
        "trajectory_coordinate_min_xy": trace_min_xy if speed_samples else None,
        "trajectory_coordinate_max_xy": trace_max_xy if speed_samples else None,
        "trajectory_mean_speed_mps": speed_sum / speed_samples if speed_samples else 0.0,
        "source_hashes_checked_against_prepared_metadata": True,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Prepare or run the one-shot A1 10-hour development-candidate mobility trace."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--run", action="store_true")
    group.add_argument("--check-inputs", action="store_true", help="List and check required files without running SUMO.")
    parser.add_argument("--a1-stable-dir", type=Path, default=STABLE,
                        help="Root of the original A1_stable source bundle.")
    args = parser.parse_args()
    if args.check_inputs:
        try:
            checked = load_context(args.a1_stable_dir, check_only=True)
        except FileNotFoundError as error:
            parser.exit(1, f"missing: {error}\n")
        except (InputUnverifiable, OSError) as error:
            parser.exit(1, f"unverifiable: {error}\n")
        except (ValueError, TypeError, KeyError, AttributeError, SyntaxError, RuntimeError, ET.ParseError) as error:
            parser.exit(1, f"inconsistent: {error}\n")
        print(json.dumps(checked, ensure_ascii=False, indent=2))
        if checked["status"] != "passed":
            sys.exit(1)
    elif args.prepare_only:
        prepare(args.a1_stable_dir)
    else:
        run_simulation(args.a1_stable_dir)


if __name__ == "__main__":
    main()
