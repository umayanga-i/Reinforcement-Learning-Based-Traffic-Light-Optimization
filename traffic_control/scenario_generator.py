"""Generate and publish reusable demand inputs for the original intersection."""

import hashlib
import json
import platform
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .config import ARMS, MOVEMENT_OFFSETS, ROOT, SCENARIO_CELLS, Scenario, Seeds
from .simulator import NETWORK_SHA256

GENERATOR_VERSION = 1
NORMAL_TYPE = "standard_car"
EMERGENCY_TYPE = "emergency_vehicle"
INTERSECTION = ROOT / "intersection"


@dataclass(frozen=True)
class Route:
    id: str
    edges: tuple[str, str]
    lanes: tuple[int, ...]
    movement: str


@dataclass(frozen=True)
class Vehicle:
    id: str
    origin: str
    destination: str
    route: str
    movement: str
    depart_seconds: int
    depart_lane: int
    depart_speed_mps: float
    type: str


@dataclass(frozen=True)
class ScenarioArtifact:
    directory: Path
    metadata: dict

    @property
    def route_file(self) -> Path:
        return self.directory / "scenario.rou.xml"


def _catalog(
    network: bytes, snapshot: bytes, speed_mps: float
) -> tuple[dict[tuple[int, int], Route], dict[str, str]]:
    """Resolve legacy route IDs and usable numeric lanes from the original inputs."""
    net = ET.fromstring(network)
    original = ET.fromstring(snapshot)
    standard = original.find(f"vType[@id='{NORMAL_TYPE}']")
    if standard is None:
        raise ValueError("Standard vehicle type is missing from the original route file")
    vehicle_type = {**standard.attrib, "vClass": "passenger", "speedFactor": "normc(1,0,1,1)"}
    lane_speeds = {
        (edge.attrib["id"], int(lane.attrib["index"])): float(lane.attrib["speed"])
        for edge in net.findall("edge")
        if not edge.attrib["id"].startswith(":")
        for lane in edge.findall("lane")
    }
    connections: dict[tuple[str, str], list[tuple[str, int]]] = {}
    for link in net.findall("connection"):
        if link.get("tl") == "TL":
            key = (link.attrib["from"], link.attrib["to"])
            connections.setdefault(key, []).append((link.attrib["dir"], int(link.attrib["fromLane"])))

    original_routes = {element.attrib["id"]: element.attrib["edges"] for element in original.findall("route")}
    routes: dict[tuple[int, int], Route] = {}
    for source, origin in enumerate(ARMS):
        for movement, offset in MOVEMENT_OFFSETS.items():
            target = (source + offset) % len(ARMS)
            destination = ARMS[target]
            route_id = f"{origin}_{destination}"
            edges = (f"{origin}2TL", f"TL2{destination}")
            links = connections.get(edges, ())
            if original_routes.get(route_id) != " ".join(edges) or not links or any(
                direction != movement for direction, _ in links
            ):
                raise ValueError(f"Original route {route_id} is missing or disagrees with the network")
            lanes = tuple(sorted({lane for _, lane in links}))
            if speed_mps > min(float(vehicle_type["maxSpeed"]), *(lane_speeds[edges[0], lane] for lane in lanes)):
                raise ValueError(f"Departure speed exceeds a lane or vehicle speed limit for {route_id}")
            routes[source, target] = Route(route_id, edges, lanes, movement)
    return routes, vehicle_type


def _departure_times(config: Scenario, count: int, rng: np.random.Generator) -> np.ndarray:
    if config.arrival_distribution == "uniform":
        fractions = rng.random(count)
    else:
        with np.errstate(over="ignore"):
            draws = rng.weibull(config.weibull_shape, count)
        maximum = draws.max(initial=0)
        if not np.isfinite(maximum):
            raise ValueError("Weibull arrival draws overflowed. Increase weibull_shape.")
        fractions = draws / max(1.0, np.ceil(maximum))
    return np.minimum(np.floor(fractions * config.demand_seconds), config.demand_seconds - 1).astype(np.int64)


def _generate_vehicles(
    config: Scenario, level: str, distribution: str, seed: int, routes: dict[tuple[int, int], Route]
) -> list[Vehicle]:
    rngs = [np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(index,))) for index in range(5)]
    arrivals, approaches, destinations, lanes, classes = rngs
    count = getattr(config, level)
    times = _departure_times(config, count, arrivals)
    origins = approaches.choice(len(ARMS), size=count, p=getattr(config, distribution))
    emergency = classes.random(count) < config.emergency_probability
    destination_probabilities = [config.destination_probabilities(index) for index in range(len(ARMS))]
    vehicles = []
    for index, origin in enumerate(origins):
        destination = destinations.choice(len(ARMS), p=destination_probabilities[origin])
        route = routes[origin, destination]
        vehicles.append(Vehicle(
            id=f"vehicle_{index:06d}",
            origin=ARMS[origin],
            destination=ARMS[destination],
            route=route.id,
            movement=route.movement,
            depart_seconds=int(times[index]),
            depart_lane=int(lanes.choice(route.lanes)),
            depart_speed_mps=config.departure_speed_mps,
            type=EMERGENCY_TYPE if emergency[index] else NORMAL_TYPE,
        ))
    # Input order is generated-index order. Python's stable sort retains it within ties.
    vehicles.sort(key=lambda vehicle: vehicle.depart_seconds)
    return vehicles


def _route_xml(
    routes: dict[tuple[int, int], Route], vehicle_type: dict[str, str], vehicles: list[Vehicle]
) -> bytes:
    root = ET.Element("routes")
    ET.SubElement(root, "vType", vehicle_type)
    ET.SubElement(root, "vType", {**vehicle_type, "id": EMERGENCY_TYPE})
    for route in routes.values():
        ET.SubElement(root, "route", id=route.id, edges=" ".join(route.edges))
    for vehicle in vehicles:
        ET.SubElement(root, "vehicle", {
            "id": vehicle.id,
            "route": vehicle.route,
            "type": vehicle.type,
            "depart": str(vehicle.depart_seconds),
            "departLane": str(vehicle.depart_lane),
            "departSpeed": str(vehicle.depart_speed_mps),
        })
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def load_scenario(directory: Path) -> ScenarioArtifact:
    """Open a saved input bundle and verify it before handing it to SUMO."""
    directory = directory.resolve()
    with (directory / "metadata.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    artifact = ScenarioArtifact(directory, metadata)
    if metadata.get("generator_version") != GENERATOR_VERSION or metadata.get("network_sha256") != NETWORK_SHA256:
        raise ValueError(f"Incompatible scenario version or network: {directory}")
    if hashlib.sha256(artifact.route_file.read_bytes()).hexdigest() != metadata.get("route_sha256"):
        raise ValueError(f"Route checksum mismatch: {artifact.route_file}")
    # Metrics join on manifest IDs and classes. A route hash alone cannot detect
    # edits to these fields in the sidecar.
    vehicles = metadata["vehicles"]
    rows = ET.parse(artifact.route_file).findall("vehicle")
    emergency = sum(v["type"] == EMERGENCY_TYPE for v in vehicles)
    if metadata["counts"] != dict(total=len(rows), emergency=emergency, normal=len(rows) - emergency):
        raise ValueError("Scenario counts differ from route population")
    for row, vehicle in zip(rows, vehicles, strict=True):
        if (vehicle["route"] != f"{vehicle['origin']}_{vehicle['destination']}"
                or row.attrib != dict(id=vehicle["id"], route=vehicle["route"], type=vehicle["type"],
                                      depart=str(vehicle["depart_seconds"]), departLane=str(vehicle["depart_lane"]),
                                      departSpeed=str(vehicle["depart_speed_mps"]))):
            raise ValueError("Scenario vehicle manifest differs from route XML")
    return artifact


def prepare_scenario(
    config: Scenario, seeds: Seeds, split: str, level: str, distribution: str, repetition: int,
    output: Path = ROOT / "results" / "scenarios",
) -> ScenarioArtifact:
    """Publish the route and manifest together, or reuse the saved bundle."""
    if (level, distribution) not in SCENARIO_CELLS:
        raise ValueError(f"Unknown scenario category: {level}/{distribution}")
    seed = seeds.scenario_seed(split, level, distribution, repetition)
    network = (INTERSECTION / "environment.net.xml").read_bytes()
    if hashlib.sha256(network).hexdigest() != NETWORK_SHA256:
        raise ValueError("Original network checksum mismatch")
    snapshot = (INTERSECTION / "episode_routes.rou.xml").read_bytes()
    provenance = {
        "generator_version": GENERATOR_VERSION,
        "scenario": f"{level}-{distribution}",
        "split": split,
        "repetition": repetition,
        "seed": seed,
        "sumo_seed": seed,
        "network_sha256": NETWORK_SHA256,
        "source_route_sha256": hashlib.sha256(snapshot).hexdigest(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "configuration": asdict(config),
        "horizon_seconds": config.demand_seconds + config.clearance_seconds,
    }
    provenance_bytes = _json_bytes(provenance)
    fingerprint = hashlib.sha256(provenance_bytes).hexdigest()[:16]
    parent = output.resolve() / split / provenance["scenario"]
    directory = parent / f"{seed}-{fingerprint}"
    if not directory.exists():
        routes, vehicle_type = _catalog(network, snapshot, config.departure_speed_mps)
        vehicles = _generate_vehicles(config, level, distribution, seed, routes)
        xml = _route_xml(routes, vehicle_type, vehicles)
        emergency_count = sum(vehicle.type == EMERGENCY_TYPE for vehicle in vehicles)
        metadata = {
            **provenance,
            "counts": {"total": len(vehicles), "normal": len(vehicles) - emergency_count,
                       "emergency": emergency_count},
            "route_sha256": hashlib.sha256(xml).hexdigest(),
            "vehicles": [asdict(vehicle) for vehicle in vehicles],
        }
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".scenario-", dir=parent) as temporary:
            staged = Path(temporary) / "bundle"
            staged.mkdir()
            (staged / "scenario.rou.xml").write_bytes(xml)
            (staged / "metadata.json").write_bytes(_json_bytes(metadata))
            try:
                staged.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
    artifact = load_scenario(directory)
    if _json_bytes({key: artifact.metadata.get(key) for key in provenance}) != provenance_bytes:
        raise ValueError(f"Scenario settings do not match the saved bundle: {directory}")
    return artifact
