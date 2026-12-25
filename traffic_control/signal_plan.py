"""Verify the pinned single-junction contract before issuing any signal command."""
from dataclasses import dataclass
import hashlib
from types import MappingProxyType
from collections.abc import Mapping
from xml.etree import ElementTree as ET

from traci.connection import Connection

from .config import ROOT
from .simulator import NETWORK_SHA256

TLS_ID = "TL"
PROGRAM_ID = "0"
ACTION_ORDER = ("NS_through_right", "NS_left", "EW_through_right", "EW_left")
ACTION_COUNT = len(ACTION_ORDER)
Link = tuple[str, str, str]


@dataclass(frozen=True)
class SignalPlan:
    green_states: tuple[str, ...]
    yellow_states: tuple[str, ...]
    links: tuple[Link, ...]
    foes: tuple[frozenset[int], ...]
    lane_lengths_m: Mapping[str, float]
    movement_actions: Mapping[tuple[str, str], int]
    internal_lanes: frozenset[str]
    internal_movements: Mapping[str, tuple[str, str]]
    exit_edges: tuple[str, ...]

    @property
    def all_red_state(self) -> str:
        return "r" * len(self.links)

    @classmethod
    def verified(cls, connection: Connection) -> "SignalPlan":
        raw = (ROOT / "intersection" / "environment.net.xml").read_bytes()
        if hashlib.sha256(raw).hexdigest() != NETWORK_SHA256:
            raise ValueError("Expected the audited intersection")
        net = ET.fromstring(raw)
        logic = net.find(f"tlLogic[@id='{TLS_ID}'][@programID='{PROGRAM_ID}']")
        phases = tuple(p.attrib["state"] for p in logic.findall("phase"))
        junction = net.find(f"junction[@id='{TLS_ID}']")
        internal = tuple(junction.attrib["intLanes"].split())
        lane_lengths_m = {lane.get("id"): float(lane.get("length")) for lane in net.findall("edge/lane")}
        links = []
        movement_actions = {}
        expected_links = [set() for _ in range(ACTION_COUNT)]
        rows = sorted(net.findall(f"connection[@tl='{TLS_ID}']"), key=lambda row: int(row.get("linkIndex")))
        for index, row in enumerate(rows):
            source, destination = row.get("from"), row.get("to")
            via = row.get("via")
            if int(row.get("linkIndex")) != index or via != internal[index]:
                raise ValueError("Request and signal indices disagree")
            links.append((f"{source}_{row.get('fromLane')}", f"{destination}_{row.get('toLane')}", via))
            # Legacy output order, checked below against the discovered green link sets.
            axis = 0 if source in ("N2TL", "S2TL") else 2
            action = axis + int(row.get("dir") == "l")
            expected_links[action].add(index)
            if movement_actions.setdefault((source, destination), action) != action:
                raise ValueError("A route movement maps to multiple actions")
        masks = {int(r.get("index")): r.get("foes") for r in junction.findall("request")}
        foes = tuple(frozenset(j for j, bit in enumerate(masks[i][::-1]) if bit == "1")
                     for i in range(len(links)))
        greens, yellows = phases[::2], phases[1::2]
        for action, (green, yellow) in enumerate(zip(greens, yellows, strict=True)):
            active = {i for i, color in enumerate(green) if color == "G"}
            if (len(green) != len(links) or set(green) != {"G", "r"}
                    or green.replace("G", "y") != yellow or active != expected_links[action]
                    or any(foes[i] & active for i in active)):
                raise ValueError("Conflicting or unsupported action phase")
        if len(greens) != ACTION_COUNT or any(
            not any(foes[i] & right for i in left)
            for action, left in enumerate(expected_links) for right in expected_links[action + 1:]
        ):
            raise ValueError("Unexpected compatibility between action groups")

        tls = connection.trafficlight
        if tuple(tls.getIDList()) != (TLS_ID,) or tls.getProgram(TLS_ID) != PROGRAM_ID:
            raise ValueError("Unexpected live signal or active program")
        programs = [p for p in tls.getAllProgramLogics(TLS_ID) if p.programID == PROGRAM_ID]
        live_links = tuple(tuple(tuple(link) for link in group) for group in tls.getControlledLinks(TLS_ID))
        inbound_m = {source: lane_lengths_m[source] for source, _, _ in links}
        if (len(programs) != 1 or programs[0].type != 0
                or tuple(p.state for p in programs[0].phases) != phases
                or tuple(p.duration for p in programs[0].phases) != tuple(float(p.get("duration")) for p in logic)
                or live_links != tuple((link,) for link in links)
                or any(connection.lane.getLength(lane) != length_m for lane, length_m in inbound_m.items())):
            raise ValueError("Live SUMO program, controlled links or approach lengths differ from the verified XML")
        for i, (source, _, via) in enumerate(links):
            # The live API also reports mutually exclusive branches of the same input lane.
            expected_foes = {links[j][2] for j in foes[i]}
            same_lane_branches = {peer for other, _, peer in links if other == source and peer != via}
            if set(connection.lane.getInternalFoes(via)) != expected_foes | same_lane_branches:
                raise ValueError(f"Live SUMO conflicts differ for {via}")
        return cls(greens, yellows, tuple(links), foes, MappingProxyType(inbound_m),
                   MappingProxyType(movement_actions), frozenset(internal),
                   MappingProxyType({via: (source.rsplit("_", 1)[0], target.rsplit("_", 1)[0])
                                     for source, target, via in links}),
                   tuple(sorted({destination for _, destination in movement_actions})))
