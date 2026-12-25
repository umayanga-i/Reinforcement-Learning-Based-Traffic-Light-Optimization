"""Summarize one shared episode against the complete scheduled population."""
from statistics import mean

from .config import ARMS
from .episode import EpisodeResult
from .scenario_generator import EMERGENCY_TYPE


def collect(metadata: dict, result: EpisodeResult) -> tuple[dict, list[dict]]:
    horizon = result.episode_reward.elapsed_s
    scheduled = metadata["vehicles"]
    ids = {v["id"] for v in scheduled}
    if (len(ids) != len(scheduled) or not result.arrived <= result.departed <= ids
            or not result.stopped_seconds.keys() <= result.departed or horizon != metadata["horizon_seconds"]):
        raise ValueError("Episode population or horizon differs from manifest")

    detections, grants, clearances = {}, {}, {}
    for event in result.events:
        if event["event"] == "detected":
            detections.setdefault(event["vehicle"], event["time_s"])
        elif event["event"] == "grant":
            grants.setdefault(event["vehicle"], event["time_s"])
        elif event["event"] == "cleared":
            clearances[event["vehicle"]] = event["elapsed_s"]

    vehicles = []
    for vehicle in scheduled:
        key = vehicle["id"]
        start = result.inserted_s.get(key)
        end = result.arrived_s.get(key)
        status = "pending" if start is None else result.final_location.get(key, "unobserved")
        delay = (horizon if start is None else start) - vehicle["depart_seconds"]
        wait = result.stopped_seconds.get(key, 0)
        vehicles.append(dict(vehicle, inserted=start is not None, arrived=end is not None,
                             inserted_s=start, arrived_s=end, status="arrived" if end is not None else status,
                             travel_s=end - start if end is not None else None,
                             exit_s=result.exited_s.get(key), teleported_s=result.teleported_s.get(key),
                             insertion_delay_s=delay, observed_delay_s=delay + wait,
                             observed_stopped_s=wait if start is not None else None,
                             detected_s=detections.get(key), first_grant_s=grants.get(key),
                             emergency_clearance_s=clearances.get(key)))

    summary = {}
    for name in ("normal", "emergency", "overall"):
        group = [v for v in vehicles if name == "overall" or
                 (v["type"] == EMERGENCY_TYPE) == (name == "emergency")]
        waits = [v["observed_stopped_s"] for v in group if v["inserted"]]
        total = sum(waits)
        arrived = sum(v["arrived"] for v in group)
        exits = sum(v["exit_s"] is not None for v in group)
        missing = name == "emergency" and not waits
        values = dict(scheduled=len(group), inserted=len(waits), arrived=arrived,
                      unfinished=len(group) - arrived, pending=len(group) - len(waits),
                      teleported=sum(v["teleported_s"] is not None for v in group),
                      wait_vehicle_seconds=None if missing else total,
                      mean_wait_s_per_inserted=mean(waits) if waits else None,
                      max_wait_s=max(waits, default=None),
                      mean_delay_s_per_scheduled=mean(v["observed_delay_s"] for v in group) if group else None,
                      mean_queue_vehicles=None if missing else total / horizon,
                      arrivals_per_hour=None if missing else 3600 * arrived / horizon,
                      junction_exits=exits, throughput_vehicles_per_hour=None if missing else 3600 * exits / horizon)
        summary.update({f"{name}_{key}": value for key, value in values.items()})
    for arm in ARMS:
        exposure = sum(v["observed_stopped_s"] or 0 for v in vehicles if v["origin"] == arm)
        summary[f"mean_queue_{arm}_vehicles"] = exposure / horizon
    summary.update(emergency_generated=summary["emergency_scheduled"], emergency_evaluated=summary["emergency_inserted"],
                   emergency_detected=len(detections), emergency_cleared=len(clearances),
                   emergency_detected_without_clearance=len(detections.keys() - clearances.keys()),
                   mean_emergency_clearance_s=mean(clearances.values()) if clearances else None,
                   priority_grants=sum(e["event"] == "grant" for e in result.events),
                   priority_override_seconds=sum(t.priority_action is not None and t.priority_action != t.ordinary_action
                                                 for t in result.signal_trace))
    return summary, vehicles
