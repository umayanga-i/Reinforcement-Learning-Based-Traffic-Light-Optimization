"""Bounded observation of one SUMO GUI view. No desktop or audio capture."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from .scenario_generator import EMERGENCY_TYPE, NORMAL_TYPE


@dataclass(frozen=True)
class ViewOptions:
    root: Path | None
    delay_ms: int
    limit: int
    frequency_s: int
    frames: int
    triggers: frozenset[str]
    episodes: frozenset[int]
    gui: bool | None

    @classmethod
    def from_args(cls, args):
        values = (args.delay_ms, args.max_shots, args.frequency_s, args.clip_frames)
        if min(values) < 0 or args.clip_frames > 480:
            raise ValueError("Use nonnegative display limits and at most 480 clip frames")
        episodes = frozenset(int(s) for s in args.gui_episodes.split(",") if s)
        if any(n < 1 for n in episodes):
            raise ValueError("GUI episodes start at one")
        return cls(args.evidence.resolve() if args.evidence else None, *values,
                   frozenset(args.triggers.split(",")), episodes, args.gui)


def add_options(parser):
    parser.add_argument("--evidence", type=Path, help="capture directory (GUI runs only)")
    parser.add_argument("--delay-ms", type=int, default=0)
    parser.add_argument("--max-shots", type=int, default=18, help="per GUI episode")
    parser.add_argument("--frequency-s", type=int, default=0, help="optional periodic supplement")
    parser.add_argument("--clip-frames", type=int, default=80, help="one frame per simulated second, 4 fps")
    parser.add_argument("--triggers", default="intersection,movement,queue,approach,detected,yellow,all_red,grant,entered_junction,cleared,resumed,multiple")
    parser.add_argument("--gui-episodes", default="", help="comma-separated training episodes, empty for all")


@contextmanager
def observe_view(manager, options, metadata, controller, episode, purpose):
    gui = manager.connection.gui
    view = gui.getIDList()[0]
    gui.setBoundary(view, -180, -180, 180, 180)
    types = manager.connection.vehicletype
    types.setColor(NORMAL_TYPE, (59, 163, 207, 255))
    types.setColor(EMERGENCY_TYPE, (255, 51, 102, 255))
    cell, seed = metadata["scenario"], metadata["seed"]
    prefix = f"{purpose}-{controller}-{cell}-{seed}-ep{episode}"
    if options.root:
        previous = list((options.root / "screenshots").glob(f"*/{prefix}-*.png"))
        if previous:
            import time as clock
            prefix += f"-take{clock.time_ns()}"
    seen = set()
    cursor = 0
    count = 0
    clip_start = None
    records = []
    root = options.root
    panel = {"training-dqn": "05_dqn_training", "fixed-time": "06_fixed_time_controller",
             "greedy-dqn": "07_trained_dqn_controller"}[controller]
    video_dir = {"training-dqn": "training", "fixed-time": "fixed_time", "greedy-dqn": "trained_dqn"}[controller]
    had_priority = False
    with tempfile.TemporaryDirectory() as tmp:
        frames = Path(tmp)
        def capture(traffic, signal):
            nonlocal cursor, count, clip_start, had_priority
            if options.delay_ms:
                time.sleep(options.delay_ms / 1000)
            if root is None:
                return
            t = signal.start_s
            events = manager.events[cursor:]
            cursor = len(manager.events)
            tags = [e["event"] for e in events]
            if t == 0:
                tags.append("intersection")
            nearby = [v for v in traffic.inbound.values() if v.distance_m < 140]
            if nearby:
                tags.append("movement")
            if sum(v.speed_mps < .1 for v in nearby) >= 3:
                tags.append("queue")
            if any(v.emergency for v in nearby):
                tags.append("approach")
            if len(manager.priority.requests) > 1:
                tags.append("multiple")
            if manager.priority.requests:
                had_priority = True
                tags.append(signal.stage.value)
            elif had_priority and signal.reason == "controller" and signal.stage.value == "green":
                tags.append("resumed")
                had_priority = False
            fresh = sorted((set(tags) & options.triggers) - seen)
            if options.frequency_s and t and t % options.frequency_s == 0:
                fresh.append("periodic")
            frame = None
            if nearby and clip_start is None:
                clip_start = t
            if clip_start is not None and t - clip_start < options.frames:
                frame = frames / f"{t-clip_start:04d}.png"
            if fresh and count < options.limit:
                category = panel
                if "intersection" in fresh:
                    category = "01_intersection"
                elif {"detected", "approach", "multiple"}.intersection(fresh):
                    category = "03_emergency_detection"
                elif manager.priority.requests or {"cleared", "resumed"}.intersection(fresh):
                    category = "04_signal_preemption"
                elif "queue" in fresh:
                    category = "02_traffic_scenarios"
                label = "-".join(fresh)
                path = root / "screenshots" / category / f"{prefix}-{t:05d}s-{label}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                records.append((path, t, label, events, frame))
                seen.update(fresh)
                count += 1
                frame = path if frame is None else frame
            if frame is not None:
                gui.screenshot(view, str(frame))
        yield capture
        if root is None:
            return
        def publish(path, t, label, events):
            data = dict(file=str(path.relative_to(root)), purpose=purpose, controller=controller,
                        scenario=cell, seed=seed, episode=episode, time_s=t, description=label,
                        events=events, route_sha256=metadata["route_sha256"])
            path.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")
        for path, t, label, events, frame in records:
            if frame:
                shutil.copyfile(frame, path)
            if not path.is_file() or path.stat().st_size < 100:
                raise RuntimeError(f"SUMO did not render {path}")
            publish(path, t, label, events)
        if list(frames.glob("*.png")):
            path = root / "videos" / video_dir / f"{prefix}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "4", "-i",
                            str(frames / "%04d.png"), "-c:v", "libx264", "-threads", "2",
                            "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], check=True)
            publish(path, clip_start, f"{len(list(frames.glob('*.png')))} consecutive simulation seconds at 4 fps", [])
