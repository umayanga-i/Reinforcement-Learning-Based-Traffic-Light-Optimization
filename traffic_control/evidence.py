"""Bounded observation of one SUMO GUI view. No desktop or audio capture."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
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
    half_extent_metres: float = 30.0
    window_screenshots: bool = False

    @classmethod
    def from_args(cls, args):
        values = (args.delay_ms, args.max_shots, args.frequency_s, args.clip_frames)
        if min(values) < 0 or args.clip_frames > 480:
            raise ValueError("Use nonnegative display limits and at most 480 clip frames")
        episodes = frozenset(int(s) for s in args.gui_episodes.split(",") if s)
        if any(n < 1 for n in episodes):
            raise ValueError("GUI episodes start at one")
        if not math.isfinite(args.view_half_extent_metres) or args.view_half_extent_metres <= 0:
            raise ValueError("View half extent must be finite and positive, in metres")
        return cls(args.evidence.resolve() if args.evidence else None, *values,
                   frozenset(args.triggers.split(",")), episodes, args.gui, args.view_half_extent_metres,
                   args.window_screenshots)


def add_options(parser):
    parser.add_argument("--evidence", type=Path, help="capture directory (GUI runs only)")
    parser.add_argument("--delay-ms", type=int, default=0)
    parser.add_argument("--max-shots", type=int, default=18, help="per GUI episode")
    parser.add_argument("--frequency-s", type=int, default=0, help="optional periodic supplement")
    parser.add_argument("--clip-frames", type=int, default=80, help="one frame per simulated second, 4 fps")
    parser.add_argument("--triggers", default="intersection,movement,queue,approach,detected,yellow,all_red,grant,entered_junction,cleared,resumed,multiple")
    parser.add_argument("--gui-episodes", default="", help="comma-separated training episodes, empty for all")
    parser.add_argument("--view-half-extent-metres", type=float, default=30.0,
                        help="junction camera half-height in metres (default: 30)")
    parser.add_argument("--window-screenshots", action="store_true",
                        help="also capture this SUMO window with its toolbar (Linux X11; ImageMagick)")


def find_sumo_window(connection) -> str:
    """Find only the window belonging to this TraCI-owned SUMO process."""
    process_id = connection._process.pid
    remote_port = connection._socket.getpeername()[1]
    tree = subprocess.check_output(["xwininfo", "-root", "-tree"], text=True)
    for window in re.findall(r'^\s*(0x[0-9a-f]+)\s+"[^"\n]*SUMO[^"\n]*"', tree, re.MULTILINE):
        value = subprocess.check_output(
            ["xprop", "-id", window, "_NET_WM_PID", "WM_COMMAND", "WM_CLASS"], text=True)
        # FOX windows may omit _NET_WM_PID; their command still identifies this
        # connection by its unique TraCI port. Never fall back to the desktop.
        if (f"_NET_WM_PID(CARDINAL) = {process_id}\n" in value or
                (f'"--remote-port", "{remote_port}"' in value and
                 '"SUMO GUI", "sumo-gui"' in value)):
            return window
    raise RuntimeError("Cannot identify the SUMO process window for capture")


@contextmanager
def observe_view(manager, options, metadata, controller, episode, purpose):
    gui = manager.connection.gui
    view = gui.getIDList()[0]
    gui.setSchema(view, "real world")
    extent = options.half_extent_metres
    gui.setBoundary(view, -extent, -extent, extent, extent)
    window = find_sumo_window(manager.connection) if options.window_screenshots and options.root else None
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
    pending_window = None
    root = options.root
    panel = {"training-dqn": "05_dqn_training", "fixed-time": "06_fixed_time_controller",
             "greedy-dqn": "07_trained_dqn_controller"}[controller]
    video_dir = {"training-dqn": "training", "fixed-time": "fixed_time", "greedy-dqn": "trained_dqn"}[controller]
    had_priority = False
    with tempfile.TemporaryDirectory() as tmp:
        frames = Path(tmp)
        def capture_window():
            nonlocal pending_window
            if pending_window is not None:
                path, t, label, events = pending_window
                subprocess.run(["import", "-window", window, str(path)], check=True)
                records.append((path, t, label, events, None))
                pending_window = None

        def capture(traffic, signal):
            nonlocal cursor, count, clip_start, had_priority, pending_window
            # SUMO repaints during simulationStep. Capture the previous tick's
            # window only after that repaint, matching its deferred viewport PNG.
            capture_window()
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
                if window:
                    window_path = path.with_name(path.stem + "-window.png")
                    pending_window = (window_path, t, label + " (SUMO window)", events)
                seen.update(fresh)
                count += 1
                frame = path if frame is None else frame
            if frame is not None:
                gui.screenshot(view, str(frame))
        yield capture
        if root is None:
            return
        capture_window()
        def publish(path, t, label, events):
            data = dict(file=str(path.relative_to(root)), purpose=purpose, controller=controller,
                        scenario=cell, seed=seed, episode=episode, time_s=t, description=label,
                        events=events, route_sha256=metadata["route_sha256"],
                        view_half_extent_metres=extent, scheme="real world",
                        sumo=manager.connection.getVersion()[1])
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
