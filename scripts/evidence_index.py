"""Assemble a narrated-by-caption functional demonstration from captured SUMO views."""
import json
from pathlib import Path
import subprocess
import tempfile

EV = Path(__file__).resolve().parents[1] / "project_evidence"
FIXED = EV / "videos/fixed_time/demonstration-fixed-time-low-symmetric-200000-ep0.mp4"
TRAINING = EV / "videos/training/training-training-dqn-low-symmetric-123-ep1.mp4"


def encode(source, dest, delay, label, details, start=0, duration=None):
    # The first pilot used a viewport smaller than its requested offscreen canvas.
    # Crop that pilot to the rendered junction before scaling it for presentation.
    crop = "crop=960:540:267:435," if source == FIXED else ""
    style = "fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf:fontcolor=white"
    filters = (
        f"{crop}scale=1920:900:force_original_aspect_ratio=decrease,"
        "pad=1920:1080:(ow-iw)/2:0:color=0x10343b,"
        f"setpts={delay}*PTS,fps=24,"
        f"drawtext={style}:fontsize=42:x=65:y=926:text='{label}',"
        f"drawtext={style}:fontsize=29:x=65:y=997:text='{details}'"
    )
    args = ["ffmpeg","-loglevel","error","-y","-ss",str(start),"-i",str(source)]
    if duration:
        args.extend(["-t", str(duration)])
    subprocess.run(args+["-vf",filters,"-an","-c:v","libx264","-threads","2","-preset","veryfast",
                          "-crf","23","-pix_fmt","yuv420p",str(dest)],check=True)


def describe(path, source, title, sources):
    meta = json.loads(source.with_suffix(".json").read_text())
    meta.update(file=str(path.relative_to(EV)), description=title, purpose="targeted demonstration",
                sources=[str(p.relative_to(EV)) for p in sources])
    if len(sources) > 1:
        meta.update(controller="fixed-time and training DQN", seed="200000 and 123", episode="see source clips",
                    route_sha256="see source sidecars", time_s="see source clips")
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    emergency = EV / "videos/emergency_priority/red-to-clearance.mp4"
    movie = EV / "videos/demonstration/single-intersection-walkthrough.mp4"
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        encode(TRAINING, work/"opening.mp4", 1, "Learning at the four-way junction",
               "Production training  |  episode 1  |  seed 123  |  pink indicates emergency vehicles")
        with (work/"parts.txt").open("w") as listing:
            for index,(t,end,title) in enumerate([
                (50,58,"Emergency detection at 53 s on a conflicting green"),
                (58,64,"Yellow from 58 s followed by all-red from 62 s"),
                (64,74,"Compatible green at 64 s and first verified exit at 69 s"),
                (74,90,"A second movement receives compatible green at 80 s"),
                (90,106,"Last emergency clears at 90 s and ordinary green returns at 96 s")]):
                path=work/f"part{index}.mp4"
                encode(FIXED,path,4,title,f"Targeted fixed-time demonstration  |  seed 200000  |  simulation {t}–{end} s",
                       (t-50)/4,end-t)
                listing.write(f"file '{path.name}'\n")
        def join(listing, output):
            subprocess.run(["ffmpeg","-loglevel","error","-y","-f","concat","-safe","0","-i",str(listing),
                            "-c","copy","-movflags","+faststart",str(output)],check=True)
        join(work/"parts.txt", emergency)
        listing=work/"walkthrough.txt"
        listing.write_text("file 'opening.mp4'\n"+(work/"parts.txt").read_text())
        join(listing,movie)
    describe(emergency,FIXED,"Conflicting detection, clearance, grants, exits and ordinary service, 50–106 s",[FIXED])
    describe(movie,FIXED,"Training view followed by the fixed-time emergency service sequence",[TRAINING,FIXED])
