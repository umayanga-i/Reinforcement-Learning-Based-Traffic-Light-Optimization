# Selected evidence files

Only the reviewed gallery is linked here. Raw captures, logs, caches, model binaries and full research run directories stay local. See [the gallery explanation](README.md) and [main README](../README.md) for interpretation and video previews.

The demonstrations use a separate 240 s profile with emergency probability 0.12. They illustrate behavior; they do not establish comparative research performance. Each retained screenshot/video has a JSON sidecar. Checksums and source filenames are recorded in [selection.json](gallery/selection.json).

| Selected file | Explanation |
|---|---|
| [screenshots/intersection.png](gallery/screenshots/intersection.png) | Verified four-arm intersection; real world scheme and close camera. |
| [screenshots/low-symmetric.png](gallery/screenshots/low-symmetric.png) | Frozen DQN, low-symmetric, trigger 100 s. A demonstration snapshot, not a controller performance estimate. |
| [screenshots/low-asymmetric.png](gallery/screenshots/low-asymmetric.png) | Frozen DQN, low-asymmetric, trigger 100 s. A demonstration snapshot, not a controller performance estimate. |
| [screenshots/moderate-symmetric.png](gallery/screenshots/moderate-symmetric.png) | Frozen DQN, moderate-symmetric, trigger 100 s. A demonstration snapshot, not a controller performance estimate. |
| [screenshots/moderate-asymmetric.png](gallery/screenshots/moderate-asymmetric.png) | Frozen DQN, moderate-asymmetric, trigger 100 s. A demonstration snapshot, not a controller performance estimate. |
| [screenshots/high-symmetric.png](gallery/screenshots/high-symmetric.png) | Frozen DQN, high-symmetric, trigger 100 s. A demonstration snapshot, not a controller performance estimate. |
| [screenshots/high-asymmetric.png](gallery/screenshots/high-asymmetric.png) | Frozen DQN, high-asymmetric, trigger 100 s. A demonstration snapshot, not a controller performance estimate. |
| [screenshots/fixed-time-high-symmetric.png](gallery/screenshots/fixed-time-high-symmetric.png) | Fixed-time with shared emergency arbitration, high-symmetric, trigger 100 s. |
| [screenshots/fixed-time-high-asymmetric.png](gallery/screenshots/fixed-time-high-asymmetric.png) | Fixed-time with shared emergency arbitration, high-asymmetric, trigger 100 s. |
| [screenshots/priority-yellow.png](gallery/screenshots/priority-yellow.png) | Outgoing N/S left group enters yellow at 56 s; minimum green has finished. |
| [screenshots/priority-all-red.png](gallery/screenshots/priority-all-red.png) | All signals red at 60 s after four seconds of yellow. |
| [screenshots/priority-grant.png](gallery/screenshots/priority-grant.png) | N/S through/right receives compatible green and the emergency batch is granted at 62 s. |
| [screenshots/priority-junction-entry.png](gallery/screenshots/priority-junction-entry.png) | Vehicle vehicle_000006 is observed entering the junction at 64 s. |
| [screenshots/priority-junction-exit.png](gallery/screenshots/priority-junction-exit.png) | Vehicle vehicle_000006 is observed on its intended outgoing edge at 71 s. |
| [screenshots/priority-ordinary-service.png](gallery/screenshots/priority-ordinary-service.png) | The capture trigger records a return to ordinary control at 139 s. |
| [videos/fixed-time-high-asymmetric.mp4](gallery/videos/fixed-time-high-asymmetric.mp4) | fixed-time, high-asymmetric, seed 100005; silent 25 s clip, four simulation seconds per playback second. |
| [videos/fixed-time-high-symmetric.mp4](gallery/videos/fixed-time-high-symmetric.mp4) | fixed-time, high-symmetric, seed 100002; silent 25 s clip, four simulation seconds per playback second. |
| [videos/fixed-time-low-asymmetric.mp4](gallery/videos/fixed-time-low-asymmetric.mp4) | fixed-time, low-asymmetric, seed 100003; silent 25 s clip, four simulation seconds per playback second. |
| [videos/fixed-time-low-symmetric.mp4](gallery/videos/fixed-time-low-symmetric.mp4) | fixed-time, low-symmetric, seed 100000; silent 25 s clip, four simulation seconds per playback second. |
| [videos/fixed-time-moderate-asymmetric.mp4](gallery/videos/fixed-time-moderate-asymmetric.mp4) | fixed-time, moderate-asymmetric, seed 100004; silent 25 s clip, four simulation seconds per playback second. |
| [videos/fixed-time-moderate-symmetric.mp4](gallery/videos/fixed-time-moderate-symmetric.mp4) | fixed-time, moderate-symmetric, seed 100001; silent 25 s clip, four simulation seconds per playback second. |
| [videos/greedy-dqn-high-asymmetric.mp4](gallery/videos/greedy-dqn-high-asymmetric.mp4) | greedy-dqn, high-asymmetric, seed 100005; silent 25 s clip, four simulation seconds per playback second. |
| [videos/greedy-dqn-high-symmetric.mp4](gallery/videos/greedy-dqn-high-symmetric.mp4) | greedy-dqn, high-symmetric, seed 100002; silent 25 s clip, four simulation seconds per playback second. |
| [videos/greedy-dqn-low-asymmetric.mp4](gallery/videos/greedy-dqn-low-asymmetric.mp4) | greedy-dqn, low-asymmetric, seed 100003; silent 25 s clip, four simulation seconds per playback second. |
| [videos/greedy-dqn-low-symmetric.mp4](gallery/videos/greedy-dqn-low-symmetric.mp4) | greedy-dqn, low-symmetric, seed 100000; silent 25 s clip, four simulation seconds per playback second. |
| [videos/greedy-dqn-moderate-asymmetric.mp4](gallery/videos/greedy-dqn-moderate-asymmetric.mp4) | greedy-dqn, moderate-asymmetric, seed 100004; silent 25 s clip, four simulation seconds per playback second. |
| [videos/greedy-dqn-moderate-symmetric.mp4](gallery/videos/greedy-dqn-moderate-symmetric.mp4) | greedy-dqn, moderate-symmetric, seed 100001; silent 25 s clip, four simulation seconds per playback second. |
| [diagrams/dqn_architecture.svg](gallery/diagrams/dqn_architecture.svg) | Architecture illustration; describes the implementation, not a measured outcome. |
| [diagrams/emergency_detection.svg](gallery/diagrams/emergency_detection.svg) | Architecture illustration; describes the implementation, not a measured outcome. |
| [diagrams/evaluation.svg](gallery/diagrams/evaluation.svg) | Architecture illustration; describes the implementation, not a measured outcome. |
| [diagrams/paired_testing.svg](gallery/diagrams/paired_testing.svg) | Architecture illustration; describes the implementation, not a measured outcome. |
| [diagrams/replay_target.svg](gallery/diagrams/replay_target.svg) | Architecture illustration; describes the implementation, not a measured outcome. |
| [diagrams/safe_preemption.svg](gallery/diagrams/safe_preemption.svg) | Architecture illustration; describes the implementation, not a measured outcome. |
| [diagrams/scenario_generation.svg](gallery/diagrams/scenario_generation.svg) | Architecture illustration; describes the implementation, not a measured outcome. |
| [diagrams/state_action_reward.svg](gallery/diagrams/state_action_reward.svg) | Architecture illustration; describes the implementation, not a measured outcome. |
| [diagrams/sumo_traci.svg](gallery/diagrams/sumo_traci.svg) | Architecture illustration; describes the implementation, not a measured outcome. |
| [diagrams/system_architecture.svg](gallery/diagrams/system_architecture.svg) | Architecture illustration; describes the implementation, not a measured outcome. |
| [data/capture-review.csv](gallery/data/capture-review.csv) | Published measurement/provenance source. |
| [data/demonstration-configuration.json](gallery/data/demonstration-configuration.json) | Published measurement/provenance source. |
| [data/demonstration-runs.csv](gallery/data/demonstration-runs.csv) | Published measurement/provenance source. |
| [data/gpu-verification.json](gallery/data/gpu-verification.json) | Published measurement/provenance source. |
| [data/model-selection.json](gallery/data/model-selection.json) | Published measurement/provenance source. |
| [data/priority-events.json](gallery/data/priority-events.json) | Published measurement/provenance source. |
| [data/training-configuration.json](gallery/data/training-configuration.json) | Published measurement/provenance source. |
| [data/training-episodes.csv](gallery/data/training-episodes.csv) | Published measurement/provenance source. |
| [data/training-loss.csv](gallery/data/training-loss.csv) | Published measurement/provenance source. |
| [figures/training-history.png](gallery/figures/training-history.png) | Completed CPU training and validation history generated from the published CSVs. |
| [data/validation.json](gallery/data/validation.json) | 117 passing tests, pinned environment and matched GUI replay evidence. |
| [previews/fixed-time-high-asymmetric.gif](gallery/previews/fixed-time-high-asymmetric.gif) | fixed-time, high-asymmetric, seed 100005; looping 25 s README preview derived from the reviewed MP4, 640 px wide at 8 fps; same 4x playback speed. |
| [previews/greedy-dqn-high-asymmetric.gif](gallery/previews/greedy-dqn-high-asymmetric.gif) | greedy-dqn, high-asymmetric, seed 100005; looping 25 s README preview derived from the reviewed MP4, 640 px wide at 8 fps; same 4x playback speed. |
