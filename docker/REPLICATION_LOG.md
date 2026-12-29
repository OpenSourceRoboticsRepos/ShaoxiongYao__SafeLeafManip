---
venue: ICRA
year: 2025
repo: ShaoxiongYao__SafeLeafManip
url: https://github.com/ShaoxiongYao/SafeLeafManip
commit: 0d9efaa
paper: Safe Leaf Manipulation for Accurate Shape and Pose Estimation of Occluded Fruits
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/ (run_demo.sh, headless.py, make_scenes.py, score.py, criterion.txt)
base_image: python:3.9-slim-bookworm
gpu_required: "yes"
data: "synthetic (ours: 12 scenes from the released DeepSDF model); the authors' demo scene is in a Box folder that refuses automated downloads"
demo: both released scripts, unmodified, on synthetic pepper + branch + leaf scenes with known ground truth
run_command: "docker build -t osrr/shaoxiongyao__safeleafmanip:demo . && mkdir -p out && docker run --rm --init --gpus all -u $(id -u):$(id -g) -v $PWD/out:/out osrr/shaoxiongyao__safeleafmanip:demo"
result: failed
result_detail: "Our own pass criterion failed: plant_simulate_action.py crashed in 2 of 6 synthetic scenes (undefined vis_pcd when an action hides the fruit completely; 5 of 6 were required). The rest works: 24/24 completions, Chamfer 0.77 cm with and 0.46 cm without occlusion; with a workaround for the crash all 6 action simulations finish and the chosen action raises the visible fruit from 0.42 to 0.93. Not the paper's data"
fixes: "octomap-python built in a separate stage (C++11, cmake 3.24, Qt5); submodule HortiMapping cloned at the recorded commit; viewer windows replaced by a wrapper; optional workaround for the vis_pcd crash"
image_size: 7.3 GB
build_minutes: 11
work_minutes: 138
date: "2026-12-29"
---

## Summary
The repository releases the shape completion and the leaf-action simulation of the paper, with the pretrained DeepSDF model
(in a submodule). The only demo scene is in a Box folder whose robots.txt disallows automated downloads, so we did not fetch
it. We ran both scripts on **our own synthetic scenes**. Completion ran in all 24 cases and is clearly better without
occlusion. The action simulation crashed in 2 of 6 scenes because of a bug in the released code, so the criterion that we
wrote beforehand is not met and the result is `failed` by that rule. With a small workaround, all six simulations finish and
show the behaviour the paper describes. **No number here reproduces a table of the paper.**

## Repository
- `scripts/plant_shape_completion.py`: branch (cylinder + ARAP), free space (OctoMap), fruit (DeepSDF fit, 300 iterations).
- `scripts/plant_simulate_action.py`: up to 15 grasps x 6 directions x 4 distances (0 to 8 cm), deformation, ray casting.
- Not released, as far as we saw: the 12 artificial and 16 real test plants with ground truth, the evaluation code, the
  baselines, the action selection (Eq. 8) and the gripper/collision part inside the demo script.

## Steps
1. Image: `requirements.txt` as released (torch 2.1.1); `octomap-python` built as the README says, in its own stage.
2. `docker/headless.py` runs each script unmodified and only replaces the blocking Open3D windows.
3. `docker/make_scenes.py` (ours): fruit = blend of two training codes of the released model, scale 0.9 to 1.1, tilt 5 to
   25 deg; cylinder branch ending at the fruit top; curved leaf fixed to the branch; wall behind; pinhole camera at about
   0.8 m, 1.5 mm range noise. The leaf hides 30, 50 or 70 % of the fruit (4 scenes each); in the "clear" case it is turned aside.
4. The criterion was written before the first scored run. Two changes to the generator are dated in `docker/criterion.txt`:
   the camera was raised before scoring (the leaf base must be seen, see notes), and more "clear" leaf angles were added after
   scenes 0-9, because the generator had stopped at scene 10. Thresholds were not changed.
5. Action simulation, scenes 2 and 3, first run:
   `octomap_wrapper.py line 181: UnboundLocalError: local variable 'vis_pcd' referenced before assignment`.
   With no visible fruit voxel, `compute_visible_points(verbose=True)` never defines `vis_pcd`, but passes it to the viewer.
   `EMPTY_VIEW_FIX=1` in our wrapper calls it with `verbose=False`; the computation is the same.

## Result
| Criterion | Outcome |
|---|---|
| C1 scripts finish: >= 22/24 completions and >= 5/6 action simulations | **failed**: 24/24 and 4/6 |
| C2 completion clearly better without occlusion | holds: Chamfer ratio 1.67, better in 10/12 scenes, centre error lower |
| C3 best action adds >= 0.10 visible fruit in >= 5/6 scenes | **failed**: 4/6, only the two crashes are missing (6/6 with the workaround) |
| C4 energy does not fall with distance in >= 95 % of sequences | holds: 286/288 (423/426 with the workaround) |

Completion, mean of 12 synthetic scenes. The paper's column is for orientation only: other data, and our metric definitions.

| | hidden (ours) | clear (ours) | paper, occluded / without |
|---|---|---|---|
| Chamfer (cm) | 0.77 | 0.46 | 1.30 / 0.64 |
| Volume error (cm3) | 154 | 56 | 72.62 / 12.18 |
| Centre error (cm) | 1.16 | 0.56 | 1.06 / 0.30 |
| Axis angle (deg) | 20.3 | 18.3 | 16.64 / 12.00 |

- The axis angle hardly improves without occlusion, and is worse than assuming a vertical fruit (mean true tilt 15.0 deg).
- The error does not grow steadily with occlusion: Chamfer 0.52, 1.14 and 0.65 cm at 30, 50 and 70 % hidden. Two scenes
  at 50 % (7 and 10) are much too large (volume error 370 cm3).
- Actions, 6 scenes, with the workaround in scenes 2 and 3: visible share of the true fruit 0.42 at rest, 0.93 after the
  best action, 0.56 averaged over all moved actions. We select the action with Eq. 8 (lambda 1); the script does not.
- Runtimes on a Quadro P3000 with 2 CPU cores: branch 1.6 s, fruit 150 to 172 s (paper 13.76 s), whole action script 170 to
  222 s. The machine was shared (load 1 to 4); this is not a speed comparison.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ShaoxiongYao__SafeLeafManip.git
cd ShaoxiongYao__SafeLeafManip
docker build -t osrr/shaoxiongyao__safeleafmanip:demo .
mkdir -p out
RUN="docker run --rm --init --gpus all -u $(id -u):$(id -g) -v $PWD/out:/out"
$RUN osrr/shaoxiongyao__safeleafmanip:demo                            # one scene, about 10 min here
$RUN osrr/shaoxiongyao__safeleafmanip:demo full                       # 12 scenes, about 1.5 h here
$RUN -e EMPTY_VIEW_FIX=1 osrr/shaoxiongyao__safeleafmanip:demo full   # with the workaround
```
The authors' scene (not run by us): download `test_obj_100` with a browser from
https://uofi.box.com/s/hu77m4usywjo0segpzuoxuvyw1gohl48, then
```
RUN="docker run --rm --init --gpus all -u $(id -u):$(id -g) -v <path>/test_obj_100:/data"
$RUN osrr/shaoxiongyao__safeleafmanip:demo complete /data    # writes completed/ and completion.log
$RUN osrr/shaoxiongyao__safeleafmanip:demo act /data         # writes sim_out/ and action.log
```

## Limitations / notes
- The synthetic data are easier than real peppers: the fruit shapes come from the same model that the method fits, the
  segmentation is perfect, and the branch touches the fruit top as the method assumes.
- The visible share is measured on the true fruit, but with the leaf as deformed by the authors' simulator, not a real leaf.
  The gripper is not modelled.
- The script also crashes (`connect_leaf2branch`, IndexError) if no observed leaf point is within 16 mm of the observed
  branch; this happened in our debugging scene before the camera was raised.
- `final_energy.json` and `final_number_visible_pts.json` keep only the last distance (8 cm): the key has no distance. We read
  the other distances from the printed output.
- From reading the code: the fit maps world points to the model frame with `R`, and the mesh is placed back with `R` too, not
  its inverse. Placing it with the inverse did not give a clear answer on our data (angle 24.0 / 16.7 deg instead of 20.3 / 18.3).
- CUDA is mandatory (`.cuda()` is hard-coded); peak GPU memory 4.2 GB.
- Review (main session): recomputed with separate code from the saved meshes and action tables: Chamfer 0.768 / 0.459 cm, volume error 154 / 56 cm3, centre error 1.16 / 0.56 cm, clear case better in 10 of 12 scenes, energy rising in 423 of 426 sequences, best action as reported (0.42 to 0.93). The axis angles were not recomputed. The crash was confirmed in the source (`ssc_lmap/octomap_wrapper.py`: `vis_pcd` is only set when at least one point is visible) and in both logs. The label follows the criterion written before the runs: it reflects this crash on our synthetic scenes, where the leaf can hide the fruit completely, and does not say that the authors' own scene fails.
