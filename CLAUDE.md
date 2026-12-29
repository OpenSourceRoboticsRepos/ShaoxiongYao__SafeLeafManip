# CLAUDE.md

SafeLeafManip (ICRA 2025, Yao, Pan, Bennewitz, Hauser): completes the shape of a branch and of a sweet pepper
hidden by a leaf, then simulates pulling the leaf aside and counts the visible fruit surface.

## Layout
- `scripts/plant_shape_completion.py`: branch (cylinder + ARAP), free space (OctoMap), fruit (DeepSDF fit).
- `scripts/plant_simulate_action.py`: grasp points on the leaf, 6 pull directions x 4 distances (0-8 cm),
  embedded deformation graph, ray casting of the visible fruit voxels.
- `configs/*.yaml`: all parameters. `ssc_lmap/`: the library; `robot_control/` is not used by the scripts.
- `ssc_lmap/HortiMapping`: submodule with the pretrained DeepSDF weights (`deepsdf/models/sweetpepper_32`).

## Input folder (as in the authors' `test_obj_100`)
`segmented/{branch,leaf,sweet pepper,cropped_scene}_pcd.ply` (robot frame, metres, z up) and
`raw/extrinsic.json` with `cam2rob` (4x4). The scripts write `completed/` and `sim_out/`.
The authors' scene is in a Box folder that has to be downloaded by hand with a browser.

## Docker (replication files, not from the authors)
    docker build -t osrr/shaoxiongyao__safeleafmanip:demo .
    mkdir -p out && docker run --rm --init --gpus all -u "$(id -u):$(id -g)" -v "$PWD/out:/out" \
        osrr/shaoxiongyao__safeleafmanip:demo          # one scene; add "full" for 12 scenes
- `docker/make_scenes.py` synthetic scenes with ground truth; `docker/headless.py` runs a script unmodified
  without its viewer windows; `docker/score.py` metrics; `docker/criterion.txt` pass criterion.
- Modes: `demo`, `full`, `scenes <seeds>`, `complete <dir>`, `act <dir>`, `score`.
- CUDA is mandatory (`.cuda()` is hard-coded).
