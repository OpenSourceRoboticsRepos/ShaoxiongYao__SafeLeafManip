#!/usr/bin/env bash
# demo: scene 00, both conditions, plus one action simulation.  full: scenes 0-11, actions on 0-5.
# complete <dir> / act <dir>: one step on a folder with the layout of test_obj_100.
set -uo pipefail
cd /app || exit 1
OUT="${OUT_DIR:-/out}"
mode="${1:-demo}"

complete() {
  python docker/headless.py "$1/time_completion.json" scripts/plant_shape_completion.py \
    --segment_dir "$1/segmented" --shape_complete_dir "$1/completed" \
    --trans_params_fn "$1/raw/extrinsic.json" --shape_complete_config configs/shape_complete.yaml \
    > "$1/completion.log" 2>&1
  echo "[demo] completion $1 exit $?"
}
act() {
  LEAF_DUMP="$1/leaf_sim" python docker/headless.py "$1/time_action.json" scripts/plant_simulate_action.py \
    --segment_dir "$1/segmented" --shape_complete_dir "$1/completed" \
    --trans_params_fn "$1/raw/extrinsic.json" --simulate_action_config configs/simulate_action.yaml \
    --sim_out_dir "$1/sim_out" > "$1/action.log" 2>&1
  echo "[demo] action $1 exit $?"
}

case "$mode" in
  complete|act) "$mode" "$2" ;;
  scenes) shift; python docker/make_scenes.py "$OUT" "$@" ;;
  score) python docker/score.py "$OUT" ;;
  demo|full)
    seeds="0"; actions="0"
    if [ "$mode" = full ]; then seeds="0 1 2 3 4 5 6 7 8 9 10 11"; actions="0 1 2 3 4 5"; fi
    # shellcheck disable=SC2086
    python docker/make_scenes.py "$OUT" $seeds > "$OUT/scenes.log" 2>&1 || { tail "$OUT/scenes.log"; exit 1; }
    for s in $seeds; do
      for c in occluded clear; do complete "$OUT/$(printf 'scene_%02d' "$s")/$c"; done
    done
    for s in $actions; do act "$OUT/$(printf 'scene_%02d' "$s")/occluded"; done
    python docker/score.py "$OUT" ;;
  *) exec "$@" ;;
esac
