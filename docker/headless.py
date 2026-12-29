"""Run one of the authors' scripts unmodified, without a display.

usage: headless.py <record.json> <script.py> [script arguments]

Only open3d's draw_geometries (a blocking viewer window) is replaced. The timings that
the script collects but does not save go to <record.json>. If LEAF_DUMP is set, the
simulated leaf cloud shown in each 'Deformed leaf' window is stored in that folder.

EMPTY_VIEW_FIX=1 (off by default) avoids a crash of the released code: when an action hides the
fruit completely, compute_visible_points(verbose=True) uses the undefined variable vis_pcd for its
viewer window. The fix calls it with verbose=False, which only skips prints and that window.
"""
import json
import os
import runpy
import sys
import time

import numpy as np
import open3d as o3d
import torch

DUMP = os.environ.get("LEAF_DUMP")
COUNT = [0]


def no_window(geometries, *_args, **kwargs):
    if DUMP and kwargs.get("window_name", "").startswith("Deformed leaf"):
        # order in the authors' call: rest graph, moved graph, dense deformed cloud, arrows
        pts = np.asarray(geometries[2].points)
        np.save(os.path.join(DUMP, f"{COUNT[0]:04d}.npy"), pts.astype(np.float32))
        COUNT[0] += 1


def quiet_ray_casting():
    sys.path.insert(0, os.getcwd())
    from ssc_lmap.octomap_wrapper import OctomapWrapper
    released = OctomapWrapper.compute_visible_points

    def quiet(self, *args, **kwargs):
        kwargs["verbose"] = False
        return released(self, *args, **kwargs)

    OctomapWrapper.compute_visible_points = quiet


def main():
    record, script = sys.argv[1], sys.argv[2]
    sys.argv = sys.argv[2:]
    o3d.visualization.draw_geometries = no_window
    o3d.utility.random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if DUMP:
        os.makedirs(DUMP, exist_ok=True)
    if os.environ.get("EMPTY_VIEW_FIX") == "1":
        quiet_ray_casting()
    start = time.time()
    result = runpy.run_path(script, run_name="__main__")
    stats = dict(result.get("time_stats_dict", {}))
    stats["wall_s"] = time.time() - start
    stats["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 1e6
    with open(record, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=1)


if __name__ == "__main__":
    main()
