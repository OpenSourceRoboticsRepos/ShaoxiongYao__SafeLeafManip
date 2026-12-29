"""Score the outputs of the two released scripts against the synthetic ground truth.

usage: score.py <out_dir>     writes completion.csv, actions.csv, summary.json there
The definitions are ours (the paper gives no formulas): Chamfer = mean of the two mean nearest
distances between 20000 surface samples; centre = centre of volume; angle = between the fruit's
canonical z axes; volume error = absolute difference. Criterion: docker/criterion.txt
"""
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.ndimage import grey_erosion
from scipy.spatial import cKDTree

W, H, F = 640, 360, 450.0  # half the resolution of the synthetic camera
STEPS = np.linspace(0.0, 0.08, 4)


def solid(mesh):
    out = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles))
    if not out.is_watertight:
        out.fill_holes()
    return out.center_mass, abs(out.volume)


def compare(est, est_rot, truth, true_rot):
    a, b = (np.asarray(m.sample_points_uniformly(20000).points) for m in (est, truth))
    chamfer = 0.5 * (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean())
    (ca, va), (cb, vb) = solid(est), solid(truth)
    cos = np.clip(est_rot[:, 2] @ true_rot[:, 2], -1, 1)
    return {"chamfer_cm": 100 * chamfer, "volume_err_cm3": 1e6 * abs(va - vb),
            "center_err_cm": 100 * np.linalg.norm(ca - cb), "angle_deg": np.degrees(np.arccos(cos)),
            "true_volume_cm3": 1e6 * vb}


def completion(root):
    info = json.loads((root / "truth.json").read_text())
    true_rot = np.array(info["rotation"])
    row = {"scene": info["seed"], "condition": root.name, "target_hidden": info["target_hidden"],
           "hidden": info["hidden"], "ok": 0}
    mesh_file = root / "completed" / "completed_fruit_mesh.ply"
    times = root / "time_completion.json"
    if not (mesh_file.exists() and times.exists() and (root / "completed" / "completed_fruit_latent.pth").exists()):
        return row
    truth = o3d.io.read_triangle_mesh(str(root / "truth_fruit.ply"))
    est = o3d.io.read_triangle_mesh(str(mesh_file))
    pose = json.loads((root / "completed" / "completed_fruit_sim3_params.json").read_text())
    rot, shift = np.array(pose["rotation"]), np.array(pose["translation"])
    row.update(compare(est, rot, truth, true_rot), ok=1)
    # The loss maps world points to the model frame with R, the saved mesh is mapped back with R as
    # well instead of its inverse. Same fit, mesh placed with the inverse (our variant, not theirs):
    turned = o3d.geometry.TriangleMesh(est)
    turn = np.eye(4)
    turn[:3, :3] = rot.T @ rot.T
    turned.translate(-shift).transform(turn).translate(shift)
    row.update({"inv_" + k: v for k, v in compare(turned, rot.T, truth, true_rot).items() if "true" not in k})
    row["est_tilt_deg"] = float(np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1))))
    row["true_tilt_deg"] = info["tilt_deg"]
    row["scale"] = float(np.ravel(pose["scale"])[0])
    row.update({k: v for k, v in json.loads(times.read_text()).items()})
    return row


def project(pts, pose):
    cam = (pts - pose[:3, 3]) @ pose[:3, :3]
    cam = cam[cam[:, 2] > 0.05]
    col = np.round(F * cam[:, 0] / cam[:, 2] + W / 2).astype(int)
    row = np.round(F * cam[:, 1] / cam[:, 2] + H / 2).astype(int)
    good = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    depth = np.full((H, W), np.inf)
    np.minimum.at(depth, (row[good], col[good]), cam[good, 2])
    return depth


def actions(root):
    text = (root / "action.log").read_text()
    if not ((root / "sim_out" / "final_energy.json").exists() and (root / "time_action.json").exists()):
        return [], {}
    energy, count, last = [], [], None
    for line in text.splitlines():
        found = re.match(r"energy_initial: \S+ energy_after: (\S+)", line)
        if found:
            last = float(found.group(1))
        found = re.match(r"ray casting number visible points: (\d+)", line)
        if found:
            energy.append(last)
            count.append(int(found.group(1)))
    pose = np.array(json.loads((root / "raw" / "extrinsic.json").read_text())["cam2rob"])
    truth = o3d.io.read_triangle_mesh(str(root / "truth_fruit.ply"))
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(truth))
    k = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
    fruit = scene.cast_rays(scene.create_rays_pinhole(k, np.linalg.inv(pose), W, H))["t_hit"].numpy()
    seen = np.isfinite(fruit)
    rows = []
    for n, (e, c) in enumerate(zip(energy, count)):
        cover = grey_erosion(project(np.load(root / "leaf_sim" / f"{n:04d}.npy"), pose), size=(5, 5))
        visible = float((cover[seen] > fruit[seen] - 0.003).mean())
        rows.append({"scene": root.parent.name, "grasp": n // 24, "move": n // 4 % 6, "step": n % 4,
                     "distance_m": STEPS[n % 4], "energy": e, "predicted_voxels": c, "true_visible": visible})
    saved = json.loads((root / "sim_out" / "final_energy.json").read_text())
    log_final = [r["energy"] for r in rows if r["step"] == 3]
    e_all, n_all = np.array(energy), np.array(count, float)
    moved = np.array([r["step"] > 0 for r in rows])
    gain = n_all - n_all[0]
    score = np.where(moved, gain / max(gain.max(), 1) - e_all / max(e_all.max(), 1e-12), -np.inf)
    best, vis = int(score.argmax()), np.array([r["true_visible"] for r in rows])
    seq = e_all.reshape(-1, 4)
    rising = (np.diff(seq, axis=1) >= -0.01 * np.maximum(seq[:, 1:], seq[:, :-1])).all(1)
    info = {"scene": root.parent.name, "grasps": len(rows) // 24, "actions": len(rows),
            "json_matches_log": bool(np.allclose(sorted(saved.values()), sorted(log_final), rtol=0.02)),
            "rest_voxels": int(n_all[0]), "best_voxels": int(n_all[best]), "rest_visible": float(vis[0]),
            "best_visible": float(vis[best]), "mean_visible_moved": float(vis[moved].mean()),
            "max_visible": float(vis.max()), "best_energy": float(e_all[best]), "best_action": rows[best],
            "median_energy_by_step": np.median(seq, 0).tolist(), "rising": int(rising.sum()), "sequences": len(seq),
            **json.loads((root / "time_action.json").read_text())}
    return rows, info


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        table = csv.DictWriter(handle, keys)
        table.writeheader()
        table.writerows(rows)


def main():
    out = Path(sys.argv[1])
    o3d.utility.random.seed(1)
    roots = sorted(p.parent for p in out.glob("scene_*/*/truth.json"))
    rows = [completion(r) for r in roots]
    write(out / "completion.csv", rows)
    summary = {}
    metrics = ["chamfer_cm", "volume_err_cm3", "center_err_cm", "angle_deg"]
    for cond in ("occluded", "clear"):
        good = [r for r in rows if r["condition"] == cond and r["ok"]]
        summary[cond] = {"n": len(good)}
        for m in metrics + ["inv_" + x for x in metrics] + ["fit_time", "branch_completion_time", "wall_s"]:
            summary[cond][m] = float(np.nanmean([r[m] for r in good])) if good else None
        for level in (0.3, 0.5, 0.7):
            part = [r["chamfer_cm"] for r in good if r["target_hidden"] == level]
            summary[cond][f"chamfer_cm_level_{level}"] = float(np.mean(part)) if part else None
    table = {(r["scene"], r["condition"]): r for r in rows if r["ok"]}
    pairs = [(table[s, "occluded"], table[s, "clear"]) for s in sorted({r["scene"] for r in rows})
             if (s, "occluded") in table and (s, "clear") in table]
    summary["pairs"] = len(pairs)
    summary["clear_better"] = int(sum(b["chamfer_cm"] < a["chamfer_cm"] for a, b in pairs))
    every, infos = [], []
    for log in sorted(out.glob("scene_*/occluded/action.log")):
        part, info = actions(log.parent)
        every += part
        infos.append(info)
    if every:
        write(out / "actions.csv", every)
    summary["actions"] = infos
    done = [i for i in infos if i]
    occ, clear = summary["occluded"], summary["clear"]
    checks = {"C1": sum(r["ok"] for r in rows) >= 22 / 24 * len(rows) and len(done) >= 5 / 6 * len(infos) and bool(done),
              "C2": bool(pairs) and occ["chamfer_cm"] >= 1.2 * clear["chamfer_cm"]
              and summary["clear_better"] >= 8 / 12 * len(pairs) and clear["center_err_cm"] < occ["center_err_cm"],
              "C3": bool(done) and sum(i["best_visible"] - i["rest_visible"] >= 0.10 for i in done) >= 5 / 6 * len(infos),
              "C4": bool(done) and sum(i["rising"] for i in done) >= 0.95 * sum(i["sequences"] for i in done)}
    summary["checks"] = {k: bool(v) for k, v in checks.items()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    print("[demo] synthetic scenes, NOT the paper's data:", len(rows), "completions,", len(done), "action simulations")
    if len(rows) < 24:
        print("[demo] trends are only judged in mode full; here RESULT means: the scripts ran to the end (C1)")
        print("[demo] RESULT:", "PASS" if checks["C1"] else "FAIL")
    else:
        print("[demo] RESULT:", "PASS" if all(checks.values()) else "FAIL", summary["checks"])


if __name__ == "__main__":
    main()
