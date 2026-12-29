"""Synthetic scenes with known ground truth, in the folder layout of the authors' test_obj_100.

OUR data, not the authors': the fruit is decoded from the released DeepSDF model (blend of two
training codes), so its shape lies in the space the method searches. The branch is a cylinder that
ends at the fruit top, the leaf a curved sheet fixed to the branch. Seen by one ray-cast
pinhole camera (1280x720, f=900 px, about 0.8 m away, 22 deg from above, 1.5 mm range noise), with a wall behind.

usage: make_scenes.py <out_dir> <seed> [<seed> ...]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from ssc_lmap.HortiMapping.deepsdf.deep_sdf import config_decoder, load_latent_vectors  # noqa: E402
from ssc_lmap.HortiMapping.wild_completion.mesher import MeshExtractor  # noqa: E402
from ssc_lmap.pts_utils import get_largest_dbscan_component  # noqa: E402

MODEL = "ssc_lmap/HortiMapping/deepsdf/models/sweetpepper_32"
NAMES = ["branch", "leaf", "sweet pepper"]
COLORS = np.array([[0.4, 0.3, 0.1], [0.1, 0.6, 0.1], [0.8, 0.1, 0.1], [0.6, 0.6, 0.6]])
HIDDEN = [0.3, 0.5, 0.7]  # target hidden share of the fruit's camera-facing pixels
W, H, F = 1280, 720, 900.0
NOISE = 0.0015
CAM = np.array([0.0, 0.0, 0.75])
UP = np.array([0.0, 0.0, 1.0])


def camera(target):
    fwd = (target - CAM) / np.linalg.norm(target - CAM)
    right = np.cross(fwd, UP)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, np.cross(fwd, right), fwd], 1)
    pose[:3, 3] = CAM
    return pose


def leaf_mesh(attach, azimuth, length, width):
    turn = Rotation.from_rotvec(azimuth * UP).as_matrix()
    front, side = turn @ np.array([0.0, -1.0, 0.0]), turn @ np.array([1.0, 0.0, 0.0])
    p1 = attach + 0.10 * front
    p2 = attach + 0.07 * front - length * UP
    u = np.linspace(0, 1, 100)[:, None]
    mid = (1 - u) ** 2 * attach + 2 * u * (1 - u) * p1 + u ** 2 * p2
    half = np.maximum(0.006, 0.5 * width * np.sin(np.pi * np.clip((u - 0.15) / 0.85, 0, 1)) ** 0.7)
    v = np.linspace(-1, 1, 50)
    pts = mid[:, None] + (half * v)[..., None] * side - (2.0 * (half * v) ** 2)[..., None] * front
    idx = np.arange(5000).reshape(100, 50)
    a, b, c, d = (x.ravel() for x in (idx[:-1, :-1], idx[1:, :-1], idx[:-1, 1:], idx[1:, 1:]))
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(pts.reshape(-1, 3)),
                                     o3d.utility.Vector3iVector(faces))


def cast(meshes, pose):
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    for mesh in meshes:
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    k = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
    rays = scene.create_rays_pinhole(k, np.linalg.inv(pose), W, H)
    hit = scene.cast_rays(rays)
    return hit["t_hit"].numpy(), hit["geometry_ids"].numpy().astype(np.int64), rays.numpy()


def cloud(pts, labels):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pcd.colors = o3d.utility.Vector3dVector(COLORS[labels])
    return pcd


def make(seed, out, extractor, codes):
    rng = np.random.default_rng(seed)
    i, j = rng.choice(len(codes), 2, replace=False)
    mix = rng.uniform(0.2, 0.8)
    latent = mix * codes[i] + (1 - mix) * codes[j]
    fruit = extractor.complete_mesh(latent, np.eye(4), COLORS[2].tolist())
    scale = rng.uniform(0.9, 1.1)
    tilt, heading = np.radians(rng.uniform(5, 25)), rng.uniform(0, 2 * np.pi)
    rot = (Rotation.from_rotvec(tilt * np.array([np.cos(heading), np.sin(heading), 0]))
           * Rotation.from_rotvec(rng.uniform(0, 2 * np.pi) * UP)).as_matrix()
    center = np.array([rng.uniform(-0.1, 0.1), 0.75, 0.45])
    pose_gt = np.eye(4)
    pose_gt[:3, :3], pose_gt[:3, 3] = scale * rot, center
    fruit.transform(pose_gt)
    verts = np.asarray(fruit.vertices)
    top = verts[np.argsort((verts - center) @ rot[:, 2])[-10:]].mean(0)

    lean = np.radians(rng.uniform(0, 15))
    heading = rng.uniform(0, 2 * np.pi)
    axis = np.array([np.sin(lean) * np.cos(heading), np.sin(lean) * np.sin(heading), np.cos(lean)])
    radius, blen = rng.uniform(0.005, 0.008), 0.12
    branch = o3d.geometry.TriangleMesh.create_cylinder(radius, blen, 40, 40)
    branch.rotate(Rotation.align_vectors(axis[None], UP[None])[0].as_matrix(), (0, 0, 0))
    branch.translate(top + (blen / 2 + 0.003) * axis)
    attach = top + 0.03 * axis + np.array([0, -radius, 0])

    wall = o3d.geometry.TriangleMesh.create_box(3.0, 0.01, 3.0).translate([-1.5, 1.1, -1.0])
    pose = camera(center)
    length, width = rng.uniform(0.12, 0.15), rng.uniform(0.08, 0.10)
    sign = rng.choice([-1.0, 1.0])
    full = cast([fruit], pose)[1] == 0

    def hidden(azimuth):
        ids = cast([branch, leaf_mesh(attach, azimuth, length, width), fruit], pose)[1]
        return 1 - (ids[full] == 2).mean()

    target = HIDDEN[seed % 3]
    low, high = 0.0, np.radians(120)
    for _ in range(9):
        middle = (low + high) / 2
        if hidden(sign * middle) > target:
            low = middle
        else:
            high = middle
    noise = rng.normal(0, NOISE, (H, W))
    solid = o3d.t.geometry.RaycastingScene()
    solid.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(fruit))

    def clearance(azimuth):
        sheet = np.asarray(leaf_mesh(attach, azimuth, length, width).vertices, dtype=np.float32)
        return float(solid.compute_signed_distance(sheet).numpy().min())

    # leaf moved aside: first angle at which it neither touches nor hides the fruit
    angles = [sign * np.radians(a) for a in (140, 125, 110, 155, 170, -140, -125, -110, -155, -170)]
    aside = next(a for a in angles if clearance(a) > 0.005 and hidden(a) < 0.02)
    for name, azimuth in (("occluded", sign * low), ("clear", aside)):
        leaf = leaf_mesh(attach, azimuth, length, width)
        dist, ids, rays = cast([branch, leaf, fruit, wall], pose)
        world = rays[..., :3] + rays[..., 3:] * (dist + noise / np.linalg.norm(rays[..., 3:], axis=-1))[..., None]
        root = out / f"scene_{seed:02d}" / name
        (root / "segmented").mkdir(parents=True, exist_ok=True)
        (root / "raw").mkdir(exist_ok=True)
        for label, cls in enumerate(NAMES):
            pts = world[ids == label]
            o3d.io.write_point_cloud(str(root / "segmented" / f"{cls}_pcd.ply"), cloud(pts, np.full(len(pts), label)))
        near = (ids >= 0) & (ids < 4)
        rows, cols = np.nonzero(full)
        box = np.zeros_like(near)
        box[max(0, rows.min() - 150):rows.max() + 150, max(0, cols.min() - 150):cols.max() + 150] = True
        keep = near & box
        o3d.io.write_point_cloud(str(root / "segmented" / "cropped_scene_pcd.ply"), cloud(world[keep], ids[keep]))
        with open(root / "raw" / "extrinsic.json", "w", encoding="utf-8") as handle:
            json.dump({"cam2rob": pose.tolist()}, handle)
        # the authors' simulator needs observed leaf points within 16 mm of observed branch points
        blade = get_largest_dbscan_component(cloud(world[ids == 1], np.full(int((ids == 1).sum()), 1)), nn_radius=0.008,
                                             min_points=30, vis_pcd=False)
        joint = np.min(blade.compute_point_cloud_distance(cloud(world[ids == 0], np.full(int((ids == 0).sum()), 0))))
        info = {"seed": seed, "target_hidden": target, "hidden": float(1 - (ids[full] == 2).mean()),
                "scale": scale, "rotation": rot.tolist(), "center": center.tolist(),
                "tilt_deg": float(np.degrees(tilt)), "codes": [int(i), int(j)], "mix": mix,
                "latent_dist_to_init": float((latent - codes.mean(0)).norm()),
                "leaf_fruit_gap_m": clearance(azimuth), "leaf_azimuth_deg": float(np.degrees(azimuth)), "leaf_branch_gap_m": float(joint), "points": [int((ids == k).sum()) for k in range(3)],
                "extent_m": np.ptp(verts, axis=0).tolist()}
        with open(root / "truth.json", "w", encoding="utf-8") as handle:
            json.dump(info, handle, indent=1)
        o3d.io.write_triangle_mesh(str(root / "truth_fruit.ply"), fruit)
        o3d.io.write_triangle_mesh(str(root / "truth_leaf.ply"), leaf)
        print(name, json.dumps({k: v for k, v in info.items() if k not in ("rotation", "center")}))


def main():
    out = Path(sys.argv[1])
    decoder = config_decoder(MODEL).cuda().eval()
    codes = load_latent_vectors(MODEL, "latest").cuda()
    extractor = MeshExtractor(decoder, code_len=32, voxels_dim=128, cube_radius=0.08)
    with torch.no_grad():
        for seed in map(int, sys.argv[2:]):
            make(seed, out, extractor, codes)


if __name__ == "__main__":
    main()
