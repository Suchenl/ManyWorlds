"""Pack URDF visual meshes in link-local coordinates with explicit ownership.

Mesh files stay in the RoboTwin asset tree; only packed numpy arrays are written
under ``outputs/``. Loading original files needs trimesh/pycollada and is done
in the dump process, not in the nvdiffrast canary env.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml

from .mesh import PackedRobotMesh


def urdf_path_from_embodiment(embodiment_dir: str | Path) -> Path:
    d = Path(embodiment_dir)
    cfg = yaml.safe_load((d / "config.yml").read_text())
    return (d / cfg["urdf_path"]).resolve()


def pack_urdf_visuals(
    embodiment_dir: str | Path,
    *,
    max_faces_per_geom: int = 400,
    keep_links: set[str] | None = None,
) -> tuple[PackedRobotMesh, list[str]]:
    """Build a ``PackedRobotMesh`` whose vertices live in each visual link frame.

    CAD meshes are optionally decimated per visual so nvdiffrast stays tractable.
    Geometry stays in the original link frame; we do not copy mesh files into git.
    ``keep_links`` restricts packing to an explicit link-name set (e.g. arm subtree).
    """
    from unirobo.render.urdf_visuals import (
        apply_urdf_color,
        parse_urdf_visuals,
        strip_unit_scale,
    )
    import trimesh

    embodiment_dir = Path(embodiment_dir)
    urdf_path = urdf_path_from_embodiment(embodiment_dir)
    visuals = parse_urdf_visuals(urdf_path)
    vertices, faces, links, colors, names = [], [], [], [], []
    offset = 0
    for link_name, vis_list in visuals.items():
        if keep_links is not None and link_name not in keep_links:
            continue
        link_idx = len(names)
        got = False
        for mesh_path, local, scale, rgba in vis_list:
            S = np.diag([float(scale[0]), float(scale[1]), float(scale[2]), 1.0])
            try:
                loaded = trimesh.load(str(mesh_path), process=False, force="scene")
            except Exception as exc:  # noqa: BLE001
                print(f"[production_mesh] skip {link_name} {mesh_path.name}: {exc}")
                continue
            geoms = []
            if hasattr(loaded, "graph"):
                for node in loaded.graph.nodes_geometry:
                    T_node, gname = loaded.graph[node]
                    geom = loaded.geometry.get(gname)
                    if geom is None or len(getattr(geom, "vertices", [])) == 0:
                        continue
                    geom = geom.copy()
                    T_local = local @ S @ strip_unit_scale(np.asarray(T_node), geom.vertices)
                    geom.apply_transform(T_local)
                    apply_urdf_color(geom, mesh_path, rgba)
                    geoms.append((geom, rgba))
            else:
                geom = loaded.copy()
                geom.apply_transform(local @ S)
                apply_urdf_color(geom, mesh_path, rgba)
                geoms.append((geom, rgba))
            for geom, rgba_g in geoms:
                geom = _decimate(geom, max_faces_per_geom)
                v, f = _triangles(geom)
                if v.shape[0] == 0 or f.shape[0] == 0:
                    continue
                rgb = _vertex_rgb(geom, rgba_g, v.shape[0], link_idx)
                vertices.append(v)
                faces.append(f + offset)
                links.append(np.full((v.shape[0],), link_idx, dtype=np.int64))
                colors.append(rgb)
                offset += v.shape[0]
                got = True
        if got:
            names.append(link_name)
    if not vertices:
        raise RuntimeError(f"no visual triangles packed from {urdf_path}")
    mesh = PackedRobotMesh(
        vertices_local=torch.from_numpy(np.concatenate(vertices).astype(np.float32)),
        faces=torch.from_numpy(np.concatenate(faces).astype(np.int32)),
        vertex_link=torch.from_numpy(np.concatenate(links)),
        vertex_color=torch.from_numpy(np.concatenate(colors).astype(np.float32)),
    )
    return mesh, names


def save_packed_mesh(path: str | Path, mesh: PackedRobotMesh, link_names: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        vertices_local=mesh.vertices_local.detach().cpu().numpy(),
        faces=mesh.faces.detach().cpu().numpy(),
        vertex_link=mesh.vertex_link.detach().cpu().numpy(),
        vertex_color=mesh.vertex_color.detach().cpu().numpy(),
        link_names=np.asarray(link_names),
    )


def load_packed_mesh(path: str | Path) -> tuple[PackedRobotMesh, list[str]]:
    data = np.load(path, allow_pickle=False)
    mesh = PackedRobotMesh(
        vertices_local=torch.from_numpy(np.asarray(data["vertices_local"])),
        faces=torch.from_numpy(np.asarray(data["faces"]).astype(np.int32)),
        vertex_link=torch.from_numpy(np.asarray(data["vertex_link"]).astype(np.int64)),
        vertex_color=torch.from_numpy(np.asarray(data["vertex_color"])),
    )
    names = [str(x) for x in np.asarray(data["link_names"]).tolist()]
    return mesh, names


def _decimate(geom, max_faces: int):
    faces = getattr(geom, "faces", None)
    if faces is None or len(faces) <= max_faces or max_faces <= 0:
        return geom
    for method in (
        lambda g: g.simplify_quadric_decimation(face_count=int(max_faces)),
        lambda g: g.simplify_quadric_decimation(int(max_faces)),
    ):
        try:
            out = method(geom)
            if out is not None and len(getattr(out, "faces", [])) > 0:
                return out
        except Exception:  # noqa: BLE001
            continue
    f = np.asarray(geom.faces)
    step = int(np.ceil(len(f) / max_faces))
    geom = geom.copy()
    geom.update_faces(np.arange(0, len(f), step))
    geom.remove_unreferenced_vertices()
    return geom


def _triangles(geom) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(geom.vertices, dtype=np.float64)
    f = np.asarray(getattr(geom, "faces", []), dtype=np.int64)
    if f.ndim != 2 or f.shape[0] == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
    if f.shape[1] == 4:
        f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]], axis=0)
    elif f.shape[1] != 3:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
    return v, f.astype(np.int32)


def _vertex_rgb(geom, rgba, n_vert: int, link_index: int) -> np.ndarray:
    visual = getattr(geom, "visual", None)
    vc = getattr(visual, "vertex_colors", None)
    if vc is not None:
        arr = np.asarray(vc)
        if arr.ndim == 2 and arr.shape[0] == n_vert and arr.shape[1] >= 3:
            rgb = arr[:, :3].astype(np.float64)
            if rgb.max() > 1.001:
                rgb = rgb / 255.0
            return np.clip(rgb, 0.0, 1.0)
    if rgba is not None:
        c = np.clip(np.asarray(rgba, dtype=np.float64).reshape(-1)[:3], 0.0, 1.0)
        return np.repeat(c.reshape(1, 3), n_vert, axis=0)
    phase = float((link_index * 0.173) % 1.0)
    return np.repeat(
        np.array([[0.2 + 0.6 * phase, 0.35, 0.75 - 0.4 * phase]], dtype=np.float64),
        n_vert, axis=0,
    )
