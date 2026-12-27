"""
Export helpers: orientation and placement for slicers / CAD.

Axis conventions
----------------
TRELLIS generates meshes Z-up, but postprocessing_utils.to_glb() rotates
them to Y-up for glTF (vertices @ [[1,0,0],[0,0,-1],[0,1,0]], i.e.
(x, y, z) -> (x, z, -y)). So the mesh we receive is Y-up.

- GLB stays Y-up: the glTF spec defines +Y as up.
- STL / OBJ / PLY are rotated back to Z-up, which is what slicers
  (Bambu, Prusa, Elegoo, Cura) and CAD tools such as Fusion expect.

Every export is also placed "on the build plate": centred in the two
horizontal axes with the lowest point at 0 on the up axis.

Units
-----
TRELLIS output has an arbitrary normalised size (about one unit). When a
target size is given, the mesh is scaled uniformly so the chosen
dimension (measured in the Z-up print frame) matches it:
- STL / OBJ / PLY are written in millimetres (slicer convention),
- GLB is written in metres (glTF spec), i.e. 100 mm -> 0.1 units.
A target size of 0 / blank keeps the raw TRELLIS size for every format.

Triangle count
--------------
An optional target triangle count decimates the STL/OBJ/PLY mesh with
quadric edge collapse (fast-simplification, via trimesh). Decimation
does not carry UVs, so decimated OBJ/PLY lose the texture. The GLB keeps
its texture and its TRELLIS 'Simplify' level and is not decimated.

Quad mesh (CAD quad OBJ)
------------------------
Optionally an extra model_quads.obj is written for Fusion 360 (T-spline /
solid conversion): the final print mesh (Z-up, mm, after decimation,
scaling and flattening) remeshed to an even, all-quad, watertight
manifold mesh of about the target quad count (200-100,000) with Instant
Meshes (pynanoinstantmeshes) plus clean-up, see cad_quads.py. Geometry
only.

Flatten base
------------
Optionally the bottom 'cut height' (mm) of the STL/OBJ/PLY mesh is sliced
off with trimesh slice_plane(cap=True), so the model stands on a flat,
capped face at Z = 0. It runs after Z-up, decimation and scaling, then the
mesh is rescaled to the exact target size (the effective cut differs from
the requested one by the same tiny factor) and put back on the plate. The
quad OBJ is remeshed from the flattened mesh; the GLB is not changed.
Capping needs shapely, rtree and mapbox-earcut. If capping fails, or
breaks a watertight mesh, the base is left as it was and Export info says
so. On a mesh that was not watertight to begin with, only closed outlines
in the cut plane can be capped, and Export info warns about that.
"""

import contextlib
import os
import sys
import tempfile
import time
from typing import List, Optional, Tuple

import numpy as np
import trimesh

# glTF Y-up -> Z-up: rotate +90 degrees about X, (x, y, z) -> (x, -z, y).
# This is the exact inverse of the rotation TRELLIS applies in to_glb().
Y_UP_TO_Z_UP = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)

PRINT_FORMATS = ("stl", "obj", "ply")

# Which dimension the target size applies to, as an index in the Z-up
# print frame (None = longest side).
SIZE_AXES = {"longest": None, "x": 0, "y": 1, "z": 2}
SIZE_AXIS_LABELS = {
    "longest": "Longest side",
    "x": "Width X",
    "y": "Depth Y",
    "z": "Height Z",
}


def scale_factor(
    extents_zup: np.ndarray, target_size_mm: Optional[float], size_axis: str = "longest"
) -> float:
    """Uniform factor that makes the chosen Z-up dimension target_size_mm.

    Returns 1.0 (keep raw size) when target_size_mm is 0, blank or None.
    """
    if target_size_mm is None or not np.isfinite(target_size_mm) or target_size_mm <= 0:
        return 1.0
    key = (size_axis or "longest").lower()
    if key not in SIZE_AXES:
        raise ValueError(
            f"Unknown size axis '{size_axis}'. Use one of: {', '.join(SIZE_AXES)}"
        )
    idx = SIZE_AXES[key]
    current = float(np.max(extents_zup) if idx is None else extents_zup[idx])
    if current <= 0:
        raise ValueError("Cannot scale: the mesh has zero size along that axis.")
    return float(target_size_mm) / current


def place_on_plate(mesh: trimesh.Trimesh, up_axis: int) -> trimesh.Trimesh:
    """Centre the mesh on the two horizontal axes and put its lowest point at 0."""
    lo, hi = mesh.bounds
    offset = -(lo + hi) / 2.0
    offset[up_axis] = -lo[up_axis]
    mesh.apply_translation(offset)
    return mesh


MIN_TARGET_FACES = 500
MAX_TARGET_FACES = 500_000


def check_target_faces(target_faces) -> int:
    """Return target_faces as an int; 0 means off, otherwise 500 to 500,000."""
    n = int(target_faces or 0)
    if n != 0 and not (MIN_TARGET_FACES <= n <= MAX_TARGET_FACES):
        raise ValueError(
            f"Target triangle count must be 0 (off) or between "
            f"{MIN_TARGET_FACES:,} and {MAX_TARGET_FACES:,}, got {n:,}."
        )
    return n


def decimate(mesh: trimesh.Trimesh, target_faces: Optional[int]) -> trimesh.Trimesh:
    """Quadric decimation to about target_faces triangles (geometry only).

    Returns the input unchanged when target_faces is 0/None or not lower
    than the current count.
    """
    if not target_faces or target_faces <= 0 or target_faces >= len(mesh.faces):
        return mesh
    # Weld vertices by position first: UV seams duplicate vertices, and
    # decimating an unwelded mesh would tear it open along every seam.
    geom = trimesh.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), process=False)
    geom.merge_vertices(merge_tex=True, merge_norm=True)
    try:
        out = geom.simplify_quadric_decimation(face_count=int(target_faces))
    except ImportError:
        # fast-simplification missing: fall back to Open3D (TRELLIS dependency).
        import open3d as o3d

        o3 = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(geom.vertices),
            o3d.utility.Vector3iVector(geom.faces),
        ).simplify_quadric_decimation(int(target_faces))
        out = trimesh.Trimesh(np.asarray(o3.vertices), np.asarray(o3.triangles))
    out.remove_unreferenced_vertices()
    out.fix_normals()
    return out


@contextlib.contextmanager
def _quiet_stdout():
    """Silence C/C++ progress output written straight to file descriptor 1."""
    try:
        sys.stdout.flush()
        saved = os.dup(1)
    except (OSError, ValueError):
        yield
        return
    try:
        with open(os.devnull, "w") as null:
            os.dup2(null.fileno(), 1)
            yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def quad_remesh(mesh: trimesh.Trimesh, target_quads: int) -> Tuple[np.ndarray, np.ndarray]:
    """Instant Meshes quad remesh to about target_quads quads.

    Returns (vertices (N,3), faces (M,4)). Instant Meshes extracts a mostly
    quad mesh and then subdivides every face once into pure quads (4x the
    face count), so it is asked for a quarter of the target.
    """
    import pynanoinstantmeshes as pim

    geom = trimesh.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), process=False)
    geom.merge_vertices(merge_tex=True, merge_norm=True)
    with _quiet_stdout():
        verts, faces = pim.remesh(
            np.ascontiguousarray(geom.vertices, dtype=np.float32),
            np.ascontiguousarray(geom.faces, dtype=np.uint32),
            vertex_count=-1,
            face_count=max(int(np.ceil(target_quads / 4.0)), 4),
            deterministic=True,
        )
    verts = np.asarray(verts, dtype=np.float64)
    # Remeshing moves the surface slightly: put it back on the plate.
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    verts -= [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
    return verts, np.asarray(faces, dtype=np.int64)


def write_quad_obj(path: str, verts: np.ndarray, faces: np.ndarray) -> Tuple[int, int]:
    """Write an OBJ with quad faces; collapsed quads become triangles.

    Returns (quad count, triangle count).
    """
    quads = tris = 0
    with open(path, "w", newline="\n") as f:
        f.write("# Quad remesh (Instant Meshes), Z-up\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            idx = []
            for i in face:  # drop repeated corners, keep order
                if not idx or (i != idx[-1] and i != idx[0]):
                    idx.append(int(i))
            if len(idx) < 3:
                continue
            quads += len(idx) == 4
            tris += len(idx) == 3
            f.write("f " + " ".join(str(i + 1) for i in idx) + "\n")
    return quads, tris


def _has_texture(mesh: trimesh.Trimesh) -> bool:
    visual = mesh.visual
    return isinstance(visual, trimesh.visual.TextureVisuals) and visual.uv is not None


DEFAULT_CUT_MM = 1.0


def flatten_base(mesh: trimesh.Trimesh, cut: float) -> Tuple[trimesh.Trimesh, str]:
    """Slice off the bottom `cut` (mesh units, Z-up) and cap the opening.

    Returns (mesh, note). On failure the input mesh is returned unchanged
    and the note starts with 'Flatten base skipped'. The result is geometry
    only (welded, no texture).
    """
    geom = trimesh.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), process=False)
    geom.merge_vertices(merge_tex=True, merge_norm=True)
    was_watertight = geom.is_watertight
    z_cut = geom.bounds[0][2] + float(cut)
    if not 0 < float(cut) < geom.extents[2]:
        return mesh, f"Flatten base skipped: cut height must be between 0 and the model height ({geom.extents[2]:.1f})."
    try:
        out = geom.slice_plane(plane_origin=[0, 0, z_cut], plane_normal=[0, 0, 1], cap=True)
    except Exception as e:  # missing shapely/rtree/mapbox-earcut, or a cap that cannot be triangulated
        return mesh, f"Flatten base skipped: could not cap the cut ({type(e).__name__}: {e})."
    if out is None or len(out.faces) == 0:
        return mesh, "Flatten base skipped: nothing left above the cut."
    out.remove_unreferenced_vertices()
    out.fix_normals()
    if was_watertight and not out.is_watertight:
        return mesh, "Flatten base skipped: the cap would have left holes in the base."
    if not was_watertight:
        return out, ("Flat base cut and capped where the outline is closed; the mesh was not watertight, "
                     "so check the base for holes in the slicer.")
    return out, "Flat base: cut and capped, watertight."


def gltf_mesh(raw: trimesh.Trimesh, factor_m: float = 1.0) -> trimesh.Trimesh:
    """Mesh for GLB: Y-up (glTF spec), scaled to metres, on the plate, texture kept."""
    mesh = raw.copy()
    if factor_m != 1.0:
        mesh.apply_scale(factor_m)
    return place_on_plate(mesh, up_axis=1)


def print_mesh(raw: trimesh.Trimesh, factor_mm: float = 1.0) -> trimesh.Trimesh:
    """Mesh for STL/OBJ/PLY: rotated to Z-up, scaled to mm and placed on the plate."""
    mesh = raw.copy()
    mesh.apply_transform(Y_UP_TO_Z_UP)
    if factor_mm != 1.0:
        mesh.apply_scale(factor_mm)
    return place_on_plate(mesh, up_axis=2)


def export_meshes(
    raw: trimesh.Trimesh,
    formats: List[str] = ("glb", "obj", "stl", "ply"),
    output_dir: Optional[str] = None,
    target_size_mm: Optional[float] = 0.0,
    size_axis: str = "longest",
    target_faces: Optional[int] = 0,
    quad_faces: Optional[int] = 0,
    flatten: bool = False,
    cut_mm: Optional[float] = DEFAULT_CUT_MM,
    stats: Optional[dict] = None,
    cad_options: Optional[dict] = None,
) -> Tuple[dict, str]:
    """Export the raw (Y-up) TRELLIS mesh.

    Returns ({format: path}, info text with final size and triangle counts).
    stats: optional dict that receives 'extents_mm' ([X, Y, Z] of the
    STL/OBJ/PLY mesh, Z-up) and 'scaled' (True when they are millimetres).
    """
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="mesh_")
    os.makedirs(output_dir, exist_ok=True)

    stages: dict = {}

    # Z-up print mesh, decimated first (if asked) so the target size is
    # exact for the mesh that is actually written.
    zmesh = print_mesh(raw)
    raw_preview_factor = scale_factor(zmesh.extents, target_size_mm, size_axis)
    raw_ext = [round(float(v) * (raw_preview_factor if raw_preview_factor != 1.0 else 1.0), 3) for v in zmesh.extents]
    stages["raw_trellis"] = {
        "status": "ok",
        "vertices": int(len(zmesh.vertices)),
        "faces": int(len(zmesh.faces)),
        "watertight": bool(zmesh.is_watertight),
        "bbox_mm": raw_ext,
    }
    co_all = dict(cad_options or {})
    sharp = float(co_all.get("sharpen") or 0.0)
    sharp_line = None
    if sharp > 0:
        # Hard-surface option: flatter panels, crisp creases (sharpen.py), for STL/OBJ/PLY
        # and the quads (the GLB keeps the textured TRELLIS mesh)
        from .sharpen import sharpen, report_line as sharp_report

        _t_sharp = time.perf_counter()
        zmesh, sinfo = sharpen(zmesh, sharp)
        _dt_sharp = round(time.perf_counter() - _t_sharp, 3)
        sharp_line = sharp_report(sinfo)
        _sh_ext = [round(float(v) * (raw_preview_factor if raw_preview_factor != 1.0 else 1.0), 3) for v in zmesh.extents]
        stages["sharpen"] = {
            "status": "ok",
            "strength": sinfo["strength"],
            "planes": sinfo["planes"],
            "moved_max": sinfo["moved_max"],
            "sharp_edges_before": sinfo["before"]["sharp_edges"],
            "sharp_edges_after": sinfo["after"]["sharp_edges"],
            "vertices": int(len(zmesh.vertices)),
            "faces": int(len(zmesh.faces)),
            "watertight": bool(zmesh.is_watertight),
            "bbox_mm": _sh_ext,
            "elapsed_s": _dt_sharp,
        }
        if stats is not None:
            stats["sharpen"] = {k: sinfo[k] for k in ("strength", "planes", "moved_max")}
            stats["sharpen"].update(sharp_edges_before=sinfo["before"]["sharp_edges"],
                                    sharp_edges_after=sinfo["after"]["sharp_edges"])
    else:
        stages["sharpen"] = {"status": "skipped"}
    zfull = zmesh
    target_faces = check_target_faces(target_faces)
    decimated = bool(target_faces) and 0 < int(target_faces) < len(zmesh.faces)
    if decimated:
        zmesh = decimate(zmesh, int(target_faces))
    factor = scale_factor(zmesh.extents, target_size_mm, size_axis)
    scaled = factor != 1.0
    if scaled:
        zmesh.apply_scale(factor)
    place_on_plate(zmesh, up_axis=2)

    flat_line = None
    flattened = False
    flat_cut = refit = None
    if flatten:
        if not scaled:
            flat_line = "Flatten base skipped: needs a target size in mm."
        else:
            cut = float(cut_mm if cut_mm is not None else DEFAULT_CUT_MM)
            flat, flat_line = flatten_base(zmesh, cut)
            if flat is not zmesh:
                # Keep the requested size exact for the mesh that is written.
                refit = scale_factor(flat.extents, target_size_mm, size_axis)
                flat_cut = cut
                flat.apply_scale(refit)
                zmesh = place_on_plate(flat, up_axis=2)
                flattened = True
                flat_line += f" Cut {cut * refit:.2f} mm."

    paths = {}
    glb = gltf_mesh(raw, factor_m=factor / 1000.0 if scaled else 1.0)
    if "glb" in formats:
        path = os.path.join(output_dir, "model.glb")
        glb.export(path)
        paths["glb"] = path

    for fmt in formats:
        if fmt in PRINT_FORMATS:
            path = os.path.join(output_dir, f"model.{fmt}")
            zmesh.export(path)
            paths[fmt] = path

    quad_line = None
    if quad_faces and int(quad_faces) > 0:
        # CAD quad OBJ for Fusion 360 (cad_quads: Instant Meshes + manifold / hole clean-up),
        # from the final print mesh, so it has the same mm size (Known scale) and flat base.
        from .cad_quads import cad_quad_mesh, report_line, write_obj
        from .cad_features import groups_preview

        co = dict(cad_options or {})
        qmesh = zmesh
        cad_src = raw.metadata.get("cad_source")
        if isinstance(cad_src, trimesh.Trimesh) and len(cad_src.faces) > len(raw.faces):
            # less simplified TRELLIS mesh (model.CAD_SIMPLIFY): more source detail for the
            # quads, moved, scaled and flattened like the print mesh
            qmesh = print_mesh(cad_src)
            if sharp > 0:
                qmesh, _ = sharpen(qmesh, sharp)
            if scaled:
                qmesh.apply_scale(factor)
            place_on_plate(qmesh, up_axis=2)
            if flattened:
                fq, _ = flatten_base(qmesh, flat_cut)
                if fq is not qmesh:
                    fq.apply_scale(refit)
                    qmesh = place_on_plate(fq, up_axis=2)
            if stats is not None:
                stats["cad_source_faces"] = int(len(cad_src.faces))
        elif decimated:
            # quads from the full-detail mesh (the triangle target is for STL/OBJ/PLY only),
            # moved, scaled and flattened exactly like the print mesh
            qmesh = zfull.copy()
            if scaled:
                qmesh.apply_scale(factor)
            place_on_plate(qmesh, up_axis=2)
            if flattened:
                fq, _ = flatten_base(qmesh, flat_cut)
                if fq is not qmesh:
                    fq.apply_scale(refit)
                    qmesh = place_on_plate(fq, up_axis=2)
        import contextlib

        from . import cad_features as _cf

        _t_quads = time.perf_counter()
        with _cf.flat_test(**_cf.HARD_SURFACE_FLAT_TEST) if sharp > 0 else contextlib.nullcontext():
            qv, qp, rep, qsrc = cad_quad_mesh(
                qmesh, int(quad_faces), align=co.get("align", True), feature_angle=co.get("feature_angle"),
                group_flat=co.get("group_flat", True), flat_angle=co.get("flat_angle"),
                adaptive=co.get("adaptive", True), return_source=True)
        _dt_quads = round(time.perf_counter() - _t_quads, 3)
        path = os.path.join(output_dir, "model_quads.obj")
        write_obj(path, qv, qp, header=f"{rep['quads']} quads, {rep['triangles']} triangles, "
                                       f"{'watertight' if rep['watertight'] else 'open'}; units: "
                                       f"{'mm' if scaled else 'raw'}", groups=rep.get("groups"))
        paths["quad_obj"] = path
        quad_line = report_line(rep, scaled) + " (no texture)"
        if isinstance(cad_src, trimesh.Trimesh) and qmesh is not zmesh and len(cad_src.faces) > len(raw.faces):
            quad_line += f"; made from a less simplified mesh ({len(cad_src.faces):,} triangles)"
        if rep.get("groups") is not None:
            gpath = os.path.join(output_dir, "model_quads_groups.glb")
            try:
                groups_preview(qv, qp, rep["groups"]).export(gpath)
                paths["quad_groups_glb"] = gpath
            except Exception as e:  # the preview is optional
                quad_line += f"\nRegions preview not written ({e})."
        nurbs = None
        nurbs_err = None
        step_rep = None
        step_err = None
        _t_nurbs = time.perf_counter()
        if co.get("nurbs"):
            from . import cad_nurbs, step_export

            npath = os.path.join(output_dir, "model_nurbs.3dm")
            spath = os.path.join(output_dir, "model.step")
            fitted_records = None
            try:
                if rep.get("groups") is None:
                    raise cad_nurbs.NurbsError("needs 'Group flat faces' (the faces come from the groups)")
                nurbs = cad_nurbs.export_3dm(npath, qv, qp, rep["groups"], qsrc,
                                             co.get("nurbs_tolerance", cad_nurbs.DEFAULT_TOLERANCE_MM),
                                             co.get("nurbs_spacing", cad_nurbs.DEFAULT_SPACING_MM),
                                             include_fitted=True)
                fitted_records = nurbs.pop("_fitted_records", None)
                paths["cad_3dm"] = npath
                quad_line += "\n" + cad_nurbs.report_line(nurbs)
            except Exception as e:
                nurbs_err = str(e)
                quad_line += f"\nNURBS .3dm not written: {e}"
            try:
                if rep.get("groups") is None:
                    raise ValueError("needs 'Group flat faces' (the faces come from the groups)")
                step_rep = step_export.export_nurbs_step(
                    spath, qv, qp, rep["groups"], qsrc,
                    co.get("nurbs_tolerance", cad_nurbs.DEFAULT_TOLERANCE_MM),
                    co.get("nurbs_spacing", cad_nurbs.DEFAULT_SPACING_MM),
                    fitted_records=fitted_records,
                    nurbs_report=nurbs,
                )
                paths["cad_step"] = spath
                quad_line += "\n" + step_export.step_report_line(step_rep)
            except Exception as e:
                step_err = str(e)
                quad_line += f"\nB-Rep .step not written: {e}"
        _dt_nurbs = round(time.perf_counter() - _t_nurbs, 3)

        feat = rep.get("features") or {}
        rinfo = feat.get("rebuild")
        if isinstance(rinfo, dict):
            if rinfo.get("rebuilt"):
                rb_status = "rebuilt"
            elif rinfo.get("error"):
                rb_status = "failed"
            else:
                rb_status = "skipped"
            stages["cad_rebuild"] = {
                "status": rb_status,
                "watertight": bool(qsrc.is_watertight) if isinstance(qsrc, trimesh.Trimesh) else None,
                "vertices": int(len(qsrc.vertices)) if isinstance(qsrc, trimesh.Trimesh) else None,
                "faces": int(len(qsrc.faces)) if isinstance(qsrc, trimesh.Trimesh) else None,
                **{k: v for k, v in rinfo.items() if isinstance(v, (bool, int, float, str, type(None)))},
            }
        else:
            stages["cad_rebuild"] = {"status": "skipped"}

        q_ext = [round(float(v), 3) for v in (qv.max(axis=0) - qv.min(axis=0))] if len(qv) else [0.0, 0.0, 0.0]
        stages["cad_quads"] = {
            "status": "ok",
            "vertices": int(len(qv)),
            "faces": int(rep["faces"]),
            "quads": int(rep["quads"]),
            "triangles": int(rep["triangles"]),
            "quad_ratio": float(rep["quad_ratio"]),
            "watertight": bool(rep["watertight"]),
            "bbox_mm": q_ext,
            "mode": feat.get("mode", "uniform"),
            "elapsed_s": _dt_quads,
        }

        if nurbs is not None:
            stages["cad_3dm"] = {
                "status": nurbs.get("status", "partial"),
                "note": nurbs.get("note", ""),
                "planes": int(nurbs["planes"]),
                "nurbs": int(nurbs["nurbs"]),
                "meshes": int(nurbs["meshes"]),
                "max_mm": round(float(nurbs["max"]), 4),
                "rms_mm": round(float(nurbs["rms"]), 4),
                "edge_gap_mm": round(float(nurbs["edge_gap"]), 4),
                "tolerance_mm": float(nurbs["tolerance"]),
                "within": bool(nurbs["within"]),
                "elapsed_s": _dt_nurbs,
            }
        elif co.get("nurbs"):
            stages["cad_3dm"] = {"status": "na", "note": nurbs_err or "NURBS .3dm not written", "elapsed_s": _dt_nurbs}
        else:
            stages["cad_3dm"] = {"status": "na", "note": "NURBS .3dm export disabled"}

        if step_rep is not None:
            stages["cad_step"] = {
                "status": step_rep.get("status", "partial"),
                "note": step_rep.get("note", ""),
                "planes": int(step_rep["planes"]),
                "nurbs": int(step_rep["nurbs"]),
                "fallback_groups": int(step_rep["fallback_groups"]),
                "fallback_faces": int(step_rep["fallback_faces"]),
                "total_faces": int(step_rep["total_faces"]),
                "max_mm": round(float(step_rep["max"]), 4),
                "rms_mm": round(float(step_rep["rms"]), 4),
                "edge_gap_mm": round(float(step_rep["edge_gap"]), 4),
                "tolerance_mm": float(step_rep["tolerance"]),
                "within": bool(step_rep["within"]),
                "bbox_mm": step_rep.get("bbox_mm"),
                "validation_passed": bool((step_rep.get("validation") or {}).get("passed", False)),
            }
        elif co.get("nurbs"):
            stages["cad_step"] = {"status": "na", "note": step_err or "B-Rep .step not written"}
        else:
            stages["cad_step"] = {"status": "na", "note": "B-Rep .step export disabled"}

        if stats is not None:
            st = {k: rep[k] for k in ("faces", "quads", "triangles", "quad_ratio", "watertight",
                                      "boundary_edges", "nonmanifold_edges", "degenerate", "target")}
            st.update({k: feat[k] for k in ("mode", "regions", "flat", "curved", "adaptive", "note") if k in feat})
            if nurbs is not None:
                st["nurbs"] = {k: nurbs[k] for k in ("status", "note", "planes", "nurbs", "meshes", "max", "rms",
                                                     "edge_gap", "tolerance", "within")}
            if step_rep is not None:
                st["step"] = {k: step_rep[k] for k in ("status", "note", "planes", "nurbs", "fallback_groups",
                                                       "fallback_faces", "total_faces", "max", "rms",
                                                       "edge_gap", "tolerance", "within", "bbox_mm")}
            stats["cad_quads"] = st

    if "cad_rebuild" not in stages:
        stages["cad_rebuild"] = {"status": "skipped"}
    if "cad_quads" not in stages:
        stages["cad_quads"] = {"status": "skipped"}
    if "cad_3dm" not in stages:
        stages["cad_3dm"] = {"status": "na", "note": "NURBS .3dm export disabled"}
    if "cad_step" not in stages:
        stages["cad_step"] = {"status": "na", "note": "B-Rep .step export disabled"}

    x, y, z = zmesh.extents
    if stats is not None:
        stats.update(extents_mm=[round(float(v), 3) for v in (x, y, z)], scaled=scaled, stages=stages)
    unit = "mm" if scaled else "raw units (not scaled)"
    lines = [
        f"Size (STL/OBJ/PLY): {x:.1f} x {y:.1f} x {z:.1f} {unit}  (X x Y x Z, Z-up)",
        f"Triangles: {len(zmesh.faces):,} (STL/OBJ/PLY"
        f"{', decimated' if decimated else ''}{', flattened' if flattened else ''}"
        f"{', no texture' if decimated or flattened else ''}), "
        f"{len(glb.faces):,} (GLB, {'textured' if _has_texture(glb) else 'no texture'})",
    ]
    if quad_line:
        lines.append(quad_line)
    if sharp_line:
        lines.append(sharp_line)
    if flat_line:
        lines.append(flat_line)
    if scaled:
        label = SIZE_AXIS_LABELS[(size_axis or "longest").lower()]
        lines.insert(1, f"Scaled so {label} = {float(target_size_mm):g} mm; GLB is in metres (Y-up).")
    return paths, "\n".join(lines)
