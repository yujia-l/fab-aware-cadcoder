"""Mesh-level FDM printability checks: checker v2 (proxy labels, calibrated on pilot prints).

All checks run after rescaling the mesh to a fixed physical size (longest side 50 mm), because
CadQuery/Text2CAD units are arbitrary and wall-thickness checks depend on scale.

v2 changes (from 8 pilot prints on a Bambu Lab X1 Carbon, PLA, 0.4 mm nozzle, no supports):
  * min wall 0.8 mm -> 0.45 mm (~one line width). A part with 0.73 mm walls printed fine; a part
    with 0.38 mm walls lost them (the slicer silently dropped them).
  * overhang judged by the width of each unsupported region, not by total area. A ring whose
    groove ceiling (74 mm^2 of flat overhang, ~1-2 mm wide) printed fine by bridging.
  * not watertight -> warning only: the slicer repaired such a part and it printed fine.
  * multi-body -> reported as `single_part`, not a printability failure. Two bodies resting on
    the bed printed fine (as two pieces). Bodies that would float above the bed still fail
    the no-support check.

Checks (printability)
  min_wall        fraction of sampled surface whose local thickness (ray cast along -normal)
                  is < min_wall_mm must be <= thin_frac_max
  fits            fits the build volume
  no_floating     (no-support only) in the chosen orientation every body touches the bed
  overhang        (no-support only) each connected region of faces pointing more than
                  `overhang_deg` below horizontal-facing (and not on the bed) must have a
                  characteristic width 2*area/perimeter <= overhang_width_max_mm
  slicer          optional, if a slicer CLI is configured: slicing must succeed
  The orientation is chosen among the 6 axis-aligned ones: fewest floating bodies, then
  smallest worst overhang width, then smallest overhang area.

  fab_ok_support   = min_wall & fits (& slicer)
  fab_ok_nosupport = fab_ok_support & no_floating & overhang
  single_part      = exactly one body (reported separately; a prompt-fidelity property)
"""
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, asdict

import numpy as np
import trimesh

CHECKER_VERSION = "v2"


@dataclass
class FabConfig:
    target_mm: float = 50.0          # longest bbox side after rescaling
    min_wall_mm: float = 0.45        # ~one extrusion line width for a 0.4 mm nozzle
    thin_frac_max: float = 0.05
    overhang_deg: float = 45.0       # faces steeper than this below horizontal count as overhang
    overhang_width_max_mm: float = 5.0
    bed_tol_mm: float = 0.1
    n_rays: int = 2000
    build_volume_mm: tuple = (256.0, 256.0, 256.0)  # Bambu Lab X1 Carbon
    slicer: str | None = None        # path to a slicer CLI, or None
    slicer_config: str | None = None
    seed: int = 0
    version: str = CHECKER_VERSION


def load_mesh(path):
    """Load an STL and drop degenerate/duplicate faces. OCC tessellation leaves zero-area
    triangles at sphere poles and seams, which otherwise make closed solids look open."""
    m = trimesh.load(path, force="mesh", process=False)
    m = trimesh.Trimesh(m.vertices, m.faces, process=True, validate=True)
    m.merge_vertices()
    return m


def rescale(mesh, target_mm):
    m = mesh.copy()
    ext = m.extents.max()
    m.apply_translation(-m.bounds[0])
    m.apply_scale(target_mm / max(ext, 1e-12))
    return m


def wall_thickness(mesh, n, seed):
    """Local thickness: distance from a surface point to the next surface hit along -normal."""
    pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=seed)
    nrm = mesh.face_normals[fidx]
    eps = 1e-4 * mesh.scale
    origins = pts - nrm * eps
    th = np.full(n, np.nan)
    for s in range(0, n, 200):  # batched: trimesh's pure-numpy ray test is memory-hungry
        o, d = origins[s:s + 200], -nrm[s:s + 200]
        locs, ray_idx, _ = mesh.ray.intersects_location(o, d, multiple_hits=False)
        if len(ray_idx):
            th[s + ray_idx] = np.linalg.norm(locs - o[ray_idx], axis=1) + eps
    return th


def _overhang_regions(mesh, mask):
    """Connected regions of masked faces -> list of (area, perimeter, width=2A/P)."""
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return []
    adj = mesh.face_adjacency
    keep = mask[adj[:, 0]] & mask[adj[:, 1]]
    comps = trimesh.graph.connected_components(adj[keep], nodes=idx, min_len=1)
    regions = []
    for comp in comps:
        comp = np.asarray(comp)
        area = float(mesh.area_faces[comp].sum())
        edges = np.sort(mesh.faces[comp][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        uniq, counts = np.unique(edges, axis=0, return_counts=True)
        boundary = uniq[counts == 1]
        perim = float(np.linalg.norm(mesh.vertices[boundary[:, 0]] - mesh.vertices[boundary[:, 1]], axis=1).sum())
        regions.append((area, perim, 2 * area / perim if perim > 0 else np.inf))
    return regions


def choose_orientation(mesh, bodies, cfg):
    """Evaluate the 6 axis-aligned orientations; return the best one's stats."""
    cos_t = np.cos(np.deg2rad(cfg.overhang_deg))
    best = None
    for axis in range(3):
        for sign in (-1, 1):
            down = np.zeros(3)
            down[axis] = sign
            ground = -(mesh.vertices @ down).max()          # height of the lowest vertex
            floating = sum(-(b.vertices @ down).max() - ground > cfg.bed_tol_mm for b in bodies)
            height = -(mesh.triangles_center @ down) - ground
            mask = (mesh.face_normals @ down > cos_t) & (height >= cfg.bed_tol_mm)
            regions = _overhang_regions(mesh, mask)
            worst = max((r[2] for r in regions), default=0.0)
            area = sum(r[0] for r in regions)
            key = (floating, worst > cfg.overhang_width_max_mm, worst, area)
            if best is None or key < best[0]:
                best = (key, dict(best_orientation_down=("-" if sign < 0 else "+") + "xyz"[axis],
                                  floating_bodies=int(floating), overhang_area_mm2=float(area),
                                  overhang_max_width_mm=float(worst), overhang_regions=len(regions)))
    return best[1]


def run_slicer(mesh, cfg, supports):
    with tempfile.TemporaryDirectory() as tmp:
        stl, gcode = os.path.join(tmp, "m.stl"), os.path.join(tmp, "m.gcode")
        mesh.export(stl)
        cmd = [cfg.slicer, "--export-gcode", "--output", gcode]
        if cfg.slicer_config:
            cmd += ["--load", cfg.slicer_config]
        cmd += ["--support-material"] if supports else []
        cmd += [stl]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            return r.returncode == 0 and os.path.exists(gcode), (r.stderr or "")[-300:]
        except Exception as e:  # noqa: BLE001
            return False, str(e)


def check_mesh(stl_path, cfg: FabConfig, n_solids=None):
    out = {"fab_error": None, "checker_version": cfg.version}
    reasons, warnings = [], []
    try:
        m = rescale(load_mesh(stl_path), cfg.target_mm)
        out["watertight"] = bool(m.is_volume)
        if not out["watertight"]:
            warnings.append("not_watertight")

        bodies = m.split(only_watertight=False)
        out["n_bodies"] = int(n_solids if n_solids is not None else len(bodies))
        out["single_part"] = out["n_bodies"] == 1
        out["single_body"] = out["single_part"]          # v1 name, kept for compatibility
        if not out["single_part"]:
            warnings.append("multi_body")

        out["fits_build_volume"] = bool(np.all(np.sort(m.extents) <= np.sort(cfg.build_volume_mm)))
        if not out["fits_build_volume"]:
            reasons.append("too_large")

        th = wall_thickness(m, cfg.n_rays, cfg.seed)
        valid = ~np.isnan(th)
        out["wall_p05_mm"] = float(np.percentile(th[valid], 5)) if valid.any() else float("nan")
        out["thin_frac"] = float((th[valid] < cfg.min_wall_mm).mean()) if valid.any() else float("nan")
        out["thin_frac_v1_0p8mm"] = float((th[valid] < 0.8).mean()) if valid.any() else float("nan")
        out["min_wall"] = bool(valid.any() and out["thin_frac"] <= cfg.thin_frac_max)
        if not out["min_wall"]:
            reasons.append("thin_wall")

        o = choose_orientation(m, bodies, cfg)
        out.update(o)
        out["overhang_frac"] = o["overhang_area_mm2"] / float(m.area)
        out["no_floating"] = o["floating_bodies"] == 0
        out["overhang"] = o["overhang_max_width_mm"] <= cfg.overhang_width_max_mm
        if not out["no_floating"]:
            reasons.append("floating_body")
        if not out["overhang"]:
            reasons.append("overhang")

        slicer_ok = True
        if cfg.slicer:
            slicer_ok, msg = run_slicer(m, cfg, supports=True)
            out["slicer_ok"] = slicer_ok
            if not slicer_ok:
                reasons.append("slicer_fail")
                out["slicer_msg"] = msg

        out["fab_ok_support"] = bool(out["min_wall"] and out["fits_build_volume"] and slicer_ok)
        out["fab_ok_nosupport"] = bool(out["fab_ok_support"] and out["no_floating"] and out["overhang"])
    except Exception as e:  # noqa: BLE001
        out.update(fab_error=f"{type(e).__name__}: {e}"[:300], fab_ok_support=False, fab_ok_nosupport=False)
        reasons.append("fab_check_error")
    # fab_reasons lists only printability failures; overhang/floating only matter without supports
    out["fab_reasons"] = ";".join(reasons)
    out["fab_warnings"] = ";".join(warnings)
    return out


def config_dict(cfg):
    return asdict(cfg)


def find_slicer():
    for name in ("prusa-slicer", "PrusaSlicer", "prusaslicer"):
        p = shutil.which(name)
        if p:
            return p
    return None
