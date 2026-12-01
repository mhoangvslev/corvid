"""Static Source props -> UO xmodels (`--uo-props`).

A Source `.mdl` (+ .vvd/.vtx, read by SourceIO exactly like the CoD2/4/WaW path in ModelConverter.py) becomes the three compiled UO files
`xmodel/<name>`, `xmodelparts/<name>`, `xmodelsurfs/<name>` through the repo's bpy-free writer (`uo_xmodel_write.py`, a copy of
mod_src/codblender/codblender/xmodel_write.py): one bone (`tag_origin`), LOD 0 only, one rigid surface per material, no collision.
Placed as `misc_model` entities (no targetname = renderer only, no collision, like the stock trees and furniture).

Limits (measured / assumed, all overridable in CONFIG):
* min_size: props whose largest bounding-box side (after scaling) is below this many units are skipped (bottles, books, pencils).
* max_models: distinct models kept, best first by instances x size (big architecture before small clutter). The engine's model table has 256 slots shared with the
  game: see DEFAULT_MAX_MODELS (measured, with a safety margin).
* max_instances: a hard cap on placed props, nearest-biggest first.
* a surface holds at most 32767 vertices (the file format's short); bigger materials are split.
"""
import hashlib
import os
from os.path import basename, splitext

import numpy as np
from glm import vec3

from . import uo_xmodel_write as W
from .Progress import Progress

# Model table budget (codtest case corvid_uo_model_budget, measured on a tdm server with no players): the engine has 256 G_ModelIndex slots shared with the game's own
# models; N distinct misc_model xmodels LOAD up to 142 and the server dies with "G_ModelIndex: overflow" at 146. Players, weapons and vehicles register more models at
# spawn, so the default keeps a safety margin of 32 slots.
MODEL_SLOTS_TOTAL = 256
MODEL_SLOTS_MEASURED_MAX = 142        # largest N that loaded (146 failed)
MODEL_SAFETY_MARGIN = 32
DEFAULT_MAX_MODELS = MODEL_SLOTS_MEASURED_MAX - MODEL_SAFETY_MARGIN   # 110
CONFIG = {"enabled": False, "min_size": 16.0, "max_models": DEFAULT_MAX_MODELS, "max_instances": 4000}


def modelName(path: str) -> str:
    """xmodel name of a Source model path: `cv_<sha1(path)[:8]>_<tail of the file name>` (<= 40 characters, unique per path)."""
    stem = splitext(basename(path.replace("\\", "/")))[0].lower().replace(" ", "_")
    tail = "".join(c if c.isalnum() or c == "_" else "_" for c in stem)[-24:]
    return f"cv_{hashlib.sha1(path.lower().encode()).hexdigest()[:8]}_{tail}"


def _materialNames(mdl, materialNames) -> list:
    """The corvid material name (newPath key of the loaded VMTs) of every material index of the mdl: same candidate rule as ModelConverter.convertModel."""
    from .Static import newPath
    out = []
    for m in mdl.materials:
        cands = [newPath(m.name)]
        for path in mdl.materials_paths:
            cands.append(newPath(f"{path}/{m.name}"))
            cands.append(newPath(f"{path}/{basename(m.name.replace(chr(92), '/'))}"))
        out.append(next((c for c in cands if c in materialNames), cands[0]))
    return out


def extractModel(data: dict, materialNames, scale=1.0):
    """{name, mats: [material key per mdl material index], surfaces: {mat index: (verts, tris)}, mins, maxs} of LOD 0, or None.
    verts = [(pos, normal, uv)] with Source's own v (top-down); tris index them in Source's (clockwise) order."""
    from SourceIO.library.models.mdl.v49.mdl_file import MdlV49
    from SourceIO.library.models.vtx import open_vtx
    from SourceIO.library.models.vvd import Vvd
    from SourceIO.library.utils import MemoryBuffer
    from .ModelConverter import get_slice, merge_meshes
    vtx_data = data.get("dx90.vtx") or data.get("vtx")
    if vtx_data is None or "vvd" not in data:
        return None
    mdl = MdlV49.from_buffer(MemoryBuffer(data["mdl"]))
    vtx = open_vtx(MemoryBuffer(vtx_data))
    vvd = Vvd.from_buffer(MemoryBuffer(data["vvd"]))
    all_vertices = vvd.lod_data[0]
    surfaces = {}
    lo = np.array([1e30] * 3)
    hi = np.array([-1e30] * 3)
    for mdl_part, vtx_part in zip(mdl.body_parts, vtx.body_parts):
        for model, vtx_model in zip(mdl_part.models, vtx_part.models):
            if model.vertex_count == 0:
                continue
            mv = get_slice(all_vertices, model.vertex_offset, model.vertex_count)
            vtx_vertices, indices, mat_idx = merge_meshes(model, vtx_model.model_lods[0])
            verts = mv[vtx_vertices]
            pos = np.asarray(verts["vertex"], dtype=np.float64) * scale
            nor = np.asarray(verts["normal"], dtype=np.float64)
            uv = np.asarray(verts["uv"], dtype=np.float64)
            indices = np.asarray(indices, dtype=np.int64)
            for t in range(0, len(indices) - 2, 3):
                a, b, c = indices[t], indices[t + 1], indices[t + 2]
                if a == b or b == c or a == c:
                    continue
                if np.allclose(pos[a], pos[b]) or np.allclose(pos[b], pos[c]) or np.allclose(pos[a], pos[c]):
                    continue
                s = surfaces.setdefault(int(mat_idx[t // 3]), {"map": {}, "verts": [], "tris": []})
                tri = []
                for k in (a, b, c):
                    key = (round(pos[k][0], 3), round(pos[k][1], 3), round(pos[k][2], 3), round(uv[k][0], 4), round(uv[k][1], 4))
                    if key not in s["map"]:
                        s["map"][key] = len(s["verts"])
                        s["verts"].append((tuple(pos[k]), tuple(nor[k]), tuple(uv[k])))
                    tri.append(s["map"][key])
                s["tris"].append(tuple(tri))
            lo = np.minimum(lo, pos.min(axis=0))
            hi = np.maximum(hi, pos.max(axis=0))
    if not surfaces:
        return None
    return {"name": data["name"], "mats": _materialNames(mdl, materialNames),
            "surfaces": {k: (v["verts"], v["tris"]) for k, v in surfaces.items()}, "mins": tuple(lo), "maxs": tuple(hi)}


def modelFiles(ex: dict, uoName: str, matName) -> dict:
    """{'xmodel/<name>': bytes, 'xmodelparts/<name>': ..., 'xmodelsurfs/<name>': ...} for an extractModel() result. matName(material key) -> the xmodel material string."""
    bones = [{"name": "tag_origin", "parent": -1, "matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], (0.0, 0.0, 0.0)]}]
    parts, mats = W.make_parts(bones)
    surfaces, materials = [], []
    for mi in sorted(ex["surfaces"]):
        verts, tris = ex["surfaces"][mi]
        # split a surface above 32767 vertices (rare): consecutive triangle ranges with their own vertex tables
        chunks, cur, cmap = [], [], {}
        for t in tris:
            if len(cmap) + 3 > 32000:
                chunks.append((cur, cmap))
                cur, cmap = [], {}
            for k in t:
                cmap.setdefault(k, len(cmap))
            cur.append(t)
        chunks.append((cur, cmap))
        for ctris, cmap in chunks:
            if not ctris:
                continue
            inv = sorted(cmap, key=cmap.get)
            sv = [{"pos": verts[k][0], "normal": verts[k][1] if any(verts[k][1]) else (0.0, 0.0, 1.0), "uv": (verts[k][2][0], 1.0 - verts[k][2][1]),
                   "weights": [(0, 1.0)]} for k in inv]
            # Source triangles are clockwise (the file's front); make_surface expects CCW and reverses them
            st = [(cmap[a], cmap[c], cmap[b]) for a, b, c in ctris]
            surf = W.make_surface(sv, st, mats, tile_mode=W.tile_mode_for([{"uv": (v["uv"][0], 1.0 - v["uv"][1])} for v in sv]), bone=0)
            surfaces.append(surf)
            materials.append(matName(ex["mats"][mi]) if mi < len(ex["mats"]) else "corvid/404.tga")
    lod = {"name": uoName, "dist": 0.0, "materials": materials, "surfaces": surfaces}
    return W.build_model_files(uoName, bones, [lod], coll_lod=-1, bounds=(ex["mins"], ex["maxs"]))


def convertAll(models, modelData, materialNames, instances: dict, scale, outDir, matName, progress: Progress = None) -> dict:
    """Convert every model that placed props use. instances = {lower model path: count}. Returns {model path: {"name", "extent", "status", "reason", "verts", "tris"}}.
    Kept models are written to <outDir>/uo/{xmodel,xmodelparts,xmodelsurfs}/."""
    from .Static import newPath
    progress = progress or Progress()
    cfg = CONFIG
    report, ready = {}, []
    wanted = [m for m in models if instances.get(m.lower(), 0) > 0]
    for i, m in enumerate(wanted):
        progress.current(i + 1, len(wanted))
        key = splitext(newPath(m))[0]
        entry = report[m] = {"name": modelName(m), "instances": instances.get(m.lower(), 0), "status": "skipped"}
        if key not in modelData:
            entry["reason"] = "MDL/VVD/VTX not found in the mounted Source content"
            continue
        try:
            ex = extractModel(modelData[key], materialNames, scale)
        except Exception as e:                                       # noqa: BLE001
            entry["reason"] = f"MDL read failed: {type(e).__name__}: {e}"
            continue
        if ex is None:
            entry["reason"] = "no geometry (or no .vtx/.vvd)"
            continue
        extent = float(max(h - l for l, h in zip(ex["mins"], ex["maxs"])))
        entry["extent"] = round(extent, 1)
        entry["tris"] = sum(len(t) for _, t in ex["surfaces"].values())
        if extent < cfg["min_size"]:
            entry["reason"] = f"smaller than min_size ({cfg['min_size']:g} units)"
            continue
        ready.append((entry["instances"] * extent, m, ex))
    ready.sort(key=lambda x: -x[0])
    used = set()                                       # material keys of the kept models: the other model skins are not shipped
    for rank, (score, m, ex) in enumerate(ready):
        entry = report[m]
        if rank >= cfg["max_models"]:
            entry["reason"] = f"over max_models ({cfg['max_models']}), least valuable (instances x size)"
            continue
        files = modelFiles(ex, entry["name"], matName)
        for rel, data in files.items():
            p = os.path.join(outDir, "uo", rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(data)
        entry["status"] = "converted"
        used.update(ex["mats"][mi] for mi in ex["surfaces"] if mi < len(ex["mats"]))
        entry["bytes"] = sum(len(d) for d in files.values())
    kept = sum(1 for v in report.values() if v["status"] == "converted")
    report_budget = {"slots_total": MODEL_SLOTS_TOTAL, "measured_max_loadable": MODEL_SLOTS_MEASURED_MAX, "safety_margin": MODEL_SAFETY_MARGIN,
                     "budget": cfg["max_models"], "models_used_by_map": kept, "distinct_models_wanted": len(wanted)}
    progress.log(f"UO model budget: {kept} models placed of {len(wanted)} wanted; budget {cfg['max_models']} (measured loadable {MODEL_SLOTS_MEASURED_MAX} of {MODEL_SLOTS_TOTAL} slots, margin {MODEL_SAFETY_MARGIN})")
    convertAll.budget = report_budget
    skins = os.path.join(outDir, "uo", "skins", "corvid")
    if os.path.isdir(skins):
        keep = {os.path.basename(matName(k)) for k in used} | {"404.tga"}
        for f in os.listdir(skins):
            if f not in keep:
                os.remove(os.path.join(skins, f))
    return report
