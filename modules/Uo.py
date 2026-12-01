"""Call of Duty 1 / United Offensive (UO) output target.

UO is the id Tech 3 engine: maps are compiled with q3map from a `.map` of plain brush planes and `patchDef5` curves, materials are
`textures/...` images (TGA) plus optional `.shader` scripts (surface parms, alpha test, water), skies are `skyParms env/<name>` cubemaps
and models are xmodel files (not converted here). Everything the generic exporter needs for that target lives in this module:

* texture / tool-texture names           -> uoTexture()
* image conversion (power-of-two TGA)    -> convertImagesUo()
* shader script                          -> createMaterialShaders()
* sky box                                -> exportSkyboxUo()
* spawn / light / intermission entities  -> convertSpawnerUo(), convertLightUo(), intermissionEntities()
* map script                             -> gscText()

Layout written under `<out>/uo/` (zip it as a pk3, or copy it into `<install>/uo/`):
    textures/corvid/<material>.tga   scripts/corvid_<map>.shader   env/<map>_<face>.tga   maps/mp/<map>.gsc
and the source map goes to `<out>/map_source/<map>.map` (q3map: `q3map -game uo -v <map>.map`).
"""
import os
from math import log2
from os.path import basename, splitext
import numpy as np
from PIL import Image
from glm import vec2, vec3
from .Static import newPath, VecFromStr, Vec2Str, fixVmt
from .Progress import Progress

UO_TEXTURE_PREFIX = "corvid"
MAX_QPATH = 64            # the renderer's limit on a name INCLUDING its extension; we stay below it (63) so the NUL fits
MAX_MATERIAL_NAME = MAX_QPATH - 1 - len("textures/corvid/") - len(".tga")   # 43
MAX_TEX = 1024            # larger Source textures are halved down to this
SHADER_FILE = "corvid_{map}.shader"

# tool textures of the generic converter (CoD2 names) -> the stock UO shaders (scripts/common.shader)
TOOL_TEXTURES = {
    "caulk": "common/caulk",
    "clip": "common/clip",
    "clip_missile": "common/clipmissile",
    "clip_water": "common/water",
    "ladder": "common/ladder",
    "portal_nodraw": "common/portalnodraw",
    "hint": "common/hint",
    "skip": "common/skip",
    "trigger": "common/trigger",
    "shadowcaster": "common/caulk",
    "sun_volume": "common/caulk",
}

# CoD2 surface names -> `surfaceparm` words that exist in UO's stock shaders
UO_SURFACEPARMS = {
    "metal": "metal", "wood": "wood", "dirt": "dirt", "grass": "grass", "snow": "snow", "glass": "glass", "ice": "ice",
    "concrete": "concrete", "brick": "brick", "rock": "rock", "gravel": "gravel", "carpet": "carpet", "paper": "paper",
    "plaster": "plaster", "foliage": "foliage", "cloth": "cloth", "sand": "sand",
    "asphalt": "concrete", "bark": "wood", "mud": "dirt", "ceramic": "concrete",
}

DEFAULT_SKY = "skies/foy"   # stock UO sky shader used when the Source map has no convertible 2d sky


def uoName(name: str) -> str:
    """The material name as written everywhere (map face, shader, TGA file): names longer than MAX_MATERIAL_NAME become <sha1 of the full name, 8 hex>_<tail>,
    so they stay unique and readable and `textures/corvid/<name>.tga` is at most 63 characters."""
    if len(name) <= MAX_MATERIAL_NAME:
        return name
    import hashlib
    return hashlib.sha1(name.encode()).hexdigest()[:8] + "_" + name[-(MAX_MATERIAL_NAME - 9):]


def uoTexture(texture: str) -> str:
    """Texture name as q3map wants it in a brush face / patch: tool textures map to common/*, converted materials to corvid/<name>,
    stock UO shaders (anything with a '/') stay as they are."""
    if texture in TOOL_TEXTURES:
        return TOOL_TEXTURES[texture]
    if "/" in texture:
        return texture
    return f"{UO_TEXTURE_PREFIX}/{uoName(texture)}"


def pow2(n: float, cap: int = MAX_TEX) -> int:
    n = max(4, int(n))
    return min(cap, 1 << int(round(log2(n))))


def uoSizes(matSizes: dict) -> dict:
    """Size of the image q3map will see for each material (power of two, <= MAX_TEX): the texel unit of the face texdef."""
    return {k: vec2(pow2(v.x), pow2(v.y)) for k, v in matSizes.items()}


# ---------------------------------------------------------------- images

def _save_tga(img: Image.Image, dest: str, alpha: bool):
    w, h = img.size
    nw, nh = pow2(w), pow2(h)
    if (nw, nh) != (w, h):
        img = img.resize((nw, nh), Image.LANCZOS)
    (img.convert("RGBA") if alpha else img.convert("RGB")).save(dest)


def write404(dest: str):
    img = Image.new("RGB", (64, 64), (255, 0, 255))
    px = img.load()
    for y in range(64):
        for x in range(64):
            if ((y // 8) & 1) ^ ((x // 8) & 1):
                px[x, y] = (0, 255, 0)
    img.save(dest)


def writeWaterImage(dest: str, mat: dict, size: int = 128):
    """Tinted, softly rippled 128x128 water texture (tiles: sin waves with whole periods)."""
    from .AssetExporter import _parseSourceColor
    base = vec3(0.25, 0.40, 0.45)
    for k in ("$fogcolor", "$refracttint"):
        if k in mat:
            try:
                c = _parseSourceColor(mat[k])
                if c.x + c.y + c.z > 0.15:
                    base = c
                    break
            except Exception:
                pass
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    ripple = 0.5 + 0.25 * np.sin(2 * np.pi * (x * 3 + y * 2)) + 0.25 * np.sin(2 * np.pi * (x * 5 - y * 7))
    rgb = np.stack([np.clip(base[i] * (0.75 + 0.5 * ripple), 0, 1) for i in range(3)], axis=-1)
    Image.fromarray((rgb * 255).astype(np.uint8), "RGB").save(dest)


def convertImagesUo(matData: dict, vmts: dict, outDir: str, overlayTextures=None, progress: Progress = None, vmtCache=None, origNames=None) -> dict:
    """One TGA per material: `<outDir>/<material>.tga` (the material name is the shader / image name used in the map).
    Returns {material: (has_alpha, found)}."""
    from .AssetConverter import convertImage
    from .AssetExporter import textureKey
    if progress is None:
        progress = Progress()
    os.makedirs(outDir, exist_ok=True)
    write404(f"{outDir}/404.tga")
    vtfData = matData["vtfData"]
    alphaMaps = set(matData["colorMapsAlpha"])
    out = {}
    report = {}                       # material -> {"vmt": path, "status": "resolved" | "checker", "reason": ..., "shader": ..., "basetexture": ...}
    vmtCache = vmtCache or {}
    origNames = origNames or {}
    total = len(vmts)
    for i, (name, vmt) in enumerate(vmts.items()):
        progress.current(i + 1, total)
        try:
            shader = list(vmt)[0]
            mat = vmt[shader]
            if not isinstance(mat, dict):
                raise ValueError("shader block is not a dict")
        except Exception:
            report[name] = {"vmt": f"materials/{origNames.get(name, name)}.vmt", "status": "checker", "reason": "VMT could not be parsed"}
            continue
        orig = origNames.get(name, name)
        entry = {"vmt": f"materials/{orig}.vmt", "shader": shader, "basetexture": mat.get("$basetexture", "")}
        report[name] = entry
        key = textureKey(mat["$basetexture"]) if "$basetexture" in mat else None
        data = vtfData.get(key) if key else None
        dest = f"{outDir}/{uoName(name)}.tga"
        isWaterMat = shader == "water" or "%compilewater" in mat or "%compileslime" in mat
        if data is None and isWaterMat:
            # a Source water material has no colour texture (the water shader draws it): make a tinted ripple image from $fogcolor / $refracttint
            writeWaterImage(dest, mat)
            out[name] = (True, True)
            entry["status"] = "resolved"
            entry["reason"] = "generated water image (Source water has no $basetexture)"
            continue
        if data is None:
            write404(dest)
            out[name] = (False, False)
            entry["status"] = "checker"
            if name not in vmtCache:
                entry["reason"] = "VMT not found in the mounted VPKs / directories"
            elif key is None:
                entry["reason"] = f"no $basetexture (shader {shader})"
            else:
                entry["reason"] = f"VTF not found: materials/{mat['$basetexture'].strip()}.vtf"
            continue
        hasAlpha = key in alphaMaps
        tmp = dest + ".png"
        try:
            convertImage(data, tmp, "rgba" if hasAlpha else "rgb")
            with Image.open(tmp) as im:
                im.load()
                _save_tga(im, dest, hasAlpha)
        except Exception as e:                                     # noqa: BLE001  an unsupported VTF format must not stop the conversion
            write404(dest)
            out[name] = (False, False)
            entry["status"] = "checker"
            entry["reason"] = f"VTF conversion failed: {type(e).__name__}: {e}"
            continue
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        out[name] = (hasAlpha, True)
        entry["status"] = "resolved"
        entry["reason"] = ""
    out["__report__"] = report
    return out


def writeMaterialReport(report: dict, path: str):
    """material_report.txt / .json next to the map: which materials resolved and, for the checkers, why."""
    import json
    bad = {k: v for k, v in report.items() if v.get("status") != "resolved"}
    reasons = {}
    for v in bad.values():
        r = v.get("reason", "?").split(":")[0]
        r = r if not r.startswith("VTF not found") else "VTF not found"
        reasons[r] = reasons.get(r, 0) + 1
    lines = [f"materials: {len(report)}, resolved: {len(report) - len(bad)}, checker (missing image): {len(bad)}", "by reason: " + json.dumps(reasons), ""]
    for k, v in sorted(bad.items(), key=lambda kv: kv[1].get("reason", "")):
        lines.append(f"CHECKER  {v['vmt']}  [{v.get('shader', '?')}]  {v.get('reason', '')}")
    for k, v in sorted(report.items()):
        if v.get("status") == "resolved":
            lines.append(f"ok       {v['vmt']}  [{v.get('shader', '?')}]  <- {v.get('basetexture', '')}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)


# ---------------------------------------------------------------- shaders

def createMaterialShaders(vmts: dict, images: dict, waterMats=(), overlayMats=None) -> str:
    """The .shader script for the materials that need one (surface parms, alpha test, translucency, water, decals).
    Plain opaque materials get none: q3map / the engine use `textures/corvid/<name>.tga` with the default lightmapped shader."""
    from .AssetExporter import surfaceType
    overlayMats = overlayMats or set()
    out = []
    for name, vmt in vmts.items():
        try:
            shader = list(vmt)[0]
            mat = vmt[shader]
            if not isinstance(mat, dict):
                raise ValueError("shader block is not a dict")
        except Exception:
            continue
        parms = []
        if "$surfaceprop" in mat:
            surf = surfaceType(mat["$surfaceprop"].strip(), "CoD2")["surface"]
            if surf in UO_SURFACEPARMS:
                parms.append(UO_SURFACEPARMS[surf])
        isWater = name in waterMats or shader == "water" or "%compilewater" in mat or "%compileslime" in mat
        alphaTest = ("$alphatest" in mat) and not isWater
        translucent = ("$translucent" in mat or "$alpha" in mat) and not alphaTest and not isWater
        decal = name in overlayMats
        if not (parms or isWater or alphaTest or translucent or decal):
            continue
        uname = uoName(name)
        tex = f"textures/{UO_TEXTURE_PREFIX}/{uname}.tga"
        lines = [f"textures/{UO_TEXTURE_PREFIX}/{uname}", "{", f"\tqer_editorimage {tex}"]
        for p in parms:
            lines.append(f"\tsurfaceparm {p}")
        if isWater:
            lines += ["\tsurfaceparm trans", "\tsurfaceparm nonsolid", "\tsurfaceparm water", "\tsurfaceparm nolightmap", "\tsurfaceparm noshadow",
                      "\tsort water", "\t{", f"\t\tmap {tex}", "\t\tblendFunc blend", "\t\talphaGen const 0.6", "\t\trgbGen identity",
                      "\t\ttcMod scroll 0.02 0.01", "\t}"]
        elif alphaTest:
            lines += ["\tsurfaceparm nomarks", "\t{", f"\t\tmap {tex}", "\t\talphaFunc GE128", "\t\tdepthWrite", "\t\trgbGen identity",
                      "\tnextbundle", "\t\tmap $lightmap", "\t}"]
        elif translucent or decal:
            lines += ["\tsurfaceparm nomarks", "\tpolygonOffset" if decal else "",
                      "\t{", f"\t\tmap {tex}", "\t\tblendFunc blend", "\t\trgbGen identity", "\t}"]
        else:
            lines += ["\t{", f"\t\tmap {tex}", "\t\trgbGen identity", "\tnextbundle", "\t\tmap $lightmap", "\t}"]
        lines = [l for l in lines if l != ""]
        lines.append("}")
        out.append("\n".join(lines))
    return "\n\n".join(out) + ("\n" if out else "")


# ---------------------------------------------------------------- sky

SKY_FACES = ("rt", "lf", "ft", "bk", "up", "dn")


def skyShaderText(mapName: str, env: str = "", sunfile: str = "") -> str:
    """Shader of the sealing sky shell (`textures/corvid/<map>_sky`). env = the env/ cubemap prefix, default env/<map> (our converted sky)."""
    env = env or f"env/{mapName}"
    body = ["\tqer_editorimage textures/corvid/404.tga", "\tsurfaceparm sky", "\tsurfaceparm noimpact", "\tsurfaceparm nolightmap", "\tsurfaceparm nomarks", f"\tskyParms {env} 512 -"]
    if sunfile:
        body.append(f"\tsunfile {sunfile}")
    return "\n".join([f"textures/{UO_TEXTURE_PREFIX}/{mapName}_sky", "{", *body, "}"]) + "\n"


def exportSkyboxUo(skyName, mapName, worldSpawnSettings, dir, outDir) -> bool:
    """Convert the Source 2d sky to the six UO env images (env/<map>_<rt|lf|ft|bk|up|dn>.tga). Returns False when the sky could not be
    converted (the map then uses the stock UO sky shader). Reuses the generic sky reader, which writes `<map>_sky_<face>.tga` next to the textures."""
    from .AssetExporter import exportSkybox
    tmp = f"{outDir}/texture_assets/corvid"
    os.makedirs(tmp, exist_ok=True)
    exportSkybox(skyName, mapName, worldSpawnSettings, dir, "CoD2", outDir)
    faces = {}
    for f in SKY_FACES:
        p = f"{tmp}/{mapName}_sky_{f}.tga"
        if not os.path.exists(p):
            return False
        faces[f] = p
    os.makedirs(f"{outDir}/uo/env", exist_ok=True)
    for f, p in faces.items():
        with Image.open(p) as im:
            im.load()
            im.convert("RGB").save(f"{outDir}/uo/env/{mapName}_{f}.tga")
    return True


# ---------------------------------------------------------------- entities

def convertSpawnerUo(entity, scale=1.0):
    """Source player spawns -> the UO multiplayer spawn classes of every stock gametype (one map runs under dm / tdm / sd / bas)."""
    from . import MapExporter  # noqa: F401  (cod.Entity lives in the CoDMap package)
    import modules.CoDMap.CoDMap as cod
    cls = entity["classname"]
    origin = VecFromStr(entity["origin"], 3) * scale
    origin.z += 32
    yaw = 0.0
    if "angles" in entity:
        yaw = VecFromStr(entity["angles"], 3).y
    angles = f"0 {yaw:g} 0"
    if cls in ("info_player_allies", "info_player_counterterrorist"):
        team = "allies"
    elif cls in ("info_player_axis", "info_player_terrorist"):
        team = "axis"
    elif cls in ("info_player_deathmatch", "info_deathmatch_spawn", "info_player_start"):
        team = "dm"
    else:
        return None
    names = {
        "allies": ["mp_teamdeathmatch_spawn", "mp_searchanddestroy_spawn_allied", "mp_gmi_bas_allies_spawn", "mp_deathmatch_spawn"],
        "axis": ["mp_teamdeathmatch_spawn", "mp_searchanddestroy_spawn_axis", "mp_gmi_bas_axis_spawn", "mp_deathmatch_spawn"],
        "dm": ["mp_deathmatch_spawn", "mp_teamdeathmatch_spawn"],
    }[team]
    return [cod.Entity({"classname": n, "origin": origin, "angles": angles}) for n in names]


def intermissionEntities(origin: vec3):
    import modules.CoDMap.CoDMap as cod
    return [cod.Entity({"classname": c, "origin": origin, "angles": "60 0 0"})
            for c in ("mp_deathmatch_intermission", "mp_teamdeathmatch_intermission", "mp_searchanddestroy_intermission", "mp_gmi_bas_intermission")]


def convertLightUo(entity, scale, color, brightness):
    """Q3 point light: `light` = radius-like intensity (q3map: 300 is a normal room light), `_color` rgb 0..1."""
    import modules.CoDMap.CoDMap as cod
    return cod.Entity({
        "classname": "light",
        "origin": VecFromStr(entity["origin"], 3) * scale,
        "_color": color,
        "light": int(max(50, min(2000, brightness))),
    })


GSC = """// generated by corvid (UO target): {name}
main()
{{
	maps\\mp\\_load::main();

	game["allies"] = "american";
	game["axis"] = "german";
	game["american_soldiertype"] = "airborne";
	game["american_soldiervariation"] = "normal";
	game["german_soldiertype"] = "wehrmacht";
	game["german_soldiervariation"] = "normal";
	game["attackers"] = "allies";
	game["defenders"] = "axis";
	game["layoutimage"] = "default";
	game["bas_layoutimage"] = "default";
	game["compass_range"] = {compass};
}}
"""


def gscText(mapName: str, extent: float) -> str:
    return GSC.format(name=mapName, compass=int(max(extent, 1024) * 1.1))


MAX_PATCH_SPAN = 4096.0   # q3map (UO) crashes in LoadMapFile on a patch spanning ~8700 units; 4352 compiles (measured on the Dunkirk beach displacement)


def _span(p) -> float:
    xs = [v.pos.x for row in p.verts for v in row]
    ys = [v.pos.y for row in p.verts for v in row]
    zs = [v.pos.z for row in p.verts for v in row]
    return max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))


def splitLargePatch(patch, limit: float = MAX_PATCH_SPAN) -> list:
    """Halve (Patch.Slice of the control grid) every patch whose bounding extent exceeds `limit` until it fits or is a 3x3."""
    todo, done = [patch], []
    while todo:
        p = todo.pop()
        if _span(p) > limit and len(p.verts) > 3 and len(p.verts[0]) > 3:
            n = (len(p.verts) - 1) // 2 + 1
            todo.extend(p.Slice(n))
        else:
            done.append(p)
    return done


DETAIL_MAX_EXTENT = float(os.environ.get("CORVID_UO_DETAIL_EXTENT", 320))     # a brush no bigger than this on every axis is decoration, not structure (trim, crate, rubble, pillar piece)
DETAIL_ENTITIES = ("func_detail", "func_illusionary", "func_brush", "func_breakable", "func_physbox", "func_door", "func_door_rotating", "func_wall_toggle", "func_movelinear")


def isDetail(brush, faces, world=True) -> bool:
    """CONTENTS_DETAIL for a UO brush. q3map makes a vis portal / BSP split out of every structural brush face; Source maps are full of small brushes and
    q3map's visibility lump (3 MB) overflows. Source's own func_detail and every brush entity are detail by definition; world brushes are detail when small.
    Sky and sealing brushes are never detail (they are made by createSkyBrushes, not here), and neither is a brush with a hint / skip / portal face."""
    from .Static import newPath  # noqa: F401
    if any(f.texture in ("hint", "skip", "portal_nodraw") for f in faces):
        return False
    if brush.entity in DETAIL_ENTITIES:
        return True
    xs, ys, zs = zip(*[(p.x, p.y, p.z) for side in brush.sides for p in side.points]) if any(len(s.points) for s in brush.sides) else ((0,), (0,), (0,))
    return max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) <= DETAIL_MAX_EXTENT


def convertPropUo(entity, report: dict, scale, placed: list, max_instances: int, allowed=None):
    """A `misc_model` for a Source prop whose model was converted (no targetname: renderer only, no collision); None when it was skipped."""
    import modules.CoDMap.CoDMap as cod
    model = entity.get("model", "").lower()
    rec = report.get(model)
    if rec is None or rec.get("status") != "converted" or placed[0] >= max_instances or (allowed is not None and id(entity) not in allowed):
        return None
    placed[0] += 1
    sc = float(entity.get("uniformscale", entity.get("modelscale", "1")))
    keys = {"classname": "misc_model", "model": f"xmodel/{rec['name']}", "origin": VecFromStr(entity["origin"], 3) * scale,
            "angles": entity.get("angles", "0 0 0")}
    if abs(sc - 1.0) > 1e-4:
        keys["modelscale"] = f"{sc:g}"
    return cod.Entity(keys)


MAX_VISIBLE_FACE = 1024.0   # q3map "Lightmap allocation failed" on very large lightmapped faces; a displacement brush's reveal that wide becomes nodraw


def faceSpan(side, scale=1.0) -> float:
    """Largest extent of a brush side's polygon in world units (after scaling)."""
    pts = side.points
    if len(pts) < 3:
        return 0.0
    return float(max(max(p[i] for p in pts) - min(p[i] for p in pts) for i in range(3)) * (max(scale) if hasattr(scale, "__len__") else scale))


def rankInstances(entities, report: dict, max_instances: int, scale=1.0) -> set:
    """ids of the prop entities to place: the `max_instances` biggest (model extent x the entity's own scale) whose model was converted. The renderer draws at most 1021 visible
    models per frame ("too many visible models") and a vis that sees most of the map shows them all, so the count that fits in any view is the total count; the
    small ones go first (they are the least visible)."""
    cands = []
    for e in entities:
        if not e["classname"].startswith("prop_") or "model" not in e:
            continue
        rec = report.get(e["model"].lower())
        if rec is None or rec.get("status") != "converted":
            continue
        sc = float(e.get("uniformscale", e.get("modelscale", "1")))
        cands.append((-rec.get("extent", 0.0) * sc, len(cands), id(e)))
    cands.sort()
    return {i for _, _, i in cands[:max_instances]}


# ---------------------------------------------------------------- thickened displacement patches
# A Source displacement is a surface with a boundary; the brush it belongs to (a torn wall, a window opening) is only a flat slab, so edge-on the wall is a 1-pixel sheet.
# For walls (outward normal not near +-z) the patch gets a back skin offset by the brush's thickness and rim patches closing its free edges (q3 patches collide, so
# the torn wall also has collision). Ground / ceiling displacements stay single sheets: players only see their top.
THICKEN = True
THICKEN_MAX_ABS_Z = 0.7          # outward normal |z| below this = a wall
THICK_MIN, THICK_MAX = 4.0, 32.0
_JOBS = []
THICKEN_MAX_JOBS = int(os.environ.get("CORVID_UO_MAX_THICK", 100000))   # walls thickened at most (q3map MAX_MAP_DRAW_INDEXES: see UO_TARGET.md)
# q3map stops with MAX_MAP_DRAW_INDEXES when ~900 walls get 3 extra patches each at the front tessellation (16): back skins and the thin rim strips are tessellated coarser
BACK_SUBDIVISION = 32
RIM_SUBDIVISION = 256
# q3map: MAX_MAP_DRAW_INDEXES = 262144 (measured: the BSP's lump 8 is 4 bytes per index; a build with 350 thickened walls used 258652 of them)
MAX_DRAW_INDEXES = 262144


def resetThickening():
    _JOBS.clear()


def _grid(patch):
    return [[vec3(v.pos) for v in row] for row in patch.verts]


def _normals(g):
    """Per control point surface normal of a grid, cross(d/drow, d/dcol) (q3: the side a patch is walked on from)."""
    from glm import cross, normalize
    n, m = len(g), len(g[0])
    out = []
    for i in range(n):
        row = []
        for j in range(m):
            dr = g[min(i + 1, n - 1)][j] - g[max(i - 1, 0)][j]
            dc = g[i][min(j + 1, m - 1)] - g[i][max(j - 1, 0)]
            c = cross(dr, dc)
            row.append(normalize(c) if (c.x or c.y or c.z) else vec3(0, 0, 1))
        out.append(row)
    return out


def orientPatch(patch, outward: vec3):
    """Reverse the rows when the grid's own normal points inwards (against `outward`); returns the patch."""
    from glm import dot
    g = _grid(patch)
    nm = _normals(g)
    s = sum(dot(nm[i][j], outward) for i in range(len(nm)) for j in range(len(nm[0])))
    if s < 0:
        patch.verts = patch.verts[::-1]
    return patch


def backSkin(front, thickness: float, outward: vec3):
    """The same patch moved by -thickness along its own normals, rows reversed so it faces away from the front."""
    import copy
    from .CoDMap.Patch import Patch, PatchVert
    g = _grid(front)
    nm = _normals(g)
    back = Patch(texture=front.texture, size=front.size)
    for i, row in enumerate(front.verts):
        back.verts.append([PatchVert(vec3(g[i][j] - nm[i][j] * thickness), copy.copy(v.uv), copy.copy(v.lm), v.color) for j, v in enumerate(row)])
    back.verts = back.verts[::-1]
    back.subdiv = max(BACK_SUBDIVISION, front.subdiv or 0)
    if flatness(back) < FLAT_COARSE and _span(back) <= MAX_PATCH_SPAN:      # a 3x3 patch cannot be split any more: only when it is small enough for q3map
        coarsen(back)
    return back


FLAT_COARSE = 2.0       # a back skin / rim whose control points lie within this many units of a plane / line is reduced to its 3 x 3 / 3 x 3 corner-mid-corner points


def coarsen(patch):
    """Keep every other control point of the grid ((n-1)/2 + 1 per side, e.g. 5x5 -> 3x3): a flat skin loses nothing and costs a fraction of the draw indexes."""
    n, m = len(patch.verts), len(patch.verts[0])
    if n >= 5 and m >= 5:
        ri = list(range(0, n, n // 2 if n == 5 else (n - 1) // 2))[:3] if n in (5, 9, 17) else None
        if n in (5, 9, 17):
            step = (n - 1) // 2
            ri = [0, step, n - 1]
            ci = [0, (m - 1) // 2, m - 1]
            patch.verts = [[patch.verts[i][j] for j in ci] for i in ri]
            patch.size = (3, 3)
    return patch


def _edges(g):
    return [[g[0][j] for j in range(len(g[0]))], [g[-1][j] for j in range(len(g[0]))], [g[i][0] for i in range(len(g))], [g[i][-1] for i in range(len(g))]]


def _edge_key(pts):
    r = lambda p: (round(float(p.x)), round(float(p.y)), round(float(p.z)))
    a, b, mid = r(pts[0]), r(pts[-1]), r(pts[len(pts) // 2])
    return (min(a, b), max(a, b), mid)


def registerThick(front, thickness: float):
    """Remember a thickened front skin; the rims are made once every displacement is known (shared edges get none)."""
    _JOBS.append([front, thickness, None])


def thickenDisplacement(front, thickness: float, outward: vec3, defer: bool = False) -> list:
    """front (a Patch in output units) -> [front, back skin] oriented outward; registers the rim job. Past THICKEN_MAX_JOBS the wall stays a single sheet (q3map MAX_MAP_DRAW_INDEXES)."""
    orientPatch(front, outward)
    if len(_JOBS) >= THICKEN_MAX_JOBS:
        return [front]
    if defer:
        # the thickness is decided once every wall is known (thicknessFromPairs), the back skin and rims are made by finishThickening()
        registerThick(front, thickness)
        _JOBS[-1][2] = outward
        return [front]
    back = backSkin(front, thickness, outward)
    registerThick(front, thickness)
    return [front, back]


def rimPatches() -> list:
    """3 x N patches (front edge, middle, back edge) on every edge of a registered skin that no other registered skin shares."""
    import copy
    from glm import cross, dot
    from .CoDMap.Patch import Patch, PatchVert
    counts = {}
    edges_of = []
    for job in _JOBS:
        front = job[0]
        g = _grid(front)
        es = _edges(g)
        edges_of.append(es)
        for e in es:
            counts[_edge_key(e)] = counts.get(_edge_key(e), 0) + 1
    out = []
    for job, es in zip(_JOBS, edges_of):
        front, T = job[0], job[1]
        g = _grid(front)
        nm = _normals(g)
        n, m = len(g), len(g[0])
        centre = sum((g[i][j] for i in range(n) for j in range(m)), vec3(0)) / float(n * m)
        idx = [[(0, j) for j in range(m)], [(n - 1, j) for j in range(m)], [(i, 0) for i in range(n)], [(i, m - 1) for i in range(n)]]
        for e, ix in zip(es, idx):
            if counts[_edge_key(e)] > 1:
                continue                                           # shared with a neighbouring displacement: no wall inside the surface
            if max(max(p[k] for p in e) - min(p[k] for p in e) for k in range(3)) > MAX_PATCH_SPAN:
                continue                                           # q3map crashes on very large patches (see splitLargePatch)
            rim = Patch(texture=front.texture, size=(3, len(e)))
            rows = [[], [], []]
            for p, (i, j) in zip(e, ix):
                v = front.verts[i][j]
                bk = vec3(p - nm[i][j] * T)
                for r, pos in enumerate((p, (p + bk) * 0.5, bk)):
                    rows[r].append(PatchVert(vec3(pos), copy.copy(v.uv), copy.copy(v.lm), v.color))
            rim.verts = rows
            rim.subdiv = RIM_SUBDIVISION
            if len(e) in (5, 9, 17) and max(abs(float(dot(cross(e[-1] - e[0], p - e[0]), cross(e[-1] - e[0], p - e[0])))) for p in e) ** 0.5 < FLAT_COARSE * float(max(abs(e[-1].x - e[0].x), abs(e[-1].y - e[0].y), abs(e[-1].z - e[0].z)) or 1):
                for r in range(3):                                  # a straight edge: corners and middle are enough
                    rows[r] = [rows[r][0], rows[r][len(e) // 2], rows[r][-1]]
                rim.size = (3, 3)
            # orientation: the rim's normal, cross(row direction, column direction), must point away from the patch centre
            k = len(rows[0]) // 2
            rd = rows[2][k].pos - rows[0][k].pos
            cd = rows[0][-1].pos - rows[0][0].pos
            mid = rows[0][k].pos
            if dot(cross(rd, cd), mid - centre) < 0:
                rim.verts = rim.verts[::-1]
            out.append(rim)
    return out


def flatness(patch) -> float:
    """Largest distance of any control point from the plane through three of the grid's corners (world units): 0 = a flat sheet."""
    from glm import cross, normalize, dot
    g = _grid(patch)
    a, b, c = g[0][0], g[0][-1], g[-1][0]
    n = cross(b - a, c - a)
    if not (n.x or n.y or n.z):
        return 1e9
    n = normalize(n)
    return float(max(abs(dot(n, p - a)) for row in g for p in row))


def adaptiveSubdivision(patch) -> int:
    """Tessellation step (world units per step, bigger = fewer triangles) from how bent the patch is: a flat sheet needs no inner subdivision, a strongly displaced one keeps 16.
    Draw indexes are the scarce resource of a UO BSP (MAX_DRAW_INDEXES), and a flat wall tessellated at 16 wastes them."""
    d = flatness(patch)
    if d < 2.0:
        return 256
    if d < 6.0:
        return 64
    if d < 16.0:
        return 32
    return 16


# ---------------------------------------------------------------- per-wall thickness
# The brush behind a Source displacement is a 1-unit placeholder (BSPSrc), so the wall's real thickness is not in the BSP. The best proxy is the gap to the antiparallel
# displacement behind it (the other face of the same wall): measured on Dunkirk, 371 of 775 walls pair up with min 8, median 16, p90 32 units.
PAIR_MIN_OVERLAP = 8.0       # the two faces must overlap this much on both in-plane axes
PAIR_MAX_GAP = 40.0          # a farther partner is some unrelated face
UNPAIRED_THICKNESS = 16.0    # a lone sheet gets the median wall thickness
SKIN_MIN, SKIN_MAX = 4.0, 40.0


def _aabb(patch):
    g = _grid(patch)
    lo = [min(p[k] for row in g for p in row) for k in range(3)]
    hi = [max(p[k] for row in g for p in row) for k in range(3)]
    return lo, hi


def wallGaps(items):
    """items = [(patch, outward vec3)] -> [gap to the nearest antiparallel partner behind (world units) or None], same order."""
    boxes = [_aabb(p) for p, _ in items]
    out = []
    for i, (p, n) in enumerate(items):
        lo, hi = boxes[i]
        axis = max(range(3), key=lambda k: abs(float(n[k])))             # dominant normal axis; the other two are the in-plane axes
        inplane = [k for k in range(3) if k != axis]
        best = None
        for j, (q, m) in enumerate(items):
            if j == i or float(n.x * m.x + n.y * m.y + n.z * m.z) > -0.9:
                continue
            lo2, hi2 = boxes[j]
            if any(min(hi[k], hi2[k]) - max(lo[k], lo2[k]) < PAIR_MIN_OVERLAP for k in inplane):
                continue
            # gap along the normal between the two faces (centres of the boxes projected on n), partner must be BEHIND this face
            c1 = sum(float(n[k]) * (lo[k] + hi[k]) / 2 for k in range(3))
            c2 = sum(float(n[k]) * (lo2[k] + hi2[k]) / 2 for k in range(3))
            gap = c1 - c2
            if gap < 1.0 or gap > PAIR_MAX_GAP:
                continue
            if best is None or gap < best:
                best = gap
        out.append(best)
    return out


def thicknessFromGap(gap):
    """Back skin offset for one wall: a paired wall takes half of the gap (its partner's skin takes the other half, so the two meet in the middle and the edge-on thickness is
    the gap), a lone sheet takes UNPAIRED_THICKNESS; clamped to [SKIN_MIN, SKIN_MAX]."""
    t = UNPAIRED_THICKNESS if gap is None else gap / 2.0
    return max(SKIN_MIN, min(SKIN_MAX, t)) if gap is None else max(min(SKIN_MIN, gap / 2.0), min(SKIN_MAX, t))


def finishThickening() -> list:
    """Per-wall thickness from the pairing, then the back skins (split for q3map) and the rim patches of every registered wall."""
    items = [(j[0], j[2]) for j in _JOBS]
    gaps = wallGaps(items)
    out = []
    for job, gap in zip(_JOBS, gaps):
        job[1] = thicknessFromGap(gap)
        out.extend(splitLargePatch(backSkin(job[0], job[1], job[2])))
    out.extend(rimPatches())
    return out
