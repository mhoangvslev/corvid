"""Output dialect of the .map writer.

"iw"  : CoD2 / CoD4 / WaW / BO1 / BO3 (`iwmap 4`, brush faces with hScale/vScale + lightmap fields, `mesh` patches).
"uo"  : Call of Duty 1 / United Offensive (id Tech 3 / q3map: `( p1 ) ( p2 ) ( p3 ) tex xShift yShift rot xScale yScale contents flags value`,
        `patchDef5` curves, no header line). Set once per conversion with setFormat().
"""
FORMAT = "iw"
# UO patches: tessellation step in world units (the last field of the patchDef5 size line). 4 (codmap terrain default) makes q3map stop with
# MAX_WINDINGS_PER_CELL on a map with ~2000 displacements (Dunkirk); 16 compiles it.
PATCH_SUBDIVISIONS = 16
# CONTENTS_DETAIL: a patch / detail brush does not split the BSP tree and makes no vis portals (what keeps a 2000-displacement map under MAX_MAP_VISIBILITY)
DETAIL = 134217728
PATCH_CONTENTS = DETAIL


def setFormat(fmt: str):
    global FORMAT
    if fmt not in ("iw", "uo"):
        raise ValueError(fmt)
    FORMAT = fmt


def isUo() -> bool:
    return FORMAT == "uo"


def uoTexture(texture: str) -> str:
    from ..Uo import uoTexture as _t
    return _t(texture)
