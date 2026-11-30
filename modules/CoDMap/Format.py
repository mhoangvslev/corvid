"""Output dialect of the .map writer.

"iw"  : CoD2 / CoD4 / WaW / BO1 / BO3 (`iwmap 4`, brush faces with hScale/vScale + lightmap fields, `mesh` patches).
"uo"  : Call of Duty 1 / United Offensive (id Tech 3 / q3map: `( p1 ) ( p2 ) ( p3 ) tex xShift yShift rot xScale yScale contents flags value`,
        `patchDef5` curves, no header line). Set once per conversion with setFormat().
"""
FORMAT = "iw"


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
