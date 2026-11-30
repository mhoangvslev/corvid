from io import TextIOWrapper
from glm import vec3, vec2
from ..Static import Vec2Str, Float2Str
from . import Format

class Face:
    # (p1) (p2) (p3) texture hScale vScale hShift vShift rotation shear lmap lhScale lvScale lhShift lvShift lrot 0
    p1: vec3
    p2: vec3
    p3: vec3
    texture: str
    hScale: float
    vScale: float
    hShift: float
    vShift: float
    rotation: float
    lightmap: str
    lhScale: float
    lvScale: float
    lhShift: float
    lvShift: float
    smoothing: str

    def __init__(self, p1, p2, p3, texture, hScale=128, vScale=128, hShift=0, vShift=0, rotation=0, lmap="lightmap_gray", lhScale=16384, lvScale=16384, lhShift=0, lvShift=0, smoothing=None) -> None:
        self.p1, self.p2, self.p3 = p1, p2, p3
        self.texture = texture
        self.hScale, self.vScale = hScale, vScale
        self.hShift, self.vShift = hShift, vShift
        self.rotation = rotation
        self.shear = 0
        self.lightmap = lmap
        self.lhScale, self.lvScale = lhScale, lvScale
        self.lhShift, self.lvShift = lhShift, lvShift
        self.smoothing = smoothing

    def __str__(self) -> str:
        if Format.isUo():
            return self._uoStr()
        res = f"( {Vec2Str(self.p1)} ) ( {Vec2Str(self.p2)} ) ( {Vec2Str(self.p3)} ) {self.texture} {Float2Str(self.hScale)} {Float2Str(self.vScale)} {Float2Str(self.hShift)} {Float2Str(self.vShift)} {Float2Str(self.rotation)} {Float2Str(self.shear)} {self.lightmap} {self.lhScale} {self.lvScale} 0 0 0 0"
        
        if self.smoothing is not None:
            res += " smoothing " + self.smoothing

        return res

    # UO texdef (q3map): tex shiftX shiftY rotation scaleX scaleY contents flags value; set by FitUo (or defaults: 0.25 scale)
    uo: tuple = (0.0, 0.0, 0.0, 0.25, 0.25)
    uoContents: int = 0

    def _uoStr(self) -> str:
        sx, sy, rot, scx, scy = self.uo
        return (f"( {Vec2Str(self.p1)} ) ( {Vec2Str(self.p2)} ) ( {Vec2Str(self.p3)} ) {Format.uoTexture(self.texture)} "
                f"{Float2Str(sx)} {Float2Str(sy)} {Float2Str(rot)} {Float2Str(scx)} {Float2Str(scy)} {self.uoContents} 0 0")

    def __repr__(self) -> str:
        address = "%.2x" % id(self)
        return f"<Face ({Vec2Str(self.p1)} {Vec2Str(self.p2)} {Vec2Str(self.p3)}) object at {address}>"
    
    def Save(self, file: TextIOWrapper):
        file.write(str(self) + "\n")

    def FitUo(self, normal, vertices, uvs, texSize):
        """Q3 texture parameters (shift in texels, rotation in degrees, scale = world units per texel) from vertices and Source UVs (texture repeats)."""
        from ..UV import fit_uvs_q3
        self.uo = fit_uvs_q3(vertices, uvs, normal, texSize)

    def Fit(self, normal, vertices: list[vec3], uvs: list[vec2]):
        """ Fits the UV parameters from vertices, UVs, and face normal. """
        from ..UV import fit_uvs
        h, v, ho, vo, r, sh = fit_uvs(vertices, uvs, normal)
        self.hScale = h
        self.vScale = v
        self.hShift = ho
        self.vShift = vo
        self.rotation = r
        self.shear = sh
