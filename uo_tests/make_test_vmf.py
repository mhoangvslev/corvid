"""Builds the tiny Source test map used by the UO tests (no Hammer needed).

A sealed 1024 x 1024 x 384 room: floor made of a displacement tile (power 2) next to a flat floor slab, ceiling, four walls,
a water pool (func-less world brush with a water material), one clip brush, two spawns per team, a point light, a light_environment
and a prop (which the UO target reports but does not convert). Materials do not exist on disk, so every texture is the 404 image,
which is exactly what the tests need (the pipeline, not the art).
"""
import itertools

_id = itertools.count(1)


def _side(plane, material, u="[1 0 0 0] 0.25", v="[0 -1 0 0] 0.25", disp=""):
    return (f'\t\tside\n\t\t{{\n\t\t\t"id" "{next(_id)}"\n\t\t\t"plane" "{plane}"\n\t\t\t"material" "{material}"\n'
            f'\t\t\t"uaxis" "{u}"\n\t\t\t"vaxis" "{v}"\n\t\t\t"rotation" "0"\n\t\t\t"lightmapscale" "16"\n\t\t\t"smoothing_groups" "0"\n{disp}\t\t}}\n')


def box(lo, hi, mats, disp_top=""):
    """mats = (top, bottom, left, right, front, back) materials; disp_top = a dispinfo block for the top face."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    p = lambda *a: "(" + " ".join(f"{v:g}" for v in a) + ")"
    planes = [
        f"{p(x0, y1, z1)} {p(x1, y1, z1)} {p(x1, y0, z1)}",     # top
        f"{p(x0, y0, z0)} {p(x1, y0, z0)} {p(x1, y1, z0)}",     # bottom
        f"{p(x0, y1, z1)} {p(x0, y0, z1)} {p(x0, y0, z0)}",     # -x
        f"{p(x1, y1, z0)} {p(x1, y0, z0)} {p(x1, y0, z1)}",     # +x
        f"{p(x1, y1, z1)} {p(x0, y1, z1)} {p(x0, y1, z0)}",     # +y
        f"{p(x1, y0, z0)} {p(x0, y0, z0)} {p(x0, y0, z1)}",     # -y
    ]
    axes = [
        ("[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"), ("[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        ("[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"), ("[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        ("[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"), ("[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
    ]
    out = f'\tsolid\n\t{{\n\t\t"id" "{next(_id)}"\n'
    for i, (pl, m, (u, v)) in enumerate(zip(planes, mats, axes)):
        out += _side(pl, m, u, v, disp_top if i == 0 else "")
    return out + "\t}\n"


def dispinfo(x0, y0, z, size, rise):
    """A power-2 displacement (5 x 5 vertices) over the square [x0, x0+size] x [y0, y0+size] at height z; the middle vertex is raised by `rise`."""
    n = 5
    rows = lambda f: "".join(f'\t\t\t\t\t"row{i}" "{" ".join(f(i, j) for j in range(n))}"\n' for i in range(n))
    dist = lambda i, j: f"{rise if (i, j) == (2, 2) else 0}"
    return ('\t\t\tdispinfo\n\t\t\t{\n\t\t\t\t"power" "2"\n'
            f'\t\t\t\t"startposition" "[{x0:g} {y0 + size:g} {z:g}]"\n\t\t\t\t"flags" "0"\n\t\t\t\t"elevation" "0"\n\t\t\t\t"subdiv" "0"\n'
            '\t\t\t\tnormals\n\t\t\t\t{\n' + rows(lambda i, j: "0 0 1") + '\t\t\t\t}\n'
            '\t\t\t\tdistances\n\t\t\t\t{\n' + rows(dist) + '\t\t\t\t}\n'
            '\t\t\t\talphas\n\t\t\t\t{\n' + rows(lambda i, j: "0") + '\t\t\t\t}\n\t\t\t}\n')


def ent(classname, origin, extra=None, angles=None):
    kv = {"classname": classname, "origin": " ".join(f"{v:g}" for v in origin)}
    if angles is not None:
        kv["angles"] = angles
    kv.update(extra or {})
    return (f'entity\n{{\n\t"id" "{next(_id)}"\n' + "".join(f'\t"{k}" "{v}"\n' for k, v in kv.items()) + "}\n")


def make_vmf() -> str:
    t = 16
    W, H = 1024, 384
    M = "dev/dev_measuregeneric01"
    nodraw = "tools/toolsnodraw"
    LONG = "de_mirage/" + "ground_tileh_blend3_diffuse_very_long_" * 3
    solids = ""
    solids += box((0, 0, -t), (512, 1024, 0), (M, nodraw, nodraw, nodraw, nodraw, nodraw))                     # flat floor (west half)
    solids += box((512, 0, -t), (1024, 512, 0), (M, nodraw, nodraw, nodraw, nodraw, nodraw), dispinfo(512, 0, 0, 512, 24))     # displacement tile (south-east)
    solids += box((512, 512, -t), (1024, 1024, 0), ("liquids/water_test", nodraw, nodraw, nodraw, nodraw, nodraw))  # water pool slab (north-east)
    solids += box((0, 0, H), (W, 1024, H + t), (nodraw, M, nodraw, nodraw, nodraw, nodraw))                     # ceiling
    solids += box((-t, 0, -t), (0, 1024, H + t), (nodraw, nodraw, nodraw, M, nodraw, nodraw))                    # west wall
    solids += box((1024, 0, -t), (1024 + t, 1024, H + t), (nodraw, nodraw, M, nodraw, nodraw, nodraw))           # east wall
    solids += box((0, 1024, -t), (1024, 1024 + t, H + t), (nodraw, nodraw, nodraw, nodraw, nodraw, M))           # north wall
    solids += box((0, -t, -t), (1024, 0, H + t), (nodraw, nodraw, nodraw, nodraw, M, nodraw))                    # south wall
    solids += box((256, 256, 0), (320, 320, 64), ("tools/toolsplayerclip",) * 6)                                 # a clip pillar
    solids += box((100, 100, 0), (164, 164, 64), (LONG,) * 6)                                                 # a visible crate with a very long material name (MAX_QPATH test)
    world = ('world\n{\n\t"id" "0"\n\t"classname" "worldspawn"\n\t"skyname" "sky_missing"\n' + solids + "}\n")
    ents = ""
    ents += ent("info_player_allies", (64, 512, 0), angles="0 0 0")
    ents += ent("info_player_allies", (64, 600, 0), angles="0 0 0")
    ents += ent("info_player_axis", (900, 100, 24), angles="0 180 0")
    ents += ent("info_player_axis", (800, 100, 24), angles="0 180 0")
    ents += ent("light", (512, 512, 300), {"_light": "255 240 200 400"})
    ents += ent("light_environment", (0, 0, 500), {"_light": "255 250 230 300", "_ambient": "120 130 150 40", "pitch": "-45"}, angles="0 200 0")
    ents += ent("prop_static", (300, 700, 0), {"model": "models/props/missing.mdl", "skin": "0"}, angles="0 0 0")
    return "versioninfo\n{\n\t\"mapversion\" \"1\"\n}\n" + world + ents


if __name__ == "__main__":
    import sys
    open(sys.argv[1] if len(sys.argv) > 1 else "uo_test.vmf", "w").write(make_vmf())
