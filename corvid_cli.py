"""Headless Corvid: convert a VMF without the GUI.

    python corvid_cli.py map.vmf --game UO --name dunkirk --out out/ [--source DIR]... [--vpk FILE.vpk]... [--scale 1.0 1.0]

`--source` / `--vpk` mount Source content (materials/, models/ ...) the map uses; without them every material becomes the 404 texture.
The result is written to <out>/<name>_<game>/ like the GUI does (UO: <out>/<name>_UO/uo/... is a ready-to-zip pk3 tree, the .map is in map_source/).
"""
import argparse
import os
import sys

from glm import vec3

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules.MapExporter import exportMap  # noqa: E402
from modules.Progress import Progress  # noqa: E402

GAMES = ("UO", "CoD2", "CoD4", "WaW", "BO3")


def profileMounts(profile: str, steamLibs) -> tuple:
    """(vpk files, directories) of a gameDef.json profile (e.g. doi) inside the given Steam library folders (the ones holding steamapps/)."""
    import json
    defs = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "res", "gameDef.json"), encoding="utf-8"))
    if profile not in defs:
        raise SystemExit(f"unknown profile {profile!r}: {sorted(k for k in defs if defs[k].get('gameName') != 'separator')}")
    d = defs[profile]
    vpks, dirs = [], []
    for lib in steamLibs:
        root = os.path.join(lib, "steamapps", "common", d["gameRoot"])
        vpks += [os.path.join(root, v) for v in d["vpkFiles"] if os.path.isfile(os.path.join(root, v))]
        dirs += [os.path.join(root, g) for g in d["gameDirs"] if os.path.isdir(os.path.join(root, g))]
    if not vpks and not dirs:
        raise SystemExit(f"profile {profile}: nothing found under {list(steamLibs)} (steamapps/common/{d['gameRoot']})")
    return vpks, dirs


def convert(vmf: str, game: str, name: str, out: str, sources=(), vpks=(), scale=(1.0, 1.0), progress=None) -> str:
    """Run one conversion and return the output directory."""
    if game not in GAMES:
        raise SystemExit(f"unknown game {game!r}, expected one of {GAMES}")
    outDir = os.path.join(out, f"{name}_{game}").replace("\\", "/")
    for d in ("map_source", "model_export/corvid", "source_data", "texture_assets/corvid"):
        os.makedirs(f"{outDir}/{d}", exist_ok=True)
    if game != "BO3":
        os.makedirs(f"{outDir}/bin", exist_ok=True)
    with open(vmf, encoding="utf-8", errors="replace") as f:
        text = f.read()
    mapPath = f"{outDir}/map_source/{name}.map"
    with open(mapPath, "w", newline="\n") as f:
        exportMap(text, list(vpks), list(sources), game, False, False, name, scale=vec3(scale[0], scale[0], scale[1]), file=f,
                  outputDir=outDir, progress=progress or Progress(on_log=print))
    return outDir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vmf")
    ap.add_argument("--game", default="UO", choices=GAMES)
    ap.add_argument("--name", help="map name (default: the vmf file name, lower case)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--source", action="append", default=[], help="Source game directory to mount (repeatable)")
    ap.add_argument("--vpk", action="append", default=[], help="Source VPK (the *_dir.vpk) to mount (repeatable)")
    ap.add_argument("--profile", help="mount a Source game profile of res/gameDef.json (doi, csgo, ...) found in --steam-library")
    ap.add_argument("--steam-library", action="append", default=[], help="a Steam library folder (holds steamapps/); repeatable")
    ap.add_argument("--uo-props", action="store_true", help="UO: convert static props (prop_*) to xmodels and place them as misc_model (see UO_TARGET.md)")
    ap.add_argument("--uo-prop-min-size", type=float, default=16.0, help="UO props: skip models whose largest side is below this many units (default 16)")
    ap.add_argument("--uo-max-models", type=int, default=110, help="UO props: at most this many distinct models (best = instances x size); the engine loads at most 142 on an empty server, 110 leaves room for players")
    ap.add_argument("--uo-max-instances", type=int, default=900, help="UO props: at most this many placed misc_model entities, biggest first (the renderer draws at most 1021 visible models per frame)")
    ap.add_argument("--no-uo-thicken", action="store_true", help="UO: do not give wall displacements a back skin and rim patches")
    ap.add_argument("--scale", nargs=2, type=float, default=[1.0, 1.0], metavar=("XY", "Z"))
    a = ap.parse_args(argv)
    if a.profile:
        v, d = profileMounts(a.profile, a.steam_library)
        a.vpk += v
        a.source += d
    from modules import UoModels, Uo
    Uo.THICKEN = not a.no_uo_thicken
    UoModels.CONFIG.update(enabled=a.uo_props, min_size=a.uo_prop_min_size, max_models=a.uo_max_models, max_instances=a.uo_max_instances)
    name = (a.name or os.path.splitext(os.path.basename(a.vmf))[0]).lower()
    print(convert(a.vmf, a.game, name, a.out, a.source, a.vpk, a.scale))


if __name__ == "__main__":
    main()
