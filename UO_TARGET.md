# Call of Duty 1 / United Offensive target (`--game UO`)

UO is the id Tech 3 engine, so the output is a q3map `.map` (no `iwmap 4` header), TGA textures + `.shader` scripts, `skyParms` skies. Code: `modules/Uo.py`,
the `"uo"` dialect of `modules/CoDMap/` (`Format.py`), `fit_uvs_q3` in `modules/UV.py`, the `uo` branches of `modules/MapExporter.py`.

## One command
```
corvid_venv_win\Scripts\python.exe corvid_cli.py map.vmf --game UO --name mymap --out out [--source <Source game dir>]... [--vpk <x_dir.vpk>]...
```
(`--source` mounts a directory holding `materials/`, `--vpk` a `*_dir.vpk`; the GUI has a "CoD 1 / United Offensive" target too.) Result in `out/mymap_UO/`:

| path | content |
|---|---|
| `map_source/mymap.map` | the q3map source |
| `uo/textures/corvid/<material>.tga` | one power-of-two (<= 1024) TGA per material (RGBA when the VMT is translucent / alpha tested) |
| `uo/scripts/corvid_mymap.shader` | shaders only for materials that need one (surfaceparms from `$surfaceprop`, alpha test, translucent, water, decals) + the sky shell shader |
| `uo/env/mymap_{rt,lf,ft,bk,up,dn}.tga` | the 2d sky (when the Source sky could be read) |
| `uo/maps/mp/mymap.gsc` | the map script (`maps\mp\_load::main()`, teams, compass) |

`uo/` is a ready pk3 tree. Compile + pack + test in the CoD repo: `python mod_src/corvid_uo/corvid_uo.py map.vmf --name mymap [--source ..]` (branch `corvid-uo-target`):
q3map compile, vis, checks, `uo/zz_mymap.pk3` for `sandbox_up(files=...)`; the case `python -m codtest run corvid_uo_load`.

## What is converted
- Brushes: planes as is, texture params fitted to q3 (`shiftX shiftY rot scaleX scaleY`, shifts in texels of the power-of-two image, scale in world units per texel; checked against a port of q3map's `QuakeTextureVecs`, `uo_tests/test_uv_q3.py`). Skew (shear) cannot be represented and is dropped.
- Tool textures: nodraw -> `common/caulk`, clip / playerclip / npcclip / invisible -> `common/clip`, grenadeclip -> `common/clipmissile`, ladder -> `common/ladder`, areaportal -> `common/portalnodraw`, hint, skip, trigger.
- Displacements: one `patchDef5` per face (power 2/3/4 = 5/9/17 control points, no slicing). The surface is the bezier through the displacement grid, so it is smoother than the Source mesh; alpha blend layers are not converted.
- Water: a water brush becomes one brush whose top face is the visible material (shader with `surfaceparm water trans nonsolid`) and every other face `common/water`.
- Sky: 6 env images + a `textures/corvid/<map>_sky` shader (`skyParms env/<map>`) used by a sealing sky shell; without a convertible sky the stock `env/foy`.
- Entities: `light` -> q3 `light` + `_color`; `light_environment` -> worldspawn sun keys; `info_player_allies/axis/deathmatch/start` -> the spawn classes of every stock gametype (tdm, sd, bas, dm) + intermissions, so one map runs under any of them.
- Textures: converted per material, 404 checkerboard for missing ones.

## Not supported yet (honest list)
- **Props / models** (`prop_*`): reported and skipped. Needs a Source `.mdl` -> UO `xmodel`/`xmodelparts`/`xmodelsurfs` converter (the repo's `mod_src/codconv` has the xmodel writers to build on).
- Overlays and decals (`info_overlay`, `infodecal`): the CoD2 path makes `mesh` patches, which are not valid q3 bezier patches; skipped.
- Ropes, `light_spot`, `env_cubemap`, bomb targets (`func_bomb_target`), minimap: skipped. Source triggers other than tools are not converted.
- Displacement blend layers, 3d skybox -> only the geometry convert as for the other targets (not verified on UO).
- Normal / gloss / env maps: UO has none, only the colour map is used. Lightmaps: not computed (run `flare` in the CoD repo's toolchain), the sun keys are written.
- Sky orientation (which Source face is which UO face, rotation of up/dn) was written like the CoD2 faces and is **not verified in game**.
- Unverified in game: texture alignment and scale on screen (verified numerically against q3map's formula only), water look, shader stages (lightmap bundles), real DoI content (no Source game files were available for the tests).
- UO limits not enforced by the converter: q3map's patch max 32 (displacement max 17: fine), brush count of the BSP (`MAX_MAP_BRUSHES`), shader name length; check the q3map output.
