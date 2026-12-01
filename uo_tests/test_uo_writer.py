"""Layer: pure logic / offline. The UO writer emits q3map syntax, and a whole VMF converts end to end (no game files needed: every material is the 404 image).

    corvid_venv_win/Scripts/python.exe -m unittest discover uo_tests
Negative control: with the format left on "iw" the same objects print the CoD2 dialect (`iwmap 4` header, lightmap fields), which q3map cannot read."""
import io
import os
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from glm import vec2, vec3
import modules.CoDMap.CoDMap as cod
from modules.CoDMap import Format
from modules import Uo
import make_test_vmf


class Writer(unittest.TestCase):
    def tearDown(self):
        Format.setFormat("iw")

    def test_face_line_is_q3(self):
        Format.setFormat("uo")
        f = cod.Face(vec3(0, 1024, 0), vec3(512, 1024, 0), vec3(512, 0, 0), "abcd_wall")
        self.assertEqual(str(f), "( 0 1024 0 ) ( 512 1024 0 ) ( 512 0 0 ) corvid/abcd_wall 0 0 0 0.25 0.25 0 0 0")

    def test_tool_textures_map_to_stock_shaders(self):
        for tool, stock in (("caulk", "common/caulk"), ("clip", "common/clip"), ("clip_water", "common/water"), ("ladder", "common/ladder"), ("trigger", "common/trigger")):
            self.assertEqual(Uo.uoTexture(tool), stock)
        self.assertEqual(Uo.uoTexture("skies/foy"), "skies/foy")                 # a stock UO shader stays as it is
        self.assertEqual(Uo.uoTexture("1234abcd_wall"), "corvid/1234abcd_wall")

    def test_patch_is_patchdef5(self):
        Format.setFormat("uo")
        p = cod.Patch(texture="m", size=(3, 3))
        for r in range(3):
            p.verts.append([cod.PatchVert(vec3(c * 8, r * 8, 0), vec2(c, r), vec2(0, 0)) for c in range(3)])
        text = str(p)
        self.assertTrue(text.startswith("{\npatchDef5\n{\ncorvid/m\n( 3 3 134217728 0 0 0 16 )\n(\n"), text[:80])
        self.assertEqual(len(re.findall(r"\( \(", text)), 3)
        self.assertEqual(text.count("255 255 255 255 0 )"), 9)

    def test_negative_control_iw_dialect(self):
        Format.setFormat("iw")
        self.assertIn("lightmap_gray", str(cod.Face(vec3(0, 0, 0), vec3(1, 0, 0), vec3(0, 1, 0), "x")))

    def test_pow2(self):
        self.assertEqual([Uo.pow2(n) for n in (3, 60, 100, 512, 700, 4096)], [4, 64, 128, 512, 512, 1024])


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from modules.MapExporter import exportMap
        from modules.Progress import Progress
        cls.tmp = tempfile.TemporaryDirectory()
        out = cls.tmp.name.replace("\\", "/")
        for d in ("map_source", "texture_assets/corvid", "source_data", "model_export/corvid"):
            os.makedirs(f"{out}/{d}", exist_ok=True)
        buf = io.StringIO()
        logs = []
        exportMap(make_test_vmf.make_vmf(), [], [], "UO", False, False, "cvuo_t", scale=vec3(1, 1, 1), file=buf, outputDir=out, progress=Progress(on_log=logs.append))
        cls.out, cls.text, cls.logs = out, buf.getvalue(), logs

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_no_iw_header_and_a_patch(self):
        self.assertFalse(self.text.startswith("iwmap"))
        self.assertEqual(self.text.count("patchDef5"), 1)                          # the displacement, as a 5 x 5 bezier patch
        self.assertIn("( 5 5 134217728 0 0 0 16 )", self.text)

    def test_water_top_face_is_the_material_the_rest_common_water(self):
        slab = next(b for b in re.split(r"// brush \d+\n", self.text) if "common/water" in b)
        faces = [l for l in slab.splitlines() if l.startswith("(")]
        self.assertEqual(len(faces), 6)
        self.assertEqual(sum("common/water" in l for l in faces), 5)
        self.assertEqual(sum("corvid/" in l for l in faces), 1)

    def test_displacement_brush_keeps_its_volume(self):
        """a brush with a displacement is the patch AND six planes (thickness, collision, reveals); the displaced face is nodraw"""
        blocks = re.split(r"// brush \d+\n", self.text)
        patch = next(i for i, b in enumerate(blocks) if "patchDef5" in b)
        slab = blocks[patch - 1]                                   # the brush written just before its patch
        faces = [l for l in slab.splitlines() if l.startswith("(")]
        self.assertEqual(len(faces), 6, slab)
        self.assertTrue(all("common/caulk" in l for l in faces))   # the test slab: the displaced top becomes caulk, its other sides are nodraw in the VMF
        self.assertTrue(all(l.rstrip().endswith("134217728 0 0") for l in faces))   # detail: no vis portals
        self.assertEqual(self.text.count("patchDef5"), 1)

    def test_entities(self):
        classes = re.findall(r'"classname" "(\w+)"', self.text)
        for c in ("mp_teamdeathmatch_spawn", "mp_searchanddestroy_spawn_allied", "mp_searchanddestroy_spawn_axis", "mp_gmi_bas_allies_spawn",
                  "mp_deathmatch_spawn", "mp_teamdeathmatch_intermission", "mp_gmi_bas_intermission", "light"):
            self.assertIn(c, classes)
        self.assertEqual(classes.count("mp_teamdeathmatch_spawn"), 4)
        self.assertNotIn("misc_model", classes)                                     # props are reported, not converted
        self.assertTrue(any("prop entities are not converted" in l for l in self.logs))

    def test_names_fit_max_qpath(self):
        """every texture / shader / image name is <= 63 characters including the extension (the renderer's MAX_QPATH is 64)"""
        names = set(re.findall(r"corvid/(\S+)", self.text))
        self.assertTrue(any(len(n) > 30 for n in names), "the test map must contain a long material")
        for n in names:
            self.assertLessEqual(len(f"textures/corvid/{n}.tga"), 63, n)
        shader = open(f"{self.out}/uo/scripts/corvid_cvuo_t.shader", encoding="latin-1").read()
        for n in re.findall(r"textures/corvid/\S+", shader):
            self.assertLessEqual(len(n if n.endswith(".tga") else n + ".tga"), 63, n)
        tgas = os.listdir(f"{self.out}/uo/textures/corvid")
        for f in tgas:
            self.assertLessEqual(len("textures/corvid/" + f), 63, f)
        self.assertTrue(any(re.match(r"[0-9a-f]{8}_", n) and len(n) == 43 for n in names), names)   # the long one was shortened with a hash
        self.assertEqual(Uo.uoName("short_name"), "short_name")
        self.assertNotEqual(Uo.uoName("a" * 60 + "x"), Uo.uoName("a" * 60 + "y"))       # the hash keeps shortened names apart

    def test_material_report(self):
        rep = open(f"{self.out}/material_report.txt", encoding="utf-8").read()
        self.assertIn("checker (missing image)", rep)
        self.assertIn("VMT not found in the mounted VPKs", rep)          # the test map mounts no Source content: every material is a checker, with the reason
        self.assertTrue(os.path.exists(f"{self.out}/material_report.json"))

    def test_small_brushes_are_detail_big_ones_structural(self):
        faces = [l for l in self.text.splitlines() if l.startswith("(") and " 0 0 0 0.25" in l]
        detail = [l for l in faces if l.rstrip().endswith("134217728 0 0")]
        structural = [l for l in faces if l.rstrip().endswith(" 0 0 0")]
        self.assertGreaterEqual(len(detail), 6)           # at least the 64-unit crate
        self.assertGreaterEqual(len(structural), 40)      # floor, ceiling, walls, sky shell

    def test_asset_tree(self):
        for rel in ("uo/textures/corvid/404.tga", "uo/maps/mp/cvuo_t.gsc", "uo/scripts/corvid_cvuo_t.shader"):
            self.assertTrue(os.path.exists(f"{self.out}/{rel}"), rel)
        shader = open(f"{self.out}/uo/scripts/corvid_cvuo_t.shader", encoding="latin-1").read()
        self.assertIn("surfaceparm water", shader)
        self.assertIn("skyParms env/foy 512 -", shader)                            # no convertible 2d sky: the stock one


if __name__ == "__main__":
    unittest.main()
