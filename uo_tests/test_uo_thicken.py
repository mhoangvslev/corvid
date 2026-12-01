"""Layer: pure logic + offline conversion. A wall displacement gets a back skin and rim patches on its free edges; edges shared with a neighbouring displacement get none."""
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


def grid_patch(x0=0.0, n=5, size=128.0):
    """A flat n x n patch in the plane y = 0 (a wall facing -y), x from x0, z from 0."""
    p = cod.Patch(texture="m", size=(n, n))
    for i in range(n):
        p.verts.append([cod.PatchVert(vec3(x0 + j * size / (n - 1), 0.0, i * size / (n - 1)), vec2(j, i), vec2(0, 0)) for j in range(n)])
    return p


class Thicken(unittest.TestCase):
    def setUp(self):
        Uo.resetThickening()
        Format.setFormat("uo")

    def tearDown(self):
        Format.setFormat("iw")
        Uo.resetThickening()

    def test_back_skin_is_offset_along_the_normal_and_reversed(self):
        front = grid_patch()
        out = vec3(0, -1, 0)
        sk = Uo.thickenDisplacement(front, 8.0, out)
        self.assertEqual(len(sk), 2)
        f, b = sk
        self.assertTrue(all(abs(v.pos.y) < 1e-4 for row in f.verts for v in row))
        self.assertTrue(all(abs(abs(v.pos.y) - 8.0) < 1e-3 and v.pos.y > 0 for row in b.verts for v in row))      # 8 units behind the wall (+y side)
        # reversed winding: the back skin's normal points the opposite way
        nf = Uo._normals(Uo._grid(f))[2][2]
        nb = Uo._normals(Uo._grid(b))[2][2]
        self.assertLess(float(nf.x * nb.x + nf.y * nb.y + nf.z * nb.z), -0.99)
        self.assertGreater(float(nf.y * out.y), 0.9)                                      # the front faces outward

    def test_four_rims_for_a_lone_patch(self):
        Uo.thickenDisplacement(grid_patch(), 8.0, vec3(0, -1, 0))
        rims = Uo.rimPatches()
        self.assertEqual(len(rims), 4)
        self.assertTrue(all(len(r.verts) == 3 and len(r.verts[0]) == 3 for r in rims))     # front edge, middle, back edge x (corner, middle, corner): the edges of a flat wall are straight
        ys = sorted({round(float(v.pos.y), 3) for r in rims for row in r.verts for v in row})
        self.assertEqual(ys, [0.0, 4.0, 8.0])

    def test_shared_edge_gets_no_rim(self):
        Uo.thickenDisplacement(grid_patch(0.0), 8.0, vec3(0, -1, 0))
        Uo.thickenDisplacement(grid_patch(128.0), 8.0, vec3(0, -1, 0))                    # touches the first along x = 128
        rims = Uo.rimPatches()
        self.assertEqual(len(rims), 6)                                                     # 2 x 4 edges - the shared pair

    def test_huge_rims_are_skipped(self):
        Uo.thickenDisplacement(grid_patch(0.0, size=9000.0), 8.0, vec3(0, -1, 0))
        self.assertEqual(Uo.rimPatches(), [])                                              # > 4096 units: q3map would crash


def wall(x0, y, normal_y, size=128.0, n=5):
    """A flat n x n patch in the plane y = `y` facing normal_y (+-1), x from x0, z 0..size."""
    p = cod.Patch(texture="m", size=(n, n))
    for i in range(n):
        p.verts.append([cod.PatchVert(vec3(x0 + j * size / (n - 1), y, i * size / (n - 1)), vec2(j, i), vec2(0, 0)) for j in range(n)])
    return p


class PerWall(unittest.TestCase):
    """thickness per wall from the gap to the antiparallel displacement behind it (not one flat number)"""

    def test_paired_walls_take_half_the_gap_each(self):
        a, b = wall(0.0, 0.0, -1), wall(0.0, 24.0, +1)                       # a faces -y, b faces +y, 24 units apart
        gaps = Uo.wallGaps([(a, vec3(0, -1, 0)), (b, vec3(0, 1, 0))])
        self.assertEqual([round(g) for g in gaps], [24, 24])
        self.assertEqual(Uo.thicknessFromGap(24.0), 12.0)                     # each skin 12: edge-on 24, as the original wall
        self.assertEqual(Uo.thicknessFromGap(80.0 / 2), 20.0)

    def test_unpaired_gets_the_median_and_far_partners_are_ignored(self):
        a, far = wall(0.0, 0.0, -1), wall(0.0, 120.0, +1)                    # 120 units behind: another building, not this wall's back
        self.assertEqual(Uo.wallGaps([(a, vec3(0, -1, 0)), (far, vec3(0, 1, 0))]), [None, None])
        self.assertEqual(Uo.thicknessFromGap(None), 16.0)
        sideways = wall(500.0, 24.0, +1)                                      # no overlap in the plane
        self.assertEqual(Uo.wallGaps([(a, vec3(0, -1, 0)), (sideways, vec3(0, 1, 0))]), [None, None])

    def test_finish_uses_the_measured_gap_and_the_old_flat_value_fails(self):
        Uo.resetThickening()
        Format.setFormat("uo")
        try:
            a, b = wall(0.0, 0.0, -1), wall(0.0, 24.0, +1)
            Uo.thickenDisplacement(a, 8.0, vec3(0, -1, 0), defer=True)
            Uo.thickenDisplacement(b, 8.0, vec3(0, 1, 0), defer=True)
            out = Uo.finishThickening()
            self.assertEqual([round(j[1], 3) for j in Uo._JOBS], [12.0, 12.0])
            backs = [p for p in out if len(p.verts) == 3 and p.size == (3, 3) and p.subdiv != Uo.RIM_SUBDIVISION]   # flat skins are coarsened to 3x3
            ys = sorted({round(float(v.pos.y), 3) for p in backs for row in p.verts for v in row})
            self.assertEqual(ys, [12.0])                                       # a's back skin at y = +12, b's at 24 - 12 = 12: they meet in the middle
            self.assertNotEqual(ys, [8.0])                                     # negative control: the old flat 8 would give y = 8 and 16
        finally:
            Uo.resetThickening()
            Format.setFormat("iw")


class EndToEnd(unittest.TestCase):
    def test_floor_slab_thickened_when_allowed(self):
        """the test map's displaced floor tile: with the wall limit lifted it becomes front + back skin + 4 rims (6 patches)"""
        from modules.MapExporter import exportMap
        from modules.Progress import Progress
        old = Uo.THICKEN_MAX_ABS_Z
        Uo.THICKEN_MAX_ABS_Z = 2.0
        try:
            with tempfile.TemporaryDirectory() as d:
                out = d.replace("\\", "/")
                for sub in ("map_source", "texture_assets/corvid", "source_data", "model_export/corvid"):
                    os.makedirs(f"{out}/{sub}", exist_ok=True)
                buf = io.StringIO()
                exportMap(make_test_vmf.make_vmf(), [], [], "UO", False, False, "cvuo_t", scale=vec3(1, 1, 1), file=buf, outputDir=out, progress=Progress(on_log=lambda m: None))
                self.assertEqual(buf.getvalue().count("patchDef5"), 6)
        finally:
            Uo.THICKEN_MAX_ABS_Z = old
            Format.setFormat("iw")

    def test_ground_stays_a_single_sheet_by_default(self):
        from modules.MapExporter import exportMap
        from modules.Progress import Progress
        with tempfile.TemporaryDirectory() as d:
            out = d.replace("\\", "/")
            for sub in ("map_source", "texture_assets/corvid", "source_data", "model_export/corvid"):
                os.makedirs(f"{out}/{sub}", exist_ok=True)
            buf = io.StringIO()
            exportMap(make_test_vmf.make_vmf(), [], [], "UO", False, False, "cvuo_t", scale=vec3(1, 1, 1), file=buf, outputDir=out, progress=Progress(on_log=lambda m: None))
            self.assertEqual(buf.getvalue().count("patchDef5"), 1)
        Format.setFormat("iw")


if __name__ == "__main__":
    unittest.main()
