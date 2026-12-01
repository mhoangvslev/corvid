"""Layer: pure logic. A synthetic Source-style mesh becomes the three UO xmodel files (no Source content needed), names stay short and unique, and the
prop placement honours the model status. Real MDL conversion is exercised by the Dunkirk run (see UO_TARGET.md)."""
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from glm import vec3
from modules import UoModels, Uo
from modules import uo_xmodel_write as W


def cube_extract(side=32.0, nmat=2):
    h = side / 2
    p = [(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0), (-h, -h, side), (h, -h, side), (h, h, side), (-h, h, side)]
    quads = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    surfaces = {}
    for qi, q in enumerate(quads):
        verts, tris = surfaces.setdefault(qi % nmat, ([], []))
        base = len(verts)
        for k, i in enumerate(q):
            verts.append((p[i], (0.0, 0.0, 1.0), (k in (1, 2) and 1.0 or 0.0, k in (2, 3) and 1.0 or 0.0)))
        tris += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return {"name": "cube", "mats": ["matA", "matB"], "surfaces": surfaces, "mins": (-h, -h, 0), "maxs": (h, h, side)}


class Models(unittest.TestCase):
    def test_names_short_and_unique(self):
        a = UoModels.modelName("models/italy/prop_italian_window_small.mdl")
        b = UoModels.modelName("models/other/prop_italian_window_small.mdl")
        self.assertNotEqual(a, b)
        self.assertLessEqual(len("xmodel/" + a), 63)
        self.assertLessEqual(len("xmodelparts/" + a), 63)
        self.assertEqual(a, UoModels.modelName("models/italy/prop_italian_window_small.mdl"))

    def test_files(self):
        files = UoModels.modelFiles(cube_extract(), "cv_test", lambda m: f"corvid/{m}.tga")
        self.assertEqual(sorted(files), ["xmodel/cv_test", "xmodelparts/cv_test", "xmodelsurfs/cv_test"])
        xm = files["xmodel/cv_test"]
        self.assertEqual(struct.unpack_from("<H", xm, 0)[0], 14)                          # xmodel version
        self.assertIn(b"corvid/matA.tga\0corvid/matB.tga\0", xm)                          # materials of LOD 0, one per surface
        self.assertEqual(struct.unpack_from("<hh", files["xmodelsurfs/cv_test"], 0), (14, 2))   # version, 2 surfaces (one per material)
        parts = W.parse_xmodelparts(files["xmodelparts/cv_test"])
        self.assertEqual([b["name"] for b in parts["bones"]], ["tag_origin"])
        mins = struct.unpack_from("<6f", xm, 2)
        self.assertAlmostEqual(mins[2], 0.0)                                              # bounds: the mesh's own box
        self.assertAlmostEqual(mins[5], 32.0)

    def test_big_surface_is_split(self):
        n = 12000
        verts = [((float(i % 100), float(i // 100), 0.0), (0.0, 0.0, 1.0), (0.0, 0.0)) for i in range(n * 3)]
        tris = [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(n)]               # 36000 vertices > 32767
        ex = {"name": "big", "mats": ["m"], "surfaces": {0: (verts, tris)}, "mins": (0, 0, 0), "maxs": (100, 360, 1)}
        files = UoModels.modelFiles(ex, "cv_big", lambda m: "corvid/m.tga")
        self.assertEqual(struct.unpack_from("<hh", files["xmodelsurfs/cv_big"], 0)[1], 2)

    def test_prop_placement(self):
        report = {"models/a.mdl": {"name": "cv_aaaa_a", "status": "converted"}, "models/b.mdl": {"name": "cv_bbbb_b", "status": "skipped"}}
        placed = [0]
        e = Uo.convertPropUo({"classname": "prop_static", "model": "models/a.mdl", "origin": "10 20 30", "angles": "0 90 0"}, report, vec3(1, 1, 1), placed, 10)
        self.assertEqual(e["model"], "xmodel/cv_aaaa_a")
        self.assertEqual(e["classname"], "misc_model")
        self.assertNotIn("targetname", e.properties)                                         # no targetname: renderer only, no collision
        self.assertIsNone(Uo.convertPropUo({"classname": "prop_static", "model": "models/b.mdl", "origin": "0 0 0"}, report, vec3(1, 1, 1), placed, 10))
        self.assertIsNone(Uo.convertPropUo({"classname": "prop_static", "model": "models/a.mdl", "origin": "0 0 0"}, report, vec3(1, 1, 1), [10], 10))   # instance cap
        s = Uo.convertPropUo({"classname": "prop_static", "model": "models/a.mdl", "origin": "0 0 0", "uniformscale": "2"}, report, vec3(1, 1, 1), placed, 10)
        self.assertEqual(s["modelscale"], "2")


class Ranking(unittest.TestCase):
    def test_biggest_instances_survive_the_cap(self):
        report = {"models/big.mdl": {"status": "converted", "extent": 100.0}, "models/small.mdl": {"status": "converted", "extent": 20.0},
                  "models/skipped.mdl": {"status": "skipped", "extent": 500.0}}
        ents = [{"classname": "prop_static", "model": "models/small.mdl"} for _ in range(5)] +                [{"classname": "prop_static", "model": "models/big.mdl"} for _ in range(3)] + [{"classname": "prop_static", "model": "models/skipped.mdl"}]
        keep = Uo.rankInstances(ents, report, 4)
        self.assertEqual(len(keep), 4)
        self.assertTrue(all(id(e) in keep for e in ents[5:8]))              # the three big ones
        self.assertFalse(id(ents[8]) in keep)                              # a skipped model is never placed
        scaled = [{"classname": "prop_static", "model": "models/small.mdl", "uniformscale": "10"}] + ents[:5] + ents[5:6]
        self.assertTrue(id(scaled[0]) in Uo.rankInstances(scaled, report, 2))   # the entity's own scale counts


if __name__ == "__main__":
    unittest.main()
