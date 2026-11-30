"""Layer: pure logic. The q3 texdef fitted for a UO brush face reproduces the Source UVs (checked against a port of q3map's QuakeTextureVecs)."""
import math, os, random, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from glm import vec2, vec3
from modules.UV import fit_uvs_q3, q3_texcoords, _texture_axes


class Q3Fit(unittest.TestCase):
    def test_roundtrip(self):
        rnd = random.Random(1)
        for n in (vec3(0, 0, 1), vec3(1, 0, 0), vec3(0, -1, 0), vec3(0, 0, -1), vec3(-1, 0, 0), vec3(0, 1, 0)):
            sv, tv, _, _ = _texture_axes(n)
            for _ in range(20):
                th = rnd.uniform(0, 6.28)
                su = rnd.uniform(.5, 3) / 512
                sy = rnd.uniform(.5, 3) / 256 * rnd.choice([1, -1])
                def uv(p):
                    a = p[sv] * math.cos(th) + p[tv] * math.sin(th)
                    b = -p[sv] * math.sin(th) + p[tv] * math.cos(th)
                    return vec2(a * su + .3, b * sy + .1)
                pts = [vec3(*(rnd.uniform(-500, 500) for _ in range(3))) for _ in range(6)]
                uvs = [uv(p) for p in pts]
                prm = fit_uvs_q3(pts, uvs, n, (512, 256))
                for p, u in zip(pts, uvs):
                    s, t = q3_texcoords(p, prm, n, (512, 256))
                    self.assertAlmostEqual((s - u.x + .5) % 1 - .5, 0, delta=2e-3, msg=(n, prm))
                    self.assertAlmostEqual((t - u.y + .5) % 1 - .5, 0, delta=2e-3, msg=(n, prm))

    def test_degenerate_falls_back(self):
        self.assertEqual(fit_uvs_q3([vec3(0, 0, 0)], [vec2(0, 0)], vec3(0, 0, 1), (64, 64)), (0.0, 0.0, 0.0, 0.25, 0.25))


if __name__ == "__main__":
    unittest.main()
