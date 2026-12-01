"""CoD1 / CoD:UO xmodel writers (bpy-free, stdlib only): the inverse of re/CoD1_ragdoll/xmodel_decode.py.

Three layers:
  1. byte writers for the three compiled files, taking the same dicts the decoders return:
       write_xmodel(m)            <- xmodel_decode.parse_xmodel()          (xmodel/<name>)
       write_xmodelsurfs(s)       <- xmodel_decode.parse_xmodelsurfs()     (xmodelsurfs/<lod name>)
       write_xmodelparts(p)       <- parse_xmodelparts() below             (xmodelparts/<lod0 name>)
     A stock file parsed and written back is byte-identical (tests/test_xmodel_write.py runs every stock file).
  2. geometry helpers: stripify(), bind skeleton from model-space bone matrices (make_parts), vertices from model
     space to bone space (make_surface), collision triangles (coll_tri / make_coll_surfs).
  3. build_model_files(): everything above for a synthetic model -> {relative path: bytes}.

Conventions (XMODEL_FINDINGS.md / XANIM_FINDINGS.md): model space is Z up like Blender (no axis change). A bone matrix is
[X, Y, Z, origin] (rows = bone axes in model space); p_model = p.x*X + p.y*Y + p.z*Z + origin. Triangles in the files are
clockwise seen from the front, so CCW (Blender) triangles are written reversed. UV v is flipped (file v = 1 - Blender v).
"""
import math
import struct

VERSION = 14
MAX_BONES = 128
QSCALE = 1.0 / 32767.0


class WriteError(ValueError):
    pass


def _cstr(s):
    return s.encode('latin1') + b'\0'


# ------------------------------------------------------------------ xmodel
def write_xmodel(m):
    """m: parse_xmodel() dict (lods[i]['index'] 0..2, dist, name, materials). Empty LOD slots are written as {0.0, ''}."""
    out = [struct.pack('<H6f', VERSION, *m['mins'], *m['maxs'])]
    by_index = {l['index']: l for l in m['lods']}
    for i in range(3):
        l = by_index.get(i)
        out.append(struct.pack('<f', l['dist'] if l else 0.0) + _cstr(l['name'] if l else ''))
    out.append(struct.pack('<ii', m['collLod'], len(m['collSurfs'])))
    for c in m['collSurfs']:
        out.append(struct.pack('<i', len(c['tris'])))
        for pl, sv, tv in c['tris']:
            out.append(struct.pack('<12f', *pl, *sv, *tv))
        out.append(struct.pack('<6f3I', *c['mins'], *c['maxs'], c['boneIdx'] & 0xFFFFFFFF, c['contents'], c['surfFlags']))
    for i in range(3):
        l = by_index.get(i)
        if l:
            out.append(struct.pack('<h', len(l['materials'])))
            out.extend(_cstr(x) for x in l['materials'])
    return b''.join(out)


# ------------------------------------------------------------------ xmodelsurfs
def write_xmodelsurfs(s):
    """s: parse_xmodelsurfs() dict. Per surface: tileMode, boneIdx (-1 skinned), strips, verts[{normal,uv,weights}]."""
    out = [struct.pack('<hh', VERSION, len(s['surfaces']))]
    for x in s['surfaces']:
        verts = x['verts']
        bone = x['boneIdx']
        ntris = len(x['tris']) if 'tris' in x else x['numTris']
        out.append(struct.pack('<Bhhhh', x['tileMode'], len(verts), ntris, len(x['strips']), bone))
        if bone == -1:
            nextra = sum(len(v['weights']) - 1 for v in verts)
            nzero = sum(1 for v in verts if len(v['weights']) == 1)
            out.append(struct.pack('<hh', nextra, nzero))
        for st in x['strips']:
            out.append(struct.pack('<B%dH' % len(st), len(st), *st))
        for v in verts:
            out.append(struct.pack('<5f', *v['normal'], *v['uv']))
            if bone == -1:
                (b, off, w), nw = v['weights'][0], len(v['weights']) - 1
                out.append(struct.pack('<hh3f', nw, b, *off))
                if nw:
                    out.append(struct.pack('<f', w))
            else:
                out.append(struct.pack('<3f', *v['weights'][0][1]))
        if bone == -1:
            for v in verts:
                for b, off, w in v['weights'][1:]:
                    out.append(struct.pack('<h4f', b, *off, w))
    return b''.join(out)


# ------------------------------------------------------------------ xmodelparts
def parse_xmodelparts(data):
    """Raw bind skeleton (the decoder lower-cases names; this keeps them byte-exact so write_xmodelparts is lossless).
    {numRoots, bones:[{name, parent, trans, quat (s16 x,y,z), hitMins, hitMaxs, cls}]}; roots have parent -1, trans 0, quat identity."""
    ver, nchild, nroot = struct.unpack_from('<hhh', data, 0)
    if ver != VERSION:
        raise WriteError('xmodelparts version %d' % ver)
    n = nchild + nroot
    bones = [dict(name='', parent=-1, trans=(0.0, 0.0, 0.0), quat=(0, 0, 0), hitMins=None, hitMaxs=None, cls=0)
             for _ in range(n)]
    p = 6
    for i in range(nroot, n):
        bones[i]['parent'] = data[p]
        bones[i]['trans'] = struct.unpack_from('<3f', data, p + 1)
        bones[i]['quat'] = struct.unpack_from('<3h', data, p + 13)
        p += 19
    for b in bones:
        e = data.index(b'\0', p)
        b['name'] = data[p:e].decode('latin1')
        b['hitMins'] = struct.unpack_from('<3f', data, e + 1)
        b['hitMaxs'] = struct.unpack_from('<3f', data, e + 13)
        p = e + 25
    for b in bones:
        b['cls'] = data[p]
        p += 1
    if p != len(data):
        raise WriteError('xmodelparts: %d trailing bytes' % (len(data) - p))
    return dict(numRoots=nroot, bones=bones)


def write_xmodelparts(p):
    bones, nroot = p['bones'], p['numRoots']
    if not (0 < len(bones) < MAX_BONES):
        raise WriteError('xmodelparts: %d bones (1..127 supported)' % len(bones))
    out = [struct.pack('<hhh', VERSION, len(bones) - nroot, nroot)]
    for i, b in enumerate(bones):
        if i >= nroot:
            if not (0 <= b['parent'] < i):
                raise WriteError('bone %d (%s): parent %d must come before it' % (i, b['name'], b['parent']))
            out.append(struct.pack('<B3f3h', b['parent'], *b['trans'], *b['quat']))
    for b in bones:
        out.append(_cstr(b['name']) + struct.pack('<6f', *b['hitMins'], *b['hitMaxs']))
    out.append(bytes(b['cls'] for b in bones))
    return b''.join(out)


# ------------------------------------------------------------------ math (engine conventions, xanim_decode.py)
def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def _qconj(q):
    return (-q[0], -q[1], -q[2], q[3])


def quat_to_axis(q):
    """Engine QuatToAxisMat: rows = images of the X, Y, Z axes."""
    x, y, z, w = q
    s = x * x + y * y + z * z + w * w
    if s == 0.0:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    s = 2.0 / s
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return [[1.0 - (yy + zz), xy + wz, xz - wy],
            [xy - wz, 1.0 - (xx + zz), yz + wx],
            [xz + wy, yz - wx, 1.0 - (xx + yy)]]


def axis_to_quat(rows):
    """Inverse of quat_to_axis for an orthonormal rotation (rows = images of X, Y, Z). Returns unit (x,y,z,w), w >= 0."""
    m = [[rows[c][r] for c in range(3)] for r in range(3)]       # standard column-vector rotation matrix
    t = m[0][0] + m[1][1] + m[2][2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        w, x, y, z = (m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s
    elif m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        w, x, y, z = (m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s
    else:
        s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
        w, x, y, z = (m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s
    q = (x, y, z, w)
    if w < 0:
        q = (-x, -y, -z, -w)
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return tuple(c / n for c in q)


def _sqrt_w(sq):
    r = 0x3FFF0001 - sq
    return int(math.sqrt(r) + 0.5) if r >= 1 else 0


def quantize_quat(q):
    """(x,y,z,w) unit -> s16 (x,y,z) as stored (w >= 0 is implied by the loader) and the quat the loader reconstructs."""
    if q[3] < 0:
        q = tuple(-c for c in q)
    x, y, z = (int(round(c * 32767)) for c in q[:3])
    w = _sqrt_w(x * x + y * y + z * z)
    r = (x * QSCALE, y * QSCALE, z * QSCALE, w * QSCALE)
    n = math.sqrt(sum(c * c for c in r)) or 1.0
    return (x, y, z), tuple(c / n for c in r)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a):
    n = math.sqrt(_dot(a, a))
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-12 else (0.0, 0.0, 0.0)


def to_local(mat, p):
    """model-space point -> bone space (mat = [X, Y, Z, origin], orthonormal)."""
    d = _sub(p, mat[3])
    return (_dot(d, mat[0]), _dot(d, mat[1]), _dot(d, mat[2]))


def to_local_dir(mat, v):
    return (_dot(v, mat[0]), _dot(v, mat[1]), _dot(v, mat[2]))


# ------------------------------------------------------------------ skeleton
def order_bones(parents):
    """Engine order: all roots first, then children, parents before children. Returns (new_order, old->new index).
    new_order[i] = old index of the bone placed at i."""
    n = len(parents)
    roots = [i for i in range(n) if parents[i] < 0]
    done = set(roots)
    order = list(roots)
    pending = [i for i in range(n) if i not in done]
    while pending:
        nxt = [i for i in pending if parents[i] in done]
        if not nxt:
            raise WriteError('bone hierarchy has a cycle')
        order.extend(nxt)
        done.update(nxt)
        pending = [i for i in pending if i not in done]
    return order, {o: i for i, o in enumerate(order)}


def make_parts(bones):
    """bones: [{name, parent (index or -1), matrix [X,Y,Z,origin] model space, hitMins?, hitMaxs?, cls?}] in ENGINE order
    (use order_bones). Roots carry no transform in the file, so their matrix is taken as identity and children are
    expressed relative to the quantised (as the loader sees them) parent. Returns (parts dict, model matrices as the engine
    will rebuild them from the quantised file)."""
    roots = [i for i, b in enumerate(bones) if b['parent'] < 0]
    if roots != list(range(len(roots))):
        raise WriteError('bones must be ordered roots first (order_bones)')
    ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], (0.0, 0.0, 0.0)]
    mq = [None] * len(bones)
    mats = [None] * len(bones)
    out = []
    for i, b in enumerate(bones):
        hm = tuple(b.get('hitMins') or (0.0, 0.0, 0.0))
        hx = tuple(b.get('hitMaxs') or (0.0, 0.0, 0.0))
        rec = dict(name=b['name'], parent=-1, trans=(0.0, 0.0, 0.0), quat=(0, 0, 0), hitMins=hm, hitMaxs=hx,
                   cls=b.get('cls', 0))
        if b['parent'] < 0:
            mq[i] = (0.0, 0.0, 0.0, 1.0)
            mats[i] = ident
        else:
            par = b['parent']
            pm = mats[par]
            m = b['matrix']
            trans = to_local(pm, m[3])
            ql = _qmul(_qconj(mq[par]), axis_to_quat(m[:3]))     # mq[child] = qmul(mq[parent], local)
            raw, qd = quantize_quat(ql)
            rec.update(parent=par, trans=trans, quat=raw)
            mq[i] = _qmul(mq[par], qd)
            rows = quat_to_axis(mq[i])
            mats[i] = [rows[0], rows[1], rows[2],
                       tuple(pm[3][k] + trans[0] * pm[0][k] + trans[1] * pm[1][k] + trans[2] * pm[2][k] for k in range(3))]
        out.append(rec)
    return dict(numRoots=len(roots), bones=out), mats


# ------------------------------------------------------------------ surfaces
def stripify(tris, max_len=255):
    """Triangles (a,b,c) (file winding) -> list of index strips that the engine's strips_to_tris() turns back into these
    triangles (same winding, each possibly rotated cyclically; none lost). Greedy edge walking."""
    edge = {}                      # directed edge (a,b) -> list of (tri id, third vertex) for tri containing a->b
    for t, (a, b, c) in enumerate(tris):
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            edge.setdefault((u, v), []).append((t, w))
    used = [False] * len(tris)
    strips = []
    for t0 in range(len(tris)):
        if used[t0]:
            continue
        used[t0] = True
        a, b, c = tris[t0]
        strip = [a, b, c]
        idx = 1                    # position of the NEXT triangle in the strip (0-based)
        while len(strip) < max_len:
            y, z = strip[-2], strip[-1]
            cand = None
            # even position: tri = (y, z, w); odd: tri = (z, y, w)
            key = (y, z) if idx % 2 == 0 else (z, y)
            for t, w in edge.get(key, ()):
                if not used[t]:
                    cand = (t, w)
                    break
            if cand is None:
                break
            used[cand[0]] = True
            strip.append(cand[1])
            idx += 1
        strips.append(tuple(strip))
    return strips


def strips_tri_count(strips):
    """Triangle count the engine derives (non-degenerate triangles of the strips); equal to header numTris."""
    n = 0
    for st in strips:
        for k in range(len(st) - 2):
            a, b, c = st[k], st[k + 1], st[k + 2]
            n += a != b and b != c and a != c
    return n


def make_surface(verts, tris, mats, tile_mode=0, bone=None, max_weights=4):
    """Build a decoder-style surface dict from model-space data.
    verts: [{pos, normal, uv (Blender v-up: flipped here), weights:[(bone, weight)], offs (optional): {bone: bone-local offset} used instead of the offset computed from pos}] (model space)
    tris: CCW (Blender) triangles (i,j,k) -> written reversed (CoD front faces are clockwise)
    mats: engine-ordered bone matrices (make_parts()[1]).
    bone: force a rigid surface on this bone (all verts), None = decide from the weights."""
    out_verts = []
    bones_used = set()
    for v in verts:
        ws = sorted(((b, w) for b, w in v['weights'] if w > 0), key=lambda x: -x[1])[:max_weights]
        if not ws:
            raise WriteError('vertex without a bone weight')
        tot = sum(w for _, w in ws)
        ws = [(b, w / tot) for b, w in ws]
        bones_used.update(b for b, _ in ws)
        out_verts.append(ws)
    rigid = None
    if bone is not None:
        rigid = bone
    elif len(bones_used) == 1:
        rigid = next(iter(bones_used))
    verts_out = []
    for v, ws in zip(verts, out_verts):
        if rigid is not None:
            ws = [(rigid, 1.0)]
        first = ws[0][0]
        n = _norm(to_local_dir(mats[first], v['normal']))
        offs = v.get('offs') or {}        # {bone: stored bone-local offset}: an imported model keeps the engine's own per-bone offsets (they do not agree on one position), anything else is computed from the position
        entry = dict(normal=n, uv=(float(v['uv'][0]), 1.0 - float(v['uv'][1])),
                     weights=[(b, tuple(offs[b]) if b in offs else to_local(mats[b], v['pos']), w) for b, w in ws])
        verts_out.append(entry)
    if len(verts_out) > 32767:
        raise WriteError('surface has %d vertices (limit 32767)' % len(verts_out))
    ft = [(a, c, b) for a, b, c in tris if a != b and b != c and a != c]
    strips = stripify(ft)
    return dict(tileMode=tile_mode, numVerts=len(verts_out), numTris=strips_tri_count(strips),
                boneIdx=-1 if rigid is None else rigid, strips=strips, tris=ft, verts=verts_out)


def tile_mode_for(verts):
    """0 when all UVs are inside [0,1] (stock rule: 0 for every in-range surface, 1/2 when UVs tile; which bit is U or V is
    unverified, XMODEL_FINDINGS.md section 7), else 1 (best known guess)."""
    return 0 if all(-1e-4 <= c <= 1.0001 for v in verts for c in v['uv']) else 1


# ------------------------------------------------------------------ collision
def coll_tri(a, b, c):
    """Collision record (plane4, svec4, tvec4) for triangle a,b,c. plane = unit normal + dist, normal = (c-a)x(b-a) (front = clockwise);
    svec/tvec = barycentric coordinates u (0 at a, 1 at b) and v (0 at a, 1 at c) as 4-vectors (verified against the stock
    models by tests/test_xmodel_write.py: reconstructing the vertices from stock records and re-deriving matches)."""
    e1, e2 = _sub(b, a), _sub(c, a)
    n = _norm(_cross(e2, e1))            # stock: clockwise triangles (CoD winding), normal toward the front
    d = _dot(n, a)
    nxe2, e1xn = _cross(n, e2), _cross(e1, n)
    ku = _dot(e1, nxe2)
    kv = _dot(e2, e1xn)
    gu = tuple(x / ku for x in nxe2) if abs(ku) > 1e-12 else (0.0, 0.0, 0.0)
    gv = tuple(x / kv for x in e1xn) if abs(kv) > 1e-12 else (0.0, 0.0, 0.0)
    return ((n[0], n[1], n[2], d), (gu[0], gu[1], gu[2], -_dot(gu, a)), (gv[0], gv[1], gv[2], -_dot(gv, a)))


def make_coll_surfs(groups, contents=1, surf_flags=0x1500000):
    """groups: {bone index: [(a,b,c) CoD-wound triangles in that bone's space]} -> collSurfs list (decoder dicts)."""
    out = []
    for bone, tris in sorted(groups.items()):
        if not tris:
            continue
        pts = [p for t in tris for p in t]
        out.append(dict(tris=[coll_tri(*t) for t in tris],
                        mins=tuple(min(p[k] for p in pts) for k in range(3)),
                        maxs=tuple(max(p[k] for p in pts) for k in range(3)),
                        boneIdx=bone, contents=contents, surfFlags=surf_flags))
    return out


# ------------------------------------------------------------------ whole model
def build_model_files(name, bones, lods, coll_lod=-1, coll_groups=None, contents=1, surf_flags=0x1500000, bounds=None, zero_bind_offsets=False, bind_quats=None):
    """Synthetic model -> {'xmodel/<name>': bytes, 'xmodelparts/<lod0>': bytes, 'xmodelsurfs/<lod>': bytes ...}.
    bones: [{name, parent, matrix, hitMins?, hitMaxs?, cls?}] in engine order (roots first).
    lods: up to 3 of {name, dist, materials:[str], surfaces:[make_surface() dicts]}; LOD 0 name is also the xmodelparts name.
    coll_groups: {bone: [CoD-wound tris in bone space]} stored when coll_lod >= 0.
    bounds: (mins, maxs) or None = cube of +-radius over all vertices (stock convention).
    zero_bind_offsets: write every bone translation of xmodelparts as 0 while the vertex offsets stay computed against the TRUE bone matrices: what the UO compiler does for the types `viewmodel` and
    `viewhands` (xmodel.dll writeBoneTrans = false; the arm layout then comes from the clips' translation tracks). authored_bind.py recovers the true pose from such a file.
    bind_quats: {bone name (lower case): raw xmodelparts quat} written as the bone's BIND rotation instead of the one of its matrix, while the vertex offsets stay computed against the matrices. The engine takes the
    bind rotation for every bone a clip does not key (the Colt ADS clips key no arm or finger bone at all), so a model whose mesh was authored in another pose than the clips expect (the remodelled hands: open
    neutral mesh, stock grip clips) passes the pose of the stock model here and the mesh still deforms from its own bind to it."""
    if not 1 <= len(lods) <= 3:
        raise WriteError('1..3 LODs')
    parts, mats = make_parts(bones)
    if zero_bind_offsets:
        for rec in parts['bones']:
            rec['trans'] = (0.0, 0.0, 0.0)
    for rec in parts['bones']:
        q = (bind_quats or {}).get(rec['name'].lower())
        if q is not None and rec['parent'] >= 0:
            rec['quat'] = tuple(q)
    lo, hi = [1e30] * 3, [-1e30] * 3
    for l in lods:
        if len(l['materials']) != len(l['surfaces']):
            raise WriteError('lod %s: %d materials for %d surfaces' % (l['name'], len(l['materials']), len(l['surfaces'])))
        for s in l['surfaces']:
            for v in s['verts']:
                for b, off, w in v['weights']:
                    p = tuple(sum(off[i] * mats[b][i][k] for i in range(3)) + mats[b][3][k] for k in range(3))
                    for k in range(3):
                        lo[k] = min(lo[k], p[k])
                        hi[k] = max(hi[k], p[k])
    if bounds is None:
        r = max([abs(c) for c in lo + hi] + [0.0])
        bounds = ((-r,) * 3, (r,) * 3)
    names = [l['name'] for l in lods]
    if len(set(n.lower() for n in names)) != len(names):
        raise WriteError('LOD names must differ')
    m = dict(mins=bounds[0], maxs=bounds[1], collLod=coll_lod,
             collSurfs=make_coll_surfs(coll_groups or {}, contents, surf_flags) if coll_lod >= 0 else [],
             lods=[dict(index=i, dist=l['dist'], name=l['name'], materials=list(l['materials'])) for i, l in enumerate(lods)])
    files = {'xmodel/' + name: write_xmodel(m), 'xmodelparts/' + lods[0]['name']: write_xmodelparts(parts)}
    for l in lods:
        files['xmodelsurfs/' + l['name']] = write_xmodelsurfs(dict(surfaces=l['surfaces']))
    return files
