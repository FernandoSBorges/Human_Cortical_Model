"""
bridge_slabs: join two mesh pieces that were split by a flat section boundary.

Typical H01 case: one object (here a soma) is split into slabs at an imaging /
segmentation boundary. Each slab ends in a flat wall and there is a thin empty
gap (~2-3 sections of 33 nm) between the two walls.

What bridge_slabs(lower, upper) does
  1. Removes the two facing walls. Each piece is cut by a plane `inset` nm
     inside its wall, which leaves clean open contours.
  2. Fills the gap. Both open contours are moved onto one plane in the middle
     of the gap. On that plane:
       A = footprint of the lower piece, B = footprint of the upper piece
       A & B  -> no faces: the two pieces are fused there (wall removed)
       A - B  -> flat faces looking up   (top of lower piece not covered)
       B - A  -> flat faces looking down (bottom of upper piece not supported)
     Where the contours cross, the crossing point becomes a shared vertex, so
     the pieces are stitched without cracks.
  3. Small pits that were open to the gap become closed bubbles inside the
     solid, and a few tiny flaps of the decimated surface lose their only
     attachment (the walls). Both are deleted, so the result is one connected
     surface.

The original vertices are kept everywhere except in the thin band (inset +
half the gap) next to the old walls. Assumes the lower piece ends at its top
wall and the upper piece starts at its bottom wall, as slabs split at a
section boundary do.

Decimated EM meshes intersect themselves in many places. Where that happens
right at the joining plane, the input's fold carries over as a few
non-manifold / inconsistently wound edges (a few nm^2 each); the verbose
report lists these counts next to the inputs' own.

Requires numpy, scipy, shapely, trimesh and vtk (all in the NEURD p38 env).
"""
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import MultiLineString
from shapely.ops import unary_union, polygonize
from shapely.geometry.polygon import orient
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkCellArray, vtkPolyLine
from vtkmodules.vtkFiltersGeneral import vtkContourTriangulator
from vtkmodules.util.numpy_support import vtk_to_numpy


# ----------------------------------------------------------------- helpers
def _weld(mesh, decimals=4):
    """Merge coincident vertices, keeping the original coordinates."""
    key = np.round(mesh.vertices, decimals)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    f = np.asarray(inv).reshape(-1)[mesh.faces]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    m = trimesh.Trimesh(mesh.vertices[first], f[ok], process=False)
    m.remove_unreferenced_vertices()
    return m


def _cut(mesh, z, keep):
    """Part of `mesh` below (keep='below') or above the plane z, left open."""
    normal = [0.0, 0.0, -1.0] if keep == "below" else [0.0, 0.0, 1.0]
    m = trimesh.intersections.slice_mesh_plane(
        mesh, plane_normal=normal, plane_origin=[0.0, 0.0, z], cap=False)
    return _weld(m)


def _safe_plane(z_values, z, clearance=0.05):
    """Nudge z so no vertex lies (almost) on the cutting plane."""
    for _ in range(200):
        if np.min(np.abs(z_values - z)) > clearance:
            break
        z += 0.173
    return z


def _open_edges(faces):
    """Directed open edges (as traversed by their only face) and that face."""
    d = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    fid = np.tile(np.arange(len(faces)), 3)
    _, inv, cnt = np.unique(np.sort(d, axis=1), axis=0,
                            return_inverse=True, return_counts=True)
    keep = cnt[np.asarray(inv).reshape(-1)] == 1
    return d[keep], fid[keep]


def _loops(edges):
    """Chain directed edges into closed loops (lists of vertex ids)."""
    nxt = {}
    for u, v in edges:
        if int(u) in nxt:
            raise ValueError("non-manifold vertex on the cutting plane; "
                             "try a slightly different `inset`")
        nxt[int(u)] = int(v)
    loops, seen = [], set()
    for s in list(nxt):
        if s in seen:
            continue
        loop, u = [s], nxt[s]
        seen.add(s)
        while u != s:
            if u in seen or u not in nxt:
                raise ValueError("open contour on the cutting plane; "
                                 "try a slightly different `inset`")
            loop.append(u)
            seen.add(u)
            u = nxt[u]
        loops.append(loop)
    return loops


def _vtk_triangulate(points, rings):
    """VTK contour triangulation of a polygon with holes, without adding
    points. `rings` are lists of indices into `points` (coincident points must
    share one index, which lets VTK handle holes that touch at a point)."""
    pts = vtkPoints()
    pts.SetDataTypeToDouble()
    for x, y in points:
        pts.InsertNextPoint(float(x), float(y), 0.0)
    lines = vtkCellArray()
    for r in rings:
        pl = vtkPolyLine()
        pl.GetPointIds().SetNumberOfIds(len(r) + 1)
        for j, i in enumerate(list(r) + [r[0]]):
            pl.GetPointIds().SetId(j, int(i))
        lines.InsertNextCell(pl)
    pd = vtkPolyData()
    pd.SetPoints(pts)
    pd.SetLines(lines)
    ct = vtkContourTriangulator()
    ct.SetInputData(pd)
    ct.Update()
    polys = vtk_to_numpy(ct.GetOutput().GetPolys().GetData())
    tris = polys.reshape(-1, 4)[:, 1:].astype(int) if polys.size else np.zeros((0, 3), int)
    return tris, ct.GetTriangulationError()


def _triangulate(rings_xy):
    """Triangulate a polygon with holes (exterior ccw first, holes cw) without
    adding points. Returns triangles indexing the concatenated ring points and
    1 if a repair pass was needed: if VTK leaves part of the polygon uncovered,
    that part (polygon boundary minus triangle boundaries) is triangulated too."""
    allp = np.vstack(rings_xy)
    uniq, first, inv = np.unique(allp, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    rings, k = [], 0
    for r in rings_xy:
        rings.append(inv[k:k + len(r)])
        k += len(r)
    tris, err = _vtk_triangulate(uniq, rings)
    if err:
        P = uniq
        area = 0.5 * ((P[tris[:, 1], 0] - P[tris[:, 0], 0]) * (P[tris[:, 2], 1] - P[tris[:, 0], 1])
                      - (P[tris[:, 1], 1] - P[tris[:, 0], 1]) * (P[tris[:, 2], 0] - P[tris[:, 0], 0]))
        tris = tris[area > 0]  # drop inverted / degenerate output
        ring_edges = [(r[j], r[(j + 1) % len(r)]) for r in rings for j in range(len(r))]
        for _ in range(5):
            cnt = {}
            for e in ring_edges:
                cnt[e] = cnt.get(e, 0) + 1
            for t in tris:
                for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    cnt[e] = cnt.get(e, 0) - 1
            miss = []
            for (u, v), c in cnt.items():
                if u < v:
                    net = c - cnt.get((v, u), 0)
                elif (v, u) not in cnt:
                    net = c
                else:
                    continue
                miss += [(u, v)] * net if net > 0 else [(v, u)] * (-net)
            if not miss:
                break
            nxt = {}
            for u, v in miss:
                nxt.setdefault(u, []).append(v)
            extra = []
            while nxt:
                s0 = next(iter(nxt))
                loop, u = [s0], s0
                while u in nxt:
                    v = nxt[u].pop()
                    if not nxt[u]:
                        del nxt[u]
                    if v == s0:
                        break
                    loop.append(v)
                    u = v
                if len(loop) >= 3:
                    t2, _ = _vtk_triangulate(P[loop], [list(range(len(loop)))])
                    if len(t2):
                        extra.append(np.asarray(loop)[t2])
            if not extra:
                break
            tris = np.vstack([tris] + extra)
    return first[tris], int(err != 0)


def _winding_number(tris, p):
    """Generalized winding number of a triangle soup at point p
    (~1 inside, ~0 outside; tolerant to small holes)."""
    a, b, c = tris[:, 0] - p, tris[:, 1] - p, tris[:, 2] - p
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    div = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc
           + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb)
    return np.sum(2.0 * np.arctan2(det, div)) / (4.0 * np.pi)


# --------------------------------------------------------------- main API
def bridge_slabs(mesh_a, mesh_b, inset=40.0, z_join=None,
                 drop_internal_voids=True, min_piece_faces=100, verbose=True):
    """
    Remove the facing walls of two pieces separated by a gap along z, fill the
    gap and return them as one trimesh.Trimesh.

    mesh_a, mesh_b : trimesh.Trimesh, in either order (the lower one is found).
    inset   : depth (nm) of the cut inside each wall. Must be deeper than the
              decimation artifacts of the wall (they reach ~25 nm here).
    z_join  : z of the plane where the pieces are joined (default: middle of
              the gap).
    drop_internal_voids : delete closed bubbles left inside the solid
              (pits that were open to the gap).
    min_piece_faces : loose fragments smaller than this (flaps of the
              decimated surface that hung only on the removed walls) are
              deleted. Larger detached pieces are kept and reported.
    """
    lo, hi = (mesh_a, mesh_b) if mesh_a.bounds[1, 2] <= mesh_b.bounds[1, 2] \
        else (mesh_b, mesh_a)
    z_wall_lo, z_wall_hi = lo.bounds[1, 2], hi.bounds[0, 2]
    if z_wall_hi <= z_wall_lo:
        raise ValueError(
            f"the pieces overlap in z (lower top {z_wall_lo:.0f} >= upper bottom "
            f"{z_wall_hi:.0f}); bridge_slabs only joins pieces stacked along z "
            "with a gap between their walls")
    if verbose and z_wall_hi - z_wall_lo > 500:
        print(f"note: the gap is {z_wall_hi - z_wall_lo:.0f} nm, larger than a "
              "typical section boundary")
    if z_join is None:
        z_join = 0.5 * (z_wall_lo + z_wall_hi)

    lo, hi = lo.copy(), hi.copy()
    for m in (lo, hi):  # both outward-facing
        if m.volume < 0:
            m.invert()

    z_lo = _safe_plane(lo.vertices[:, 2], z_wall_lo - inset)
    z_hi = _safe_plane(hi.vertices[:, 2], z_wall_hi + inset)
    lo_c = _cut(lo, z_lo, keep="below")
    hi_c = _cut(hi, z_hi, keep="above")
    if verbose:
        print(f"walls: lower piece top z={z_wall_lo:.1f}, upper piece bottom "
              f"z={z_wall_hi:.1f} -> gap {z_wall_hi - z_wall_lo:.1f} nm")
        n_rm = len(lo.faces) - len(lo_c.faces) + len(hi.faces) - len(hi_c.faces)
        print(f"cut at z={z_lo:.1f} / z={z_hi:.1f}: removed ~{n_rm} faces "
              f"(both walls + thin side band); joining at z={z_join:.1f}")

    # ---- one vertex/face array; contours moved onto the joining plane
    off = len(lo_c.vertices)
    V = np.vstack([lo_c.vertices, hi_c.vertices])
    F = np.vstack([lo_c.faces, hi_c.faces + off])
    on_lo = np.zeros(len(V), bool)
    on_hi = np.zeros(len(V), bool)
    on_lo[:off] = np.abs(lo_c.vertices[:, 2] - z_lo) < 1e-4
    on_hi[off:] = np.abs(hi_c.vertices[:, 2] - z_hi) < 1e-4
    V[on_lo | on_hi, 2] = z_join

    E, Ef = _open_edges(F)
    plane_lo = on_lo[E].all(1)
    plane_hi = on_hi[E].all(1)
    Ea, Efa = E[plane_lo], Ef[plane_lo]
    Eb, Efb = E[plane_hi], Ef[plane_hi]
    xy = V[:, :2]
    _loops(Ea), _loops(Eb)  # sanity check: contours must be closed

    # ---- planar arrangement of all contour segments (handles contours that
    # cross each other *and* contours that cross themselves, which happens
    # often in decimated meshes)
    seg = np.vstack([Ea, Eb])
    seg_face = np.concatenate([Efa, Efb])
    seg_is_a = np.r_[np.ones(len(Ea), bool), np.zeros(len(Eb), bool)]
    p0, p1 = xy[seg[:, 0]], xy[seg[:, 1]]
    dvec = p1 - p0
    dlen2 = np.maximum((dvec ** 2).sum(1), 1e-30)
    noded = unary_union(MultiLineString([[tuple(a), tuple(b)] for a, b in zip(p0, p1)]))
    faces2d = list(polygonize(noded))

    def seg_dist(c):
        t = np.clip(((c - p0) * dvec).sum(1) / dlen2, 0, 1)
        return np.linalg.norm(p0 + t[:, None] * dvec - c, axis=1), t

    # Signed winding numbers of the two (oriented) contour sets in every face
    # of the arrangement, found by walking from the outside. Contours are
    # oriented as their own mesh faces traverse them, so the cap needed to
    # close the surface is  c = -(w_lower + w_upper):
    #   c = +1 -> cap facing up, c = -1 -> facing down, c = 0 -> fused/empty.
    # Unlike even-odd parity this stays correct where a contour is twisted.
    seg_dir = dvec / np.sqrt(dlen2)[:, None]
    edge_faces = {}  # edge key -> list of (face, dA, dB); face is left of q0->q1
    edge_dirs = {}
    for k, poly in enumerate(faces2d):
        poly = orient(poly, 1.0)  # face lies to the left of every ring edge
        faces2d[k] = poly
        for r in [poly.exterior] + list(poly.interiors):
            c = list(r.coords)
            for q0, q1 in zip(c[:-1], c[1:]):
                key = (q0, q1) if q0 <= q1 else (q1, q0)
                if key not in edge_dirs:
                    d, _ = seg_dist(0.5 * (np.asarray(q0) + np.asarray(q1)))
                    near = np.where(d < max(1e-6, 1.000001 * d.min()))[0]
                    e = np.subtract(key[1], key[0])
                    sg = np.sign(seg_dir[near] @ e).astype(int)
                    edge_dirs[key] = (int(sg[seg_is_a[near]].sum()), int(sg[~seg_is_a[near]].sum()))
                dA, dB = edge_dirs[key]
                if q0 > q1:  # ring runs against the key direction
                    dA, dB = -dA, -dB
                edge_faces.setdefault(key, []).append((k, dA, dB))
    adj = {}
    for key, lst in edge_faces.items():
        if len(lst) == 1:
            lst = lst + [(-1, -lst[0][1], -lst[0][2])]  # outside on the other side
        for f, dA, dB in lst:
            for g, _, _ in lst:
                if g != f:
                    # left face f has winding +1 relative to the right face g
                    adj.setdefault(f, []).append((g, -dA, -dB))
    state = {-1: (0, 0)}
    stack, n_conflict = [-1], 0
    while stack:
        f = stack.pop()
        wa, wb = state[f]
        for g, da, db in adj.get(f, []):
            sg = (wa + da, wb + db)
            if g not in state:
                state[g] = sg
                stack.append(g)
            elif state[g] != sg:
                n_conflict += 1
    coef = {k: -(wa + wb) for k, (wa, wb) in state.items() if k >= 0}
    U = [faces2d[k] for k, c in coef.items() if c > 0]
    D = [faces2d[k] for k, c in coef.items() if c < 0]
    folds = [faces2d[k] for k, c in coef.items() if abs(c) > 1]
    if verbose:
        fused = sum(faces2d[k].area for k, (wa, wb) in state.items()
                    if k >= 0 and wa != 0 and wb != 0 and wa + wb == 0)
        print(f"joining plane: {fused / 1e6:.1f} um^2 fused (wall removed); new flat "
              f"faces: {sum(p.area for p in U) / 1e6:.1f} um^2 on top of the lower piece, "
              f"{sum(p.area for p in D) / 1e6:.1f} um^2 under the upper piece")
        if folds:
            print(f"  {len(folds)} spots where the input surface folds over itself "
                  f"({sum(p.area for p in folds):.0f} nm^2 in total)")
        if n_conflict:
            print(f"  warning: {n_conflict} inconsistent winding steps in the arrangement")

    # ---- map face vertices to mesh vertices; crossings become new vertices
    cont_ids = np.unique(seg.ravel())
    tree = cKDTree(xy[cont_ids])
    new_xy, new_key = [], {}
    splits = {}  # segment index -> list of (t, vertex id)

    def vid(c):
        d, i = tree.query(c)
        if d < 1e-2:  # (within 0.01 nm) an existing contour vertex
            return int(cont_ids[i])
        key = (round(c[0], 5), round(c[1], 5))
        if key in new_key:
            return new_key[key]
        dist, t = seg_dist(c)
        hits = list(np.where(dist < 1e-6)[0])
        if not hits:
            hits = list(np.where(dist < max(1e-2, 1.5 * dist.min()))[0])
        # a point can lie on two *neighbouring* segments only through their
        # shared vertex; keep the closer one so no edge is split twice
        hits.sort(key=lambda h: dist[h])
        chosen = []
        for h in hits:
            if not any(set(seg[h]) & set(seg[g]) for g in chosen):
                chosen.append(h)
        new_id = len(V) + len(new_xy)
        new_xy.append(c)
        new_key[key] = new_id
        for h in chosen:
            splits.setdefault(int(h), []).append((float(t[h]), new_id))
        return new_id

    cap_faces, tri_err = [], 0
    for polys, up in ((U, True), (D, False)):
        for poly in polys:
            rings_xy, rings_id = [], []  # poly already oriented: exterior ccw
            for r in [poly.exterior] + list(poly.interiors):
                c = np.asarray(r.coords)[:-1]
                ids = [vid(q) for q in c]
                keep = [j for j in range(len(ids)) if ids[j] != ids[j - 1]]
                if len(keep) >= 3:
                    rings_xy.append(c[keep])
                    rings_id.extend(ids[j] for j in keep)
            if not rings_xy:
                continue
            t, err = _triangulate(rings_xy)
            tri_err += err
            t = np.asarray(rings_id)[t]
            t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
            cap_faces.append(t if up else t[:, ::-1])

    # ---- split contour faces at crossing points (keeps the mesh crack-free)
    if new_xy:
        V = np.vstack([V, np.column_stack([np.asarray(new_xy),
                                           np.full(len(new_xy), z_join)])])
    drop, fan = [], []
    for s, lst in splits.items():
        u, v = seg[s]
        f = F[seg_face[s]]
        w = [x for x in f if x != u and x != v][0]
        chain = [u] + [i for _, i in sorted(lst)] + [v]
        fan.extend((chain[k], chain[k + 1], w) for k in range(len(chain) - 1))
        drop.append(seg_face[s])
    keep_f = np.ones(len(F), bool)
    keep_f[drop] = False
    parts = [F[keep_f]] + ([np.asarray(fan)] if fan else []) + cap_faces
    merged = trimesh.Trimesh(V, np.vstack(parts), process=False)
    merged.remove_unreferenced_vertices()

    # ---- leftovers: closed bubbles inside the solid (pits that were open to
    # the gap) and tiny loose bits (rim flaps / folds of the decimated surface
    # that were attached only through the removed walls)
    comps = sorted(trimesh.graph.connected_components(
        merged.face_adjacency, nodes=np.arange(len(merged.faces)), min_len=1),
        key=len, reverse=True)
    n_voids = n_debris = 0
    debris_area, kept_big = 0.0, []
    if len(comps) > 1:
        main_tris = merged.triangles[comps[0]]
        keep = [comps[0]]
        for c in comps[1:]:
            probe = merged.triangles_center[c].mean(0)
            if drop_internal_voids and _winding_number(main_tris, probe) > 0.5:
                n_voids += 1
            elif len(c) < min_piece_faces:
                n_debris += 1
                debris_area += merged.area_faces[c].sum()
            else:
                kept_big.append(len(c))
                keep.append(c)
        if len(keep) < len(comps):
            merged = trimesh.Trimesh(merged.vertices, merged.faces[np.concatenate(keep)],
                                     process=False)
            merged.remove_unreferenced_vertices()

    if verbose:
        def _stats(faces):
            d = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
            _, cd = np.unique(d, axis=0, return_counts=True)
            _, cu = np.unique(np.sort(d, axis=1), axis=0, return_counts=True)
            return int((cu == 1).sum()), int((cu > 2).sum()), int((cd > 1).sum())
        o_in, nm_in, sd_in = [x + y for x, y in zip(_stats(lo.faces), _stats(hi.faces))]
        o_out, nm_out, sd_out = _stats(merged.faces)
        n_comp = len(trimesh.graph.connected_components(
            merged.face_adjacency, nodes=np.arange(len(merged.faces)), min_len=1))
        print(f"stitched {len(new_xy)} contour crossings; added "
              f"{sum(len(c) for c in cap_faces)} flat triangles")
        if n_voids:
            print(f"removed {n_voids} closed internal void(s) (pits that opened onto the gap)")
        if n_debris:
            print(f"removed {n_debris} loose fragment(s) < {min_piece_faces} faces "
                  f"({debris_area / 1e6:.3f} um^2 total)")
        if kept_big:
            print(f"WARNING: kept {len(kept_big)} detached piece(s) with {kept_big} faces "
                  "(not enclosed, larger than min_piece_faces)")
        print(f"result: {len(merged.vertices):,} vertices, {len(merged.faces):,} faces, "
              f"{n_comp} connected component(s)")
        print(f"mesh defects (inputs -> result): open edges {o_in} -> {o_out}, "
              f"non-manifold edges {nm_in} -> {nm_out}, flipped-neighbour edges {sd_in} -> {sd_out}")
    return merged
