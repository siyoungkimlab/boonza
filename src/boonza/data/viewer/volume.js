// A density map as a surface: where a grid of numbers crosses a level.
//
// The grid is values[(i * ny + j) * nz + k] at origin + i d0 + j d1 + k d2 (the last
// axis fastest, as a .dx file has it; the steps need not be along x, y and z, nor
// equal).  The surface is triangulated by marching tetrahedra, as the molecular
// surface is (surface.js): a vertex on each grid edge the level falls on, shared by
// its triangles, its normal the field's gradient.

// the six tetrahedra of a cube, by its corners (4i + 2j + k)
const TETS = [[0, 5, 1, 7], [0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7]];

// { position, normal, index, grid }: the surface around the points at or above
// ``level`` (at or below minus it when ``below``: the other sign of a map of both).  ``grid``
// has each vertex in steps of the grid, which wireframe() reads.
export function isosurface(values, counts, origin, delta, level, below = false) {
  const [nx, ny, nz] = counts, N = nx * ny * nz;
  const s = below ? -1 : 1, L = level;
  const f = p => { const v = s * values[p]; return v === v ? v : -Infinity; };  // nothing where it is not a number
  const position = [], normal = [], grid = [], index = [];
  if (nx < 2 || ny < 2 || nz < 2) return pack(position, normal, grid, index);
  // normals: the gradient in steps of the grid, turned by the inverse transpose of
  // the steps (rows d0, d1, d2), and pointing out, down the field
  const [a, b, c] = delta;
  const det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
  const inv = [[b[1] * c[2] - b[2] * c[1], a[2] * c[1] - a[1] * c[2], a[1] * b[2] - a[2] * b[1]],
               [b[2] * c[0] - b[0] * c[2], a[0] * c[2] - a[2] * c[0], a[2] * b[0] - a[0] * b[2]],
               [b[0] * c[1] - b[1] * c[0], a[1] * c[0] - a[0] * c[1], a[0] * b[1] - a[1] * b[0]]]
    .map(row => row.map(x => x / (det || 1)));  // fmt: skip
  const SY = nz, SX = ny * nz;
  const ijk = p => [Math.floor(p / SX), Math.floor(p / SY) % ny, p % nz];
  const finite = p => { const v = f(p); return v === -Infinity ? L - 1 : v; };
  const gradient = ([i, j, k], p) => [
    finite(i + 1 < nx ? p + SX : p) - finite(i > 0 ? p - SX : p),
    finite(j + 1 < ny ? p + SY : p) - finite(j > 0 ? p - SY : p),
    finite(k + 1 < nz ? p + 1 : p) - finite(k > 0 ? p - 1 : p)];
  const edges = new Map();
  const vertex = (p, q) => {
    const key = p < q ? p * N + q : q * N + p;
    let v = edges.get(key);
    if (v !== undefined) return v;
    const fp = finite(p), fq = finite(q), t = fp === fq ? 0.5 : Math.min(1, Math.max(0, (L - fp) / (fq - fp)));
    const P = ijk(p), Q = ijk(q), gp = gradient(P, p), gq = gradient(Q, q);
    const g = [0, 1, 2].map(d => P[d] + t * (Q[d] - P[d])), dg = [0, 1, 2].map(d => gp[d] + t * (gq[d] - gp[d]));
    v = position.length / 3;
    for (let d = 0; d < 3; d++) {
      position.push(origin[d] + g[0] * a[d] + g[1] * b[d] + g[2] * c[d]);
      normal.push(-(inv[d][0] * dg[0] + inv[d][1] * dg[1] + inv[d][2] * dg[2]));
    }
    grid.push(g[0], g[1], g[2]);
    edges.set(key, v);
    return v;
  };
  // triangles wound so they face the way their vertices' normals point
  const orient = (u, v, w) => {
    const e1 = [0, 1, 2].map(d => position[3 * v + d] - position[3 * u + d]);
    const e2 = [0, 1, 2].map(d => position[3 * w + d] - position[3 * u + d]);
    const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    let dot = 0;
    for (const x of [u, v, w]) for (let d = 0; d < 3; d++) dot += n[d] * normal[3 * x + d];
    if (dot >= 0) index.push(u, v, w); else index.push(u, w, v);
  };
  const OFF = [0, 1, SY, SY + 1, SX, SX + 1, SX + SY, SX + SY + 1];
  const cube = new Int32Array(8), ins = [], out = [];
  for (let i = 0; i < nx - 1; i++) for (let j = 0; j < ny - 1; j++) for (let k = 0; k < nz - 1; k++) {
    const base = (i * ny + j) * nz + k;
    let inside = 0;
    for (let n = 0; n < 8; n++) {
      cube[n] = base + OFF[n];
      if (f(cube[n]) >= L) inside++;
    }
    if (inside === 0 || inside === 8) continue;
    for (const tet of TETS) {
      ins.length = out.length = 0;
      for (const n of tet) (f(cube[n]) >= L ? ins : out).push(cube[n]);
      if (ins.length === 0 || ins.length === 4) continue;
      if (ins.length === 2) {
        const q = [vertex(ins[0], out[0]), vertex(ins[0], out[1]), vertex(ins[1], out[1]), vertex(ins[1], out[0])];
        orient(q[0], q[1], q[2]);
        orient(q[0], q[2], q[3]);
      } else {
        const [one, rest] = ins.length === 1 ? [ins[0], out] : [out[0], ins];
        orient(vertex(one, rest[0]), vertex(one, rest[1]), vertex(one, rest[2]));
      }
    }
  }
  return pack(position, normal, grid, index);
}

function pack(position, normal, grid, index) {
  return { position: new Float32Array(position), normal: new Float32Array(normal), grid: new Float32Array(grid),
           index: new Uint32Array(index) };  // fmt: skip
}

// The surface as a mesh of lines: where it cuts the planes of the grid, which is the
// chicken wire a crystallographer's map is drawn as.  Every edge of every triangle
// would be several times as many lines, most of them the diagonals the tetrahedra
// happen to have, and say nothing more.  Returns the lines' end points, flat, and the
// vertex each one is (to colour a line as the surface is coloured there).
export function wireframe(mesh) {
  const { position, grid, index } = mesh, lines = [], ends = [], seen = new Set(), nv = position.length / 3;
  const whole = x => Math.abs(x - Math.round(x)) < 1e-4;
  const inPlane = (u, v) => {
    for (let d = 0; d < 3; d++) {
      const x = grid[3 * u + d];
      if (whole(x) && Math.abs(x - grid[3 * v + d]) < 1e-4) return true;
    }
    return false;
  };
  for (let t = 0; t < index.length; t += 3) {
    for (let e = 0; e < 3; e++) {
      const u = index[t + e], v = index[t + (e + 1) % 3], key = u < v ? u * nv + v : v * nv + u;
      if (seen.has(key) || !inPlane(u, v)) continue;
      seen.add(key);
      lines.push(position[3 * u], position[3 * u + 1], position[3 * u + 2], position[3 * v], position[3 * v + 1], position[3 * v + 2]);
      ends.push(u, v);
    }
  }
  return { position: new Float32Array(lines), vertex: new Uint32Array(ends) };
}

// How high the map gets just inside the surface, at each of its vertices: the largest
// value within ``reach`` grid steps (the smallest when ``below``: the other sign's
// surface).  On the surface itself the map is the level everywhere, which says nothing;
// this says which of the blobs drawn at that level is a peak and which a shoulder.
export function peaks(values, counts, mesh, reach = 3, below = false) {
  const [nx, ny, nz] = counts, g = mesh.grid, out = new Float32Array(g.length / 3);
  for (let v = 0; v < out.length; v++) {
    const ci = Math.round(g[3 * v]), cj = Math.round(g[3 * v + 1]), ck = Math.round(g[3 * v + 2]);
    let best = -Infinity;
    for (let i = Math.max(0, ci - reach); i <= Math.min(nx - 1, ci + reach); i++) {
      for (let j = Math.max(0, cj - reach); j <= Math.min(ny - 1, cj + reach); j++) {
        const row = (i * ny + j) * nz;
        for (let k = Math.max(0, ck - reach); k <= Math.min(nz - 1, ck + reach); k++) {
          const x = below ? -values[row + k] : values[row + k];
          if (x > best) best = x;
        }
      }
    }
    out[v] = best;
  }
  return out;
}

// cold to hot, t from 0 to 1: blue, cyan, yellow, red
const HEAT = [[0.16, 0.32, 0.95], [0.1, 0.8, 0.9], [1, 0.9, 0.15], [0.92, 0.15, 0.12]];
export function heat(t) {
  const x = Math.min(1, Math.max(0, t)) * (HEAT.length - 1), k = Math.min(HEAT.length - 2, Math.floor(x)), f = x - k;
  return [0, 1, 2].map(d => HEAT[k][d] + f * (HEAT[k + 1][d] - HEAT[k][d]));
}

// the eight corners of a map's grid, flat: what the view frames when a map is all there is
export function corners(counts, origin, delta) {
  const out = [];
  for (let n = 0; n < 8; n++) {
    const g = [n & 4 ? counts[0] - 1 : 0, n & 2 ? counts[1] - 1 : 0, n & 1 ? counts[2] - 1 : 0];
    for (let d = 0; d < 3; d++) out.push(origin[d] + g[0] * delta[0][d] + g[1] * delta[1][d] + g[2] * delta[2][d]);
  }
  return out;
}
