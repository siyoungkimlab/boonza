// A density map as a surface: where a grid of numbers crosses a level.
//
// The grid is values[(i * ny + j) * nz + k] at origin + i d0 + j d1 + k d2 (the last
// axis fastest, as a .dx file has it; the steps need not be along x, y and z, nor
// equal).  The surface is triangulated by marching tetrahedra, as the molecular
// surface is (surface.js): a vertex on each grid edge the level falls on, shared by
// its triangles, its normal the field's gradient.
//
// The level is moved by a slider, so this is made to be quick: the grid is kept in
// blocks whose lowest and highest values are known (blocks()), and a block the level
// does not pass through is not looked into -- most of a map, at any level; nothing
// is allocated for a vertex or a triangle; and while the slider is held the surface
// can be found on every second or fourth point (``step``), which is an eighth or a
// sixty-fourth of the work, the whole grid being read once it is let go.

// the six tetrahedra of a cube, by its corners (4i + 2j + k), flat
const TETS = new Uint8Array([0, 5, 1, 7, 0, 1, 3, 7, 0, 3, 2, 7, 0, 2, 6, 7, 0, 6, 4, 7, 0, 4, 5, 7]);

// The lowest and highest value in each block of ``size`` cells a side (a block's
// points include the next block's first, so every cell is inside one block), and
// whether it holds something that is not a number.
export function blocks(values, counts, size = 8) {
  const [nx, ny, nz] = counts;
  const bx = Math.max(1, Math.ceil((nx - 1) / size)), by = Math.max(1, Math.ceil((ny - 1) / size)), bz = Math.max(1, Math.ceil((nz - 1) / size));
  const lo = new Float32Array(bx * by * bz).fill(Infinity), hi = new Float32Array(bx * by * bz).fill(-Infinity);
  const holes = new Uint8Array(bx * by * bz);
  for (let bi = 0; bi < bx; bi++) for (let bj = 0; bj < by; bj++) for (let bk = 0; bk < bz; bk++) {
    const b = (bi * by + bj) * bz + bk;
    const i1 = Math.min(nx - 1, (bi + 1) * size), j1 = Math.min(ny - 1, (bj + 1) * size), k1 = Math.min(nz - 1, (bk + 1) * size);
    let low = Infinity, high = -Infinity, hole = 0;
    for (let i = bi * size; i <= i1; i++) for (let j = bj * size; j <= j1; j++) {
      const row = (i * ny + j) * nz;
      for (let k = bk * size; k <= k1; k++) {
        const v = values[row + k];
        if (v !== v) hole = 1;
        else { if (v < low) low = v; if (v > high) high = v; }
      }
    }
    lo[b] = low; hi[b] = high; holes[b] = hole;
  }
  return { size, bx, by, bz, lo, hi, holes };
}

// an array that grows as it is pushed to
class Grown {
  constructor(Kind, room) { this.Kind = Kind; this.data = new Kind(room); this.length = 0; }
  room(more) {
    if (this.length + more <= this.data.length) return;
    const data = new this.Kind(Math.max(2 * this.data.length, this.length + more));
    data.set(this.data.subarray(0, this.length));
    this.data = data;
  }
  done() { return this.data.slice(0, this.length); }
}

// whole numbers (>= 0) to whole numbers, in two arrays: what a vertex or a line is found by
class Lookup {
  constructor(room = 1 << 12) { this.keys = new Int32Array(room).fill(-1); this.values = new Int32Array(room); this.count = 0; }
  // where ``key`` is, or the empty place it would go (told apart by keys[slot] === key)
  slot(key) {
    const keys = this.keys, mask = keys.length - 1;
    let at = this.first(key);
    while (keys[at] !== -1 && keys[at] !== key) at = at + 1 & mask;
    return at;
  }
  put(at, key, value) {
    this.keys[at] = key; this.values[at] = value;
    if (++this.count * 2 > this.keys.length) this.grow();
  }
  // where a search for ``key`` starts: the places after it are tried in turn
  first(key) { return Math.imul(key, 0x9e3779b1) >>> 0 & this.keys.length - 1; }
  grow() {
    const keys = this.keys, values = this.values;
    this.keys = new Int32Array(2 * keys.length).fill(-1); this.values = new Int32Array(2 * keys.length);
    const mask = this.keys.length - 1;
    for (let n = 0; n < keys.length; n++) {
      if (keys[n] === -1) continue;
      let at = this.first(keys[n]);  // the next empty place: a key may be kept more than once (wireframe)
      while (this.keys[at] !== -1) at = at + 1 & mask;
      this.keys[at] = keys[n]; this.values[at] = values[n];
    }
  }
}

// { position, normal, index, grid, step }: the surface around the points at or above
// ``level`` (at or below minus it when ``below``: the other sign of a map of both).  ``grid``
// has each vertex in steps of the grid, which wireframe() reads.  ``step`` reads every
// such point of the grid (a coarser surface, sooner); ``known`` is blocks() of the
// grid, where it has been worked out.
export function isosurface(values, counts, origin, delta, level, below = false, { step = 1, known = null } = {}) {
  const [nx, ny, nz] = counts, L = level, sign = below ? -1 : 1, st = Math.max(1, Math.round(step));
  const position = new Grown(Float32Array, 3 << 12), normal = new Grown(Float32Array, 3 << 12);
  const grid = new Grown(Float32Array, 3 << 12), index = new Grown(Uint32Array, 3 << 13);
  const done = () => ({ position: position.done(), normal: normal.done(), grid: grid.done(), index: index.done(), step: st });
  if (nx <= st || ny <= st || nz <= st) return done();
  // normals: the gradient in steps of the grid, turned by the inverse transpose of
  // the steps (rows d0, d1, d2), and pointing out, down the field
  const [a, b, c] = delta;
  const det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
  const inv = [b[1] * c[2] - b[2] * c[1], a[2] * c[1] - a[1] * c[2], a[1] * b[2] - a[2] * b[1],
               b[2] * c[0] - b[0] * c[2], a[0] * c[2] - a[2] * c[0], a[2] * b[0] - a[0] * b[2],
               b[0] * c[1] - b[1] * c[0], a[1] * c[0] - a[0] * c[1], a[0] * b[1] - a[1] * b[0]]
    .map(x => x / (det || 1));  // fmt: skip
  const SY = nz, SX = ny * nz, SXs = SX * st, SYs = SY * st;
  // the field: the map, or minus it; under the level where it is not a number
  const f = p => { const v = values[p]; return v === v ? sign * v : L - 1; };
  // the last point a cell may start at, on each axis
  const li = nx - 1 - st, lj = ny - 1 - st, lk = nz - 1 - st;
  const found = new Lookup(), cv = new Float64Array(8), G = new Float64Array(6);
  // the gradient at point (i, j, k), index p, into G from ``at``
  const gradient = (i, j, k, p, at) => {
    G[at] = f(i + st < nx ? p + SXs : p) - f(i >= st ? p - SXs : p);
    G[at + 1] = f(j + st < ny ? p + SYs : p) - f(j >= st ? p - SYs : p);
    G[at + 2] = f(k + st < nz ? p + st : p) - f(k >= st ? p - st : p);
  };
  let ci = 0, cj = 0, ck = 0, base = 0;  // the cell being cut
  // the vertex on the edge between corners m and n of the cell (m's bits are among n's
  // or the other way round: the tetrahedra have no other edge), made once
  const vertex = (m, n) => {
    if (m > n) { const t = m; m = n; n = t; }
    const p = base + (m & 4 ? SXs : 0) + (m & 2 ? SYs : 0) + (m & 1 ? st : 0), key = p * 8 + (n ^ m);
    const at = found.slot(key);
    if (found.keys[at] === key) return found.values[at];
    const fp = cv[m], fq = cv[n], t = fp === fq ? 0.5 : Math.min(1, Math.max(0, (L - fp) / (fq - fp)));
    const pi = ci + (m & 4 ? st : 0), pj = cj + (m & 2 ? st : 0), pk = ck + (m & 1 ? st : 0), d = n ^ m;
    const qi = pi + (d & 4 ? st : 0), qj = pj + (d & 2 ? st : 0), qk = pk + (d & 1 ? st : 0);
    gradient(pi, pj, pk, p, 0);
    gradient(qi, qj, qk, p + (d & 4 ? SXs : 0) + (d & 2 ? SYs : 0) + (d & 1 ? st : 0), 3);
    const gi = pi + t * (qi - pi), gj = pj + t * (qj - pj), gk = pk + t * (qk - pk);
    const di = G[0] + t * (G[3] - G[0]), dj = G[1] + t * (G[4] - G[1]), dk = G[2] + t * (G[5] - G[2]);
    const v = position.length / 3;
    position.room(3); normal.room(3); grid.room(3);
    const P = position.data, Nn = normal.data, Gd = grid.data, o = position.length;
    for (let x = 0; x < 3; x++) {
      P[o + x] = origin[x] + gi * a[x] + gj * b[x] + gk * c[x];
      Nn[o + x] = -(inv[3 * x] * di + inv[3 * x + 1] * dj + inv[3 * x + 2] * dk);
    }
    Gd[o] = gi; Gd[o + 1] = gj; Gd[o + 2] = gk;
    position.length = normal.length = grid.length = o + 3;
    found.put(at, key, v);
    return v;
  };
  // a triangle, wound so it faces the way its vertices' normals point
  const triangle = (u, v, w) => {
    const P = position.data, Nn = normal.data, u3 = 3 * u, v3 = 3 * v, w3 = 3 * w;
    const ax = P[v3] - P[u3], ay = P[v3 + 1] - P[u3 + 1], az = P[v3 + 2] - P[u3 + 2];
    const bx = P[w3] - P[u3], by = P[w3 + 1] - P[u3 + 1], bz = P[w3 + 2] - P[u3 + 2];
    const dot = (ay * bz - az * by) * (Nn[u3] + Nn[v3] + Nn[w3]) + (az * bx - ax * bz) * (Nn[u3 + 1] + Nn[v3 + 1] + Nn[w3 + 1])
      + (ax * by - ay * bx) * (Nn[u3 + 2] + Nn[v3 + 2] + Nn[w3 + 2]);
    index.room(3);
    const I = index.data, o = index.length;
    I[o] = u;
    if (dot >= 0) { I[o + 1] = v; I[o + 2] = w; } else { I[o + 1] = w; I[o + 2] = v; }
    index.length = o + 3;
  };
  const ins = new Uint8Array(4), out = new Uint8Array(4);
  const cell = () => {
    cv[0] = f(base); cv[1] = f(base + st); cv[2] = f(base + SYs); cv[3] = f(base + SYs + st);
    cv[4] = f(base + SXs); cv[5] = f(base + SXs + st); cv[6] = f(base + SXs + SYs); cv[7] = f(base + SXs + SYs + st);
    let inside = 0;
    for (let n = 0; n < 8; n++) if (cv[n] >= L) inside++;
    if (inside === 0 || inside === 8) return;
    for (let t = 0; t < 24; t += 4) {
      let ni = 0, no = 0;
      for (let n = t; n < t + 4; n++) { const x = TETS[n]; if (cv[x] >= L) ins[ni++] = x; else out[no++] = x; }
      if (ni === 0 || ni === 4) continue;
      if (ni === 2) {
        const q0 = vertex(ins[0], out[0]), q1 = vertex(ins[0], out[1]), q2 = vertex(ins[1], out[1]), q3 = vertex(ins[1], out[0]);
        triangle(q0, q1, q2);
        triangle(q0, q2, q3);
      } else if (ni === 1) triangle(vertex(ins[0], out[0]), vertex(ins[0], out[1]), vertex(ins[0], out[2]));
      else triangle(vertex(out[0], ins[0]), vertex(out[0], ins[1]), vertex(out[0], ins[2]));
    }
  };
  const size = known ? known.size : Math.max(nx, ny, nz);
  const bx = known ? known.bx : 1, by = known ? known.by : 1, bz = known ? known.bz : 1;
  for (let bi = 0; bi < bx; bi++) for (let bj = 0; bj < by; bj++) for (let bk = 0; bk < bz; bk++) {
    if (known) {  // a block all under the level, or all over it, has no surface in it
      const n = (bi * by + bj) * bz + bk;
      const low = known.holes[n] ? -Infinity : below ? -known.hi[n] : known.lo[n], high = below ? -known.lo[n] : known.hi[n];
      if (high < L || low >= L || low > high) continue;
    }
    // the cells of this block that start on a point the step reads
    const i0 = Math.ceil(bi * size / st) * st, i1 = Math.min(li, (bi + 1) * size - 1);
    const j0 = Math.ceil(bj * size / st) * st, j1 = Math.min(lj, (bj + 1) * size - 1);
    const k0 = Math.ceil(bk * size / st) * st, k1 = Math.min(lk, (bk + 1) * size - 1);
    for (ci = i0; ci <= i1; ci += st) for (cj = j0; cj <= j1; cj += st) {
      const row = (ci * ny + cj) * nz;
      for (ck = k0; ck <= k1; ck += st) { base = row + ck; cell(); }
    }
  }
  return done();
}

// The surface as a mesh of lines: where it cuts the planes of the grid, which is the
// chicken wire a crystallographer's map is drawn as.  Every edge of every triangle
// would be several times as many lines, most of them the diagonals the tetrahedra
// happen to have, and say nothing more.  Returns the lines' end points, flat, and the
// vertex each one is (to colour a line as the surface is coloured there).
export function wireframe(mesh) {
  const { position, grid, index } = mesh, st = mesh.step || 1;
  const lines = new Grown(Float32Array, 6 << 12), ends = new Grown(Uint32Array, 2 << 12), seen = new Lookup();
  // the plane of the grid both ends of an edge lie in, if there is one
  const inPlane = (u, v) => {
    for (let d = 0; d < 3; d++) {
      const x = grid[3 * u + d] / st;
      if (Math.abs(x - Math.round(x)) < 1e-4 && Math.abs(x - grid[3 * v + d] / st) < 1e-4) return true;
    }
    return false;
  };
  // an edge is its two vertices, lower first.  The two do not fit one key, so the key
  // is a mix of them and ``ends`` says whether a line found under it is this one
  for (let t = 0; t < index.length; t += 3) {
    for (let e = 0; e < 3; e++) {
      let u = index[t + e], v = index[t + (e + 1) % 3];
      if (!inPlane(u, v)) continue;
      if (u > v) { const x = u; u = v; v = x; }
      const key = (Math.imul(u, 0x85ebca6b) ^ Math.imul(v, 0xc2b2ae35)) & 0x7fffffff;
      let at = seen.first(key), had = false;
      while (seen.keys[at] !== -1 && !had) {
        const n = seen.values[at];
        if (seen.keys[at] === key && ends.data[2 * n] === u && ends.data[2 * n + 1] === v) had = true;
        else at = at + 1 & seen.keys.length - 1;
      }
      if (had) continue;
      lines.room(6); ends.room(2);
      const L = lines.data, o = lines.length, n = ends.length / 2;
      for (let d = 0; d < 3; d++) { L[o + d] = position[3 * u + d]; L[o + 3 + d] = position[3 * v + d]; }
      lines.length = o + 6;
      ends.data[2 * n] = u; ends.data[2 * n + 1] = v; ends.length += 2;
      seen.put(at, key, n);
    }
  }
  return { position: lines.done(), vertex: ends.done() };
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

// The largest value within ``reach`` grid steps of every point of the grid (of minus
// the map when ``below``): what peaks() looks for around one vertex, worked out for the
// whole grid at once -- a pass along each axis -- so that it is there, whatever the
// level, to be looked up (peaksFrom).  Not a number counts as nothing.
export function highest(values, counts, reach = 3, below = false) {
  const [nx, ny, nz] = counts, N = nx * ny * nz, sign = below ? -1 : 1;
  let from = new Float32Array(N), to = new Float32Array(N);
  for (let p = 0; p < N; p++) { const v = values[p]; from[p] = v === v ? sign * v : -Infinity; }
  for (const [n, stride] of [[nz, 1], [ny, nz], [nx, ny * nz]]) {
    for (let p = 0; p < N; p++) {
      const at = Math.floor(p / stride) % n, a = Math.max(-reach, -at), b = Math.min(reach, n - 1 - at);
      let best = -Infinity;
      for (let d = a; d <= b; d++) { const x = from[p + d * stride]; if (x > best) best = x; }
      to[p] = best;
    }
    [from, to] = [to, from];
  }
  return from;
}

// peaks() of a mesh, read from highest() of its grid
export function peaksFrom(high, counts, mesh) {
  const [nx, ny, nz] = counts, g = mesh.grid, out = new Float32Array(g.length / 3);
  for (let v = 0; v < out.length; v++) {
    const i = Math.min(nx - 1, Math.max(0, Math.round(g[3 * v]))), j = Math.min(ny - 1, Math.max(0, Math.round(g[3 * v + 1])));
    out[v] = high[(i * ny + j) * nz + Math.min(nz - 1, Math.max(0, Math.round(g[3 * v + 2])))];
  }
  return out;
}

// How many of a grid's values fall in each of ``bins`` equal parts of 0..1, where
// ``place(value)`` says where in 0..1 a value is (the level slider's own scale, so
// the picture lines up with it).
export function histogram(values, bins, place) {
  const out = new Float64Array(bins);
  for (let p = 0; p < values.length; p++) {
    const v = values[p];
    if (v !== v) continue;
    out[Math.min(bins - 1, Math.max(0, Math.floor(place(v) * bins)))]++;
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
