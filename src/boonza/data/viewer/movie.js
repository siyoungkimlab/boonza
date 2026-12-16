// A movie out of pictures: an MP4 (H.264, by the browser's own encoder, in a container
// written here) or a zip of PNGs for another program to put together.  Nothing here
// knows what the pictures are of: pixels in, a Blob out.

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; table[n] = c >>> 0; }
  return table;
})();
export function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

// --- a zip, its files stored as they are (PNGs are compressed already) --------------

export function zipper() {
  const parts = [], entries = [];
  let offset = 0;
  const now = new Date();
  const time = now.getHours() << 11 | now.getMinutes() << 5 | now.getSeconds() >> 1;
  const date = Math.max(0, now.getFullYear() - 1980) << 9 | (now.getMonth() + 1) << 5 | now.getDate();
  // the fields a file's two records share: version .. the lengths of its name and extra
  const fields = (view, at, e) => {
    view.setUint16(at, 20, true); view.setUint16(at + 2, 0x800, true); view.setUint16(at + 4, 0, true);  // UTF-8 names, stored
    view.setUint16(at + 6, time, true); view.setUint16(at + 8, date, true);
    view.setUint32(at + 10, e.crc, true); view.setUint32(at + 14, e.size, true); view.setUint32(at + 18, e.size, true);
    view.setUint16(at + 22, e.name.length, true); view.setUint16(at + 24, 0, true);
  };
  return {
    add(name, data) {
      const e = { name: new TextEncoder().encode(name), crc: crc32(data), size: data.length, offset };
      if (entries.length >= 0xffff || offset + data.length + 30 + e.name.length > 0xffffffff) throw new Error("too much for one zip (4 GB, 65535 files): fewer or smaller frames");
      const head = new Uint8Array(30 + e.name.length), view = new DataView(head.buffer);
      view.setUint32(0, 0x04034b50, true); fields(view, 4, e); head.set(e.name, 30);
      parts.push(head, data); entries.push(e);
      offset += head.length + data.length;
    },
    finish() {
      const start = offset;
      for (const e of entries) {
        const rec = new Uint8Array(46 + e.name.length), view = new DataView(rec.buffer);
        view.setUint32(0, 0x02014b50, true); view.setUint16(4, 20, true); fields(view, 6, e);
        view.setUint32(42, e.offset, true); rec.set(e.name, 46);
        parts.push(rec); offset += rec.length;
      }
      if (offset > 0xffffffff) throw new Error("too much for one zip (4 GB): fewer or smaller frames");
      const end = new Uint8Array(22), view = new DataView(end.buffer);
      view.setUint32(0, 0x06054b50, true); view.setUint16(8, entries.length, true); view.setUint16(10, entries.length, true);
      view.setUint32(12, offset - start, true); view.setUint32(16, start, true);
      return new Blob([...parts, end], { type: "application/zip" });
    },
  };
}

// --- an MP4 holding one H.264 track -------------------------------------------------

const u16 = n => [n >>> 8 & 255, n & 255];
const u32 = n => [n >>> 24 & 255, n >>> 16 & 255, n >>> 8 & 255, n & 255];
const str = s => [...s].map(c => c.charCodeAt(0));
function box(type, ...parts) {
  const out = new Uint8Array(8 + parts.reduce((n, p) => n + p.length, 0));
  out.set(u32(out.length)); out.set(str(type), 4);
  let o = 8;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}
const full = (type, version, flags, ...parts) => box(type, [version, ...u32(flags).slice(1)], ...parts);

// samples: [{ data: Uint8Array (length-prefixed NAL units), key }] in order, one each
// 1/fps; description: the avcC record the encoder gave.  The index (moov) comes before
// the frames, so the file plays while it is still arriving.
export function mp4({ width, height, fps, samples, description }) {
  const n = samples.length, scale = Math.round(fps * 1000), delta = 1000, duration = n * delta;
  const size = samples.reduce((s, x) => s + x.data.length, 0);
  if (size + 8 > 0xffffffff) throw new Error("the movie is over 4 GB: fewer or smaller frames");
  const matrix = [0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000].flatMap(u32);
  const zeros = k => new Uint8Array(k);
  const ftyp = box("ftyp", str("isom"), u32(0x200), str("isomiso2avc1mp41"));
  const keys = samples.flatMap((s, i) => s.key ? [i + 1] : []);
  const moov = at => box("moov",
    full("mvhd", 0, 0, u32(0), u32(0), u32(scale), u32(duration), u32(0x10000), u16(0x100), zeros(10), matrix, zeros(24), u32(2)),
    box("trak",
      full("tkhd", 0, 3, u32(0), u32(0), u32(1), u32(0), u32(duration), zeros(8), u16(0), u16(0), u16(0), u16(0), matrix,
           u32(width << 16), u32(height << 16)),
      box("mdia",
        full("mdhd", 0, 0, u32(0), u32(0), u32(scale), u32(duration), u16(0x55c4), u16(0)),
        full("hdlr", 0, 0, u32(0), str("vide"), zeros(12), str("VideoHandler"), [0]),
        box("minf",
          full("vmhd", 0, 1, zeros(8)),
          box("dinf", full("dref", 0, 0, u32(1), full("url ", 0, 1))),
          box("stbl",
            full("stsd", 0, 0, u32(1),
              box("avc1", zeros(6), u16(1), zeros(16), u16(width), u16(height), u32(0x480000), u32(0x480000), u32(0), u16(1),
                  zeros(32), u16(24), u16(0xffff),
                  box("avcC", description),
                  // what i420() below makes: BT.709, video range
                  box("colr", str("nclx"), u16(1), u16(1), u16(1), [0]))),
            full("stts", 0, 0, u32(1), u32(n), u32(delta)),
            full("stss", 0, 0, u32(keys.length), keys.flatMap(u32)),
            full("stsc", 0, 0, u32(1), u32(1), u32(n), u32(1)),  // one chunk holds them all
            full("stsz", 0, 0, u32(0), u32(n), samples.flatMap(s => u32(s.data.length))),
            full("stco", 0, 0, u32(1), u32(at)))))));
  const at = ftyp.length + moov(0).length + 8;
  return new Blob([ftyp, moov(at), new Uint8Array([...u32(size + 8), ...str("mdat")]), ...samples.map(s => s.data)],
                  { type: "video/mp4" });
}

// RGBA pixels as the planes an encoder takes (Y, then U and V at half size): BT.709 in
// video range, done here so the colors are the same in every browser and are what the
// file says they are.  w and h are even.
export function i420(rgba, w, h) {
  const out = new Uint8Array(w * h * 3 / 2), half = w >> 1;
  let u = w * h, v = u + (u >> 2);
  for (let y = 0; y < h; y += 2) {
    for (let x = 0; x < w; x += 2) {
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < 4; k++) {  // the four pixels that share a U and a V
        const p = (y + (k >> 1)) * w + x + (k & 1), q = 4 * p;
        const R = rgba[q], G = rgba[q + 1], B = rgba[q + 2];
        out[p] = 16.5 + 0.18259 * R + 0.61423 * G + 0.06201 * B;
        r += R; g += G; b += B;
      }
      out[u++] = 128.5 + (-0.10064 * r - 0.33857 * g + 0.43922 * b) / 4;
      out[v++] = 128.5 + (0.43922 * r - 0.39894 * g - 0.04027 * b) / 4;
    }
    if (half === 0) break;
  }
  return out;
}

// A turn for the page (a message shown, a press of Stop) between two pictures.  Not
// setTimeout: a browser holds the timers of a tab out of sight to one a second, and after
// some minutes to one a minute, so a movie left to itself all but stopped
export const breathe = () => new Promise(ok => {
  const { port1, port2 } = new MessageChannel();
  port1.onmessage = () => { port1.close(); ok(); };
  port2.postMessage(0);
});

// the H.264 level a size and rate need (its limits: macroblocks a frame, and a second)
const LEVELS = [[0x1f, 3600, 108000], [0x28, 8192, 245760], [0x2a, 8704, 522240], [0x32, 22080, 589824],
                [0x33, 36864, 983040], [0x34, 36864, 2073600]];

export const canEncode = () => typeof VideoEncoder === "function" && typeof VideoFrame === "function";

// an H.264 encoder for w x h pictures (even numbers) at fps: add(rgba) each picture's
// pixels in order, then finish() for the MP4
export async function h264(w, h, fps) {
  if (!canEncode()) throw new Error("this browser has no video encoder here: save PNG frames instead");
  const mb = Math.ceil(w / 16) * Math.ceil(h / 16);
  const level = LEVELS.find(([, frame, second]) => mb <= frame && mb * fps <= second);
  if (!level) throw new Error(`${w} × ${h} at ${fps} frames a second is more than H.264 holds: a smaller size, or PNG frames`);
  let config = null;
  for (const profile of ["6400", "4d00", "42e0"]) {  // high, main, baseline
    const c = { codec: `avc1.${profile}${level[0].toString(16)}`, width: w, height: h, framerate: fps,
                bitrate: Math.min(Math.max(Math.round(w * h * fps * 0.2), 2e6), 8e7), avc: { format: "avc" }, latencyMode: "quality" };
    try { if ((await VideoEncoder.isConfigSupported(c)).supported) { config = c; break; } } catch (e) { /* the next one */ }
  }
  if (!config) throw new Error(`this browser cannot encode H.264 at ${w} × ${h}: a smaller size, or PNG frames`);
  const samples = [];
  let description = null, failed = null, last = -1, count = 0;
  const encoder = new VideoEncoder({
    output(chunk, meta) {
      const d = meta?.decoderConfig?.description;
      if (d) description = d instanceof ArrayBuffer ? new Uint8Array(d) : new Uint8Array(d.buffer, d.byteOffset, d.byteLength);
      if (chunk.timestamp <= last) failed = failed || new Error("the encoder gave the frames out of order");
      last = chunk.timestamp;
      const data = new Uint8Array(chunk.byteLength);
      chunk.copyTo(data);
      samples.push({ data, key: chunk.type === "key" });
    },
    error(e) { failed = failed || e; },
  });
  encoder.configure(config);
  const each = 1e6 / fps;
  return {
    async add(rgba) {
      if (failed) throw failed;
      const frame = new VideoFrame(i420(rgba, w, h), { format: "I420", codedWidth: w, codedHeight: h,
        timestamp: Math.round(count * each), duration: Math.round(each),
        colorSpace: { primaries: "bt709", transfer: "bt709", matrix: "bt709", fullRange: false } });
      encoder.encode(frame, { keyFrame: count % Math.max(1, Math.round(2 * fps)) === 0 });  // a place to seek to every 2 s
      frame.close();
      count++;
      while (encoder.encodeQueueSize > 4 && !failed) await breathe();
    },
    async finish() {
      await encoder.flush();
      encoder.close();
      if (failed) throw failed;
      if (!description || samples.length !== count) throw new Error("the encoder did not return every frame");
      return mp4({ width: w, height: h, fps, samples, description });
    },
    cancel() { try { encoder.close(); } catch (e) { /* closed already */ } },
  };
}

// The time of a frame as a movie writes it: `ns` nanoseconds in the unit asked for
// ("ns" or "us", written with the micro sign), to `digits` decimals.
export function timeText(ns, unit, digits) {
  const d = Math.min(Math.max(Math.round(digits) || 0, 0), 6);
  return unit === "us" ? `${(ns / 1000).toFixed(d)} \u00b5s` : `${ns.toFixed(d)} ns`;
}
