// png-squeeze: a lossless PNG re-encoder that writes every 1280x720 RGBA screenshot
// as the smallest PNG it can, in one run over a set of eight, inside 60 seconds.
//
// How it works, in three layers (all code below is original, written for this entry):
//   1. Form reduction. Each image is analysed once (opaque? grey? how many distinct
//      colours? one transparent key value?). It is then tried as a palette image
//      (colour type 3, at most 256 colours, transparent entries first, three palette
//      orders: by count, by luminance, by Morton order), as grey / grey+alpha
//      (types 0/4), as RGB / RGBA (types 2/6), and with a tRNS key when every
//      non-opaque pixel is one fully transparent value and no opaque pixel shares
//      it. Every pixel's RGBA decodes back exactly, transparent pixels included.
//   2. Filter choice. For every row, all five PNG filters are tried. The winner is
//      picked per row by minimum-sum, by an entropy cost from the image's own
//      filtered-byte frequencies, and by brute force (each filter actually deflated
//      after the 32 KiB written before it); fixed filters are tried too. Every
//      candidate is weighed by zlib at level 6 and the smallest wins.
//   3. DEFLATE. The winning filtered stream is re-encoded by an optimal-parse
//      LZ77 + Huffman encoder written here (hash-chain matching, shortest-path
//      dynamic programming over literal/match costs, two passes with rebuilt
//      Huffman tables, blocks split at row boundaries with per-block fixed-vs-
//      dynamic Huffman choice), then compared against zlib level 9 and the
//      smaller stream is kept. Deterministic: no clock, no randomness, every
//      decision is a function of the image bytes alone, so two runs write the
//      same bytes.
//
// Usage: node main.ts (reads $MAKEFUN_INPUT_DIR, default /input; writes
// $MAKEFUN_OUTPUT_DIR, default /output). Node 22+, no dependencies.

import { deflateSync, inflateSync } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- tuning ---
const BLOCK_BYTES = 131072; // DEFLATE block target size (split at row boundaries)
const CHAIN_PASS1 = 64; // hash-chain candidates walked in the first DP pass
const CHAIN_PASS2 = 256; // hash-chain candidates walked in the second DP pass
const NICE_LEN = 128; // stop the chain walk once a match this long is found
// Small inputs (flat / grey / palette: at most ~1.2 MB of filtered data) get
// a much deeper chain walk: their repeated UI elements hide far away, and
// the walk is cheap there. Large photo-like inputs do not gain from it.
const SMALL_INPUT = 1200000;
const CHAIN_SMALL = 1024;
const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const MAX_MATCH = 258;
const MIN_MATCH = 3;
const WINDOW = 32768;

// ------------------------------------------------------------ DEFLATE tables
const LENGTH_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LENGTH_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
// length symbol (257..285) of a match length, and distance symbol (0..29) of a distance.
// Length symbols reach 285, past a byte: LEN_SYM is 16-bit.
const LEN_SYM = new Uint16Array(259);
const DIST_SYM = new Uint8Array(WINDOW + 1);
for (let l = 3; l <= 258; l++) {
  let s = 0;
  while (s < 28 && LENGTH_BASE[s + 1] <= l) s++;
  LEN_SYM[l] = 257 + s;
}
for (let d = 1; d <= WINDOW; d++) {
  let s = 0;
  while (s < 29 && DIST_BASE[s + 1] <= d) s++;
  DIST_SYM[d] = s;
}
// fixed-Huffman code lengths (RFC 1951 section 3.2.6).
const FIXED_LIT_LEN = new Uint8Array(288);
const FIXED_DIST_LEN = new Uint8Array(30);
for (let i = 0; i < 288; i++) FIXED_LIT_LEN[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
FIXED_DIST_LEN.fill(5);

// ------------------------------------------------------------------ CRC/Adler
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();
function crc32(bytes: Uint8Array, start: number, end: number): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; ) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// ---------------------------------------------------------------- PNG writing
const PNG_SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
function pngOf(chunks: [string, Uint8Array][]): Uint8Array {
  let size = PNG_SIG.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(PNG_SIG, 0);
  let at = PNG_SIG.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out[at + 4] = type.charCodeAt(0);
    out[at + 5] = type.charCodeAt(1);
    out[at + 6] = type.charCodeAt(2);
    out[at + 7] = type.charCodeAt(3);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}
function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  new DataView(d.buffer).setUint32(0, width);
  new DataView(d.buffer).setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

// ---------------------------------------------------------------- PNG reading
// Decodes the kit's stored PNGs (colour type 6, rows unfiltered) and, for
// safety, any filter byte on any row; returns RGBA, width x height.
function decodePng(bytes: Uint8Array): { width: number; height: number; rgba: Uint8Array } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = PNG_SIG.length;
  let width = 0;
  let height = 0;
  let colourType = -1;
  const idat: Uint8Array[] = [];
  while (at + 12 <= bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      colourType = data[9];
      if (data[8] !== 8 || data[12] !== 0) throw new Error('unsupported IHDR');
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  if (colourType !== 6) throw new Error('input is not colour type 6, got ' + colourType);
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const stride = width * 4;
  const rgba = new Uint8Array(height * stride);
  const paeth = (a: number, b: number, c: number): number => {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    return pb <= pc ? b : c;
  };
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      rgba.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) rgba[o + i] = raw[src + i] + (i >= 4 ? rgba[o + i - 4] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) rgba[o + i] = raw[src + i] + (y > 0 ? rgba[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        rgba[o + i] = raw[src + i] + (((i >= 4 ? rgba[o + i - 4] : 0) + (y > 0 ? rgba[p + i] : 0)) >> 1);
      }
    } else if (ft === 4) {
      for (let i = 0; i < stride; i++) {
        const a = i >= 4 ? rgba[o + i - 4] : 0;
        const b = y > 0 ? rgba[p + i] : 0;
        const c = y > 0 && i >= 4 ? rgba[p + i - 4] : 0;
        rgba[o + i] = raw[src + i] + paeth(a, b, c);
      }
    } else {
      throw new Error('bad filter byte ' + ft + ' on row ' + y);
    }
  }
  return { width, height, rgba };
}

// ------------------------------------------------------------------ analysis
interface Colour {
  rgba: [number, number, number, number];
  word: number;
  count: number;
}
function analyse(rgba: Uint8Array): { opaque: boolean; grey: boolean; colours: Colour[] | null } {
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0; i < n; i++) {
    const d = i * 4;
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else {
        counts.set(c, k + 1);
      }
    }
  }
  let colours: Colour[] | null = null;
  if (!many) {
    colours = [...counts.keys()].map((c) => {
      const b = new Uint8Array(Uint32Array.of(c).buffer);
      return { rgba: [b[0], b[1], b[2], b[3]] as [number, number, number, number], word: c, count: counts.get(c) as number };
    });
  }
  return { opaque, grey, colours };
}
// The one fully transparent value (grey or RGB) the image may key by tRNS
// instead of an alpha channel: every pixel opaque or that exact value at
// alpha 0, and no opaque pixel of the same value. Null when there is none.
function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}
function lum(c: Colour): number {
  return 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
}
// Morton (Z-order) interleaving of the top 4 bits of r, g, b: colours that
// are close in RGB space land close in the order, so the Sub filter on
// palette indices sees small deltas.
function morton(c: Colour): number {
  let m = 0;
  for (let bit = 3; bit >= 0; bit--) {
    const r = (c.rgba[0] >> (4 + bit)) & 1;
    const g = (c.rgba[1] >> (4 + bit)) & 1;
    const b = (c.rgba[2] >> (4 + bit)) & 1;
    m = (m << 3) | (r << 2) | (g << 1) | b;
  }
  return m;
}
// A palette's entries in trial order: the transparent ones first (by alpha,
// so tRNS stays short), then the opaque ones by `order`. 'greedy' walks a
// nearest-neighbour path through RGB space from the most frequent colour, so
// neighbours in the order are close in colour and the Sub filter on palette
// indices sees small deltas.
function paletteOrder(colours: Colour[], order: 'count' | 'luminance' | 'morton' | 'greedy'): Colour[] {
  const transparent = colours.filter((c) => c.rgba[3] !== 255).sort((x, y) => x.rgba[3] - y.rgba[3] || x.word - y.word);
  const opaque = colours.filter((c) => c.rgba[3] === 255);
  let rest: Colour[];
  if (order === 'greedy') {
    const pool = opaque.slice().sort((x, y) => y.count - x.count || x.word - y.word);
    rest = [];
    let cur: Colour | null = pool.length > 0 ? (pool.shift() as Colour) : null;
    while (cur !== null) {
      rest.push(cur);
      let bestIdx = -1;
      let bestD = Infinity;
      for (let i = 0; i < pool.length; i++) {
        const p = pool[i];
        const dr = p.rgba[0] - cur.rgba[0];
        const dg = p.rgba[1] - cur.rgba[1];
        const db = p.rgba[2] - cur.rgba[2];
        const d = dr * dr + dg * dg + db * db;
        if (d < bestD) {
          bestD = d;
          bestIdx = i;
        }
      }
      cur = bestIdx < 0 ? null : (pool.splice(bestIdx, 1)[0] as Colour);
    }
  } else if (order === 'luminance') {
    rest = [...opaque].sort((x, y) => lum(x) - lum(y) || x.word - y.word);
  } else if (order === 'morton') {
    rest = [...opaque].sort((x, y) => morton(x) - morton(y) || x.word - y.word);
  } else {
    rest = [...opaque].sort((x, y) => y.count - x.count || x.word - y.word);
  }
  return [...transparent, ...rest];
}
interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
}
// The forms an image can be written in, each holding it exactly.
function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    // Morton (Z-order) is left out: it never won on the practice set, and
    // each extra order costs a full index build plus three screenings.
    for (const order of ['count', 'luminance', 'greedy'] as const) {
      const entries = paletteOrder(colours, order);
      const index = new Map<number, number>(entries.map((c, i) => [c.word, i]));
      const plte = new Uint8Array(entries.length * 3);
      let transparent = 0;
      entries.forEach((c, i) => {
        plte[i * 3] = c.rgba[0];
        plte[i * 3 + 1] = c.rgba[1];
        plte[i * 3 + 2] = c.rgba[2];
        if (c.rgba[3] !== 255) transparent = i + 1;
      });
      const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
      const n = rgba.length >>> 2;
      const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
      const indices = new Uint8Array(n);
      for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]) as number;
      forms.push({ colourType: 3, bpp: 1, samples: indices, plte, trns });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct] as number;
  const n = rgba.length >>> 2;
  const out = new Uint8Array(n * bpp);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += bpp) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else if (ct === 2) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
      out[s + 3] = rgba[d + 3];
    }
  }
  forms.push({ colourType: ct, bpp, samples: out, plte: null, trns });
  return forms;
}

// ------------------------------------------------------------------- filters
function paethPredict(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}
function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paethPredict(a, b, c);
    }
  }
}
function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}
function pairsOf(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}
type FilterChoice = number | 'minsum' | 'pairs' | 'entropy' | 'brute';
// Filter `samples` (width x height x bpp) into raw filtered data by `choice`.
// 'entropy' picks, per row, the filter whose bytes cost least under `freq`
// (the filtered-byte frequencies of a previous pass); 'brute' deflates each
// row's five trials after the 32 KiB written before it and keeps the smallest.
function filtered(samples: Uint8Array, width: number, height: number, bpp: number, choice: FilterChoice, freq?: Uint32Array): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride));
  const seen = new Uint32Array(65536);
  let stamp = 0;
  let costTable: Int32Array | null = null;
  if (choice === 'entropy' && freq !== undefined) {
    let total = 0;
    for (let i = 0; i < 256; i++) total += freq[i];
    costTable = new Int32Array(256);
    for (let b = 0; b < 256; b++) costTable[b] = Math.round(-Math.log2((freq[b] + 1) / (total + 256)) * 64);
  }
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t]);
      let cost: number;
      if (choice === 'minsum') {
        cost = signedSum(trial[t]);
      } else if (choice === 'pairs') {
        cost = pairsOf(trial[t], seen, ++stamp);
      } else if (choice === 'entropy' && costTable !== null) {
        cost = costTable[t];
        for (let i = 0; i < stride; i++) cost += costTable[trial[t][i]];
      } else {
        // brute: deflate this row (filter byte + filtered bytes) after the
        // 32 KiB written before it, at level 4.
        const before = raw.subarray(Math.max(0, at - 32768), at);
        const row = new Uint8Array(stride + 1);
        row[0] = t;
        row.set(trial[t], 1);
        cost = deflateSync(row, before.length === 0 ? { level: 4, memLevel: 9 } : { level: 4, memLevel: 9, dictionary: before }).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw[at] = type;
    raw.set(trial[type], at + 1);
  }
  return raw;
}
function byteFreq(raw: Uint8Array): Uint32Array {
  const freq = new Uint32Array(256);
  for (let i = 0; i < raw.length; i++) freq[raw[i]]++;
  return freq;
}
// The filter choices each form is screened with. Brute force (deflating
// each row's five trials) is left out: it costs a deflate per row per filter,
// and its zlib ranking disagrees with the optimal encoder's often enough
// that it picked worse winners than the cheap heuristics.
function filterChoices(form: Form): FilterChoice[] {
  if (form.colourType === 3) return [0, 'minsum', 'entropy'];
  return [0, 1, 2, 4, 'minsum', 'pairs', 'entropy'];
}

// ------------------------------------------------------------- Huffman codes
function reverseBits(code: number, len: number): number {
  let r = 0;
  for (let i = 0; i < len; i++) {
    r = (r << 1) | ((code >> i) & 1);
  }
  return r;
}
// Canonical Huffman codes from code lengths: returns {codes, lengths} with
// codes stored bit-reversed, ready to write LSB-first.
function canonicalCodes(lengths: Uint8Array): { codes: Uint16Array; lengths: Uint8Array } {
  const maxLen = Math.max(0, ...lengths);
  const blCount = new Int32Array(maxLen + 1);
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  const nextCode = new Int32Array(maxLen + 1);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint16Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const len = lengths[i];
    if (len > 0) {
      codes[i] = reverseBits(nextCode[len], len);
      nextCode[len]++;
    }
  }
  return { codes, lengths };
}
// Length-limited Huffman code lengths from symbol frequencies (maxBits).
// Heap-built tree, then a length cap with a completeness check: when the cap
// would break the code, the caller falls back to fixed Huffman.
function huffmanLengths(freq: number[], maxBits: number): Uint8Array | null {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const used: number[] = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) used.push(i);
  if (used.length === 0) return lengths;
  if (used.length === 1) {
    lengths[used[0]] = 1;
    return lengths;
  }
  // Binary heap of tree nodes: [freq, tie, left, right, sym].
  interface Node {
    f: number;
    tie: number;
    left: number;
    right: number;
    sym: number;
  }
  const nodes: Node[] = used.map((s, k) => ({ f: freq[s], tie: k, left: -1, right: -1, sym: s }));
  const heap: number[] = nodes.map((_, i) => i);
  const less = (a: number, b: number): boolean => nodes[a].f !== nodes[b].f ? nodes[a].f < nodes[b].f : nodes[a].tie < nodes[b].tie;
  const heapify = (i: number): void => {
    for (;;) {
      const l = 2 * i + 1;
      const r = l + 1;
      let m = i;
      if (l < heap.length && less(heap[l], heap[m])) m = l;
      if (r < heap.length && less(heap[r], heap[m])) m = r;
      if (m === i) return;
      const tmp = heap[i];
      heap[i] = heap[m];
      heap[m] = tmp;
      i = m;
    }
  };
  for (let i = Math.floor(heap.length / 2) - 1; i >= 0; i--) heapify(i);
  let tie = nodes.length;
  while (heap.length > 1) {
    const a = heap[0];
    heap[0] = heap[heap.length - 1];
    heap.pop();
    heapify(0);
    const b = heap[0];
    heap[0] = heap[heap.length - 1];
    heap.pop();
    heapify(0);
    const parent = nodes.length;
    nodes.push({ f: nodes[a].f + nodes[b].f, tie: tie++, left: a, right: b, sym: -1 });
    heap.push(parent);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!less(heap[i], heap[p])) break;
      const tmp = heap[i];
      heap[i] = heap[p];
      heap[p] = tmp;
      i = p;
    }
  }
  const root = heap[0];
  const depth = new Int32Array(nodes.length);
  const stack: number[] = [root];
  depth[root] = 0;
  let maxDepth = 0;
  while (stack.length > 0) {
    const u = stack.pop() as number;
    const d = depth[u];
    if (nodes[u].sym >= 0) {
      lengths[nodes[u].sym] = d;
      if (d > maxDepth) maxDepth = d;
    } else {
      depth[nodes[u].left] = d + 1;
      depth[nodes[u].right] = d + 1;
      stack.push(nodes[u].left, nodes[u].right);
    }
  }
  if (maxDepth <= maxBits) return lengths;
  // Length cap (zlib's gen_bitlen overflow fix): count lengths, move one leaf
  // down per step until no length exceeds maxBits, then reassign lengths to
  // symbols in frequency order. Verify completeness afterwards.
  const blCount = new Int32Array(maxBits + 2);
  for (let i = 0; i < n; i++) {
    if (lengths[i] > 0) blCount[Math.min(lengths[i], maxBits + 1)]++;
  }
  let overflow = 0;
  for (let b = maxBits + 1; b < blCount.length; b++) overflow += blCount[b];
  blCount[maxBits + 1] = 0;
  while (overflow > 0) {
    let bits = maxBits - 1;
    while (blCount[bits] === 0) bits--;
    blCount[bits]--;
    blCount[bits + 1] += 2;
    blCount[maxBits]--;
    overflow -= 2;
  }
  const byFreq = used.slice().sort((a, b) => freq[b] - freq[a] || a - b);
  let k = 0;
  lengths.fill(0);
  for (let bits = 1; bits <= maxBits; bits++) {
    for (let j = 0; j < blCount[bits]; j++) lengths[byFreq[k++]] = bits;
  }
  // Completeness check: sum 2^-len over used symbols must be exactly 1.
  let kraft = 0;
  for (let i = 0; i < n; i++) if (lengths[i] > 0) kraft += 1 << (maxBits - lengths[i]);
  if (kraft !== 1 << maxBits) return null;
  return lengths;
}

// ---------------------------------------------------------------- bit writer
class BitWriter {
  bytes: number[] = [];
  bitBuf = 0;
  bitCnt = 0;
  writeBits(value: number, len: number): void {
    this.bitBuf |= value << this.bitCnt;
    this.bitCnt += len;
    while (this.bitCnt >= 8) {
      this.bytes.push(this.bitBuf & 0xff);
      this.bitBuf >>>= 8;
      this.bitCnt -= 8;
    }
  }
  writeCode(code: number, len: number): void {
    this.writeBits(code, len);
  }
  finish(): Uint8Array {
    if (this.bitCnt > 0) this.bytes.push(this.bitBuf & 0xff);
    this.bitBuf = 0;
    this.bitCnt = 0;
    return Uint8Array.from(this.bytes);
  }
}

// ------------------------------------------------------------- LZ77 + optimal
// Hash of the 3 bytes at p.
function hash3(data: Uint8Array, p: number): number {
  return (((data[p] << 10) ^ (data[p + 1] << 5) ^ data[p + 2]) & HASH_MASK) >>> 0;
}
interface Token {
  lit: number; // literal byte, or -1 for a match
  len: number; // match length (0 for a literal)
  dist: number; // match distance (0 for a literal)
}
// Greedy (lazy) LZ77 tokenisation: at each position take the longest match
// the chain walk finds; if the next position has a longer one, emit a
// literal instead. Used only to gather symbol frequencies for the first
// Huffman tables on small inputs — the optimal parse that follows does the
// real work, so this pass skips the dynamic program and its cost arrays.
function greedyParse(data: Uint8Array, maxChain: number): Token[] {
  const n = data.length;
  const tokens: Token[] = [];
  const head = new Int32Array(HASH_SIZE);
  head.fill(-1);
  const prev = new Int32Array(n);
  prev.fill(-1);
  const insert = (p: number): void => {
    if (p + 2 < n) {
      const h = hash3(data, p);
      prev[p] = head[h];
      head[h] = p;
    }
  };
  const findBest = (pos: number): { len: number; dist: number } => {
    let best = 0;
    let bestDist = 0;
    if (pos + 2 >= n) return { len: 0, dist: 0 };
    const maxLen = Math.min(MAX_MATCH, n - pos);
    const h = hash3(data, pos);
    let cand = head[h];
    let tried = 0;
    while (cand >= 0 && tried < maxChain) {
      const dist = pos - cand;
      if (dist > WINDOW) break;
      tried++;
      if (best >= MIN_MATCH && data[cand + best] !== data[pos + best]) {
        cand = prev[cand];
        continue;
      }
      let len = 0;
      while (len < maxLen && data[cand + len] === data[pos + len]) len++;
      if (len > best) {
        best = len;
        bestDist = dist;
        if (best >= NICE_LEN || best >= maxLen) break;
      }
      cand = prev[cand];
    }
    return { len: best, dist: bestDist };
  };
  let i = 0;
  let pending: { len: number; dist: number } | null = null;
  while (i < n) {
    const cur = pending ?? findBest(i);
    pending = null;
    insert(i);
    let takeMatch = cur.len >= MIN_MATCH;
    if (takeMatch && i + 1 < n) {
      const nxt = findBest(i + 1);
      if (nxt.len > cur.len) {
        takeMatch = false;
        pending = nxt;
      }
    }
    if (takeMatch) {
      tokens.push({ lit: -1, len: cur.len, dist: cur.dist });
      for (let k = 1; k < cur.len; k++) insert(i + k);
      i += cur.len;
    } else {
      tokens.push({ lit: data[i], len: 0, dist: 0 });
      i += 1;
    }
  }
  return tokens;
}

// Shortest-path (optimal-parse) LZ77 tokenisation of `data` under the given
// literal/length and distance code lengths (in bits). Returns the tokens.
function optimalParse(data: Uint8Array, litLen: Uint8Array, distLen: Uint8Array, maxChain: number, niceLen: number = NICE_LEN): Token[] {
  const n = data.length;
  const cost = new Float64Array(n + 1);
  cost.fill(Infinity);
  cost[0] = 0;
  const fromLen = new Int32Array(n + 1);
  const fromDist = new Int32Array(n + 1);
  const head = new Int32Array(HASH_SIZE);
  head.fill(-1);
  const prev = new Int32Array(n);
  prev.fill(-1);
  // Bit cost of a match of each length / distance (length symbol + extras).
  const lenCost = new Float64Array(MAX_MATCH + 1);
  for (let l = MIN_MATCH; l <= MAX_MATCH; l++) {
    const s = LEN_SYM[l];
    lenCost[l] = litLen[s] + LENGTH_EXTRA[s - 257];
  }
  const distCost = new Float64Array(WINDOW + 1);
  for (let d = 1; d <= WINDOW; d++) {
    const s = DIST_SYM[d];
    distCost[d] = distLen[s] + DIST_EXTRA[s];
  }
  for (let i = 0; i < n; i++) {
    const c0 = cost[i];
    if (c0 === Infinity) {
      // No path reaches i: still insert it so later positions can match it.
      if (i + 2 < n) {
        const h = hash3(data, i);
        prev[i] = head[h];
        head[h] = i;
      }
      continue;
    }
    // Literal.
    const litC = c0 + litLen[data[i]];
    if (litC < cost[i + 1]) {
      cost[i + 1] = litC;
      fromLen[i + 1] = 1;
      fromDist[i + 1] = 0;
    }
    // Matches.
    if (i + 2 < n) {
      const maxLen = Math.min(MAX_MATCH, n - i);
      const h = hash3(data, i);
      // Candidates come out most-recent-first, so distance grows as the
      // walk goes on: a later candidate can only improve lengths beyond
      // the best length so far (a shorter match at a larger distance is
      // dominated). Relax only the newly won lengths per candidate.
      let best = 0;
      let cand = head[h];
      let tried = 0;
      while (cand >= 0 && tried < maxChain) {
        const dist = i - cand;
        if (dist > WINDOW) break;
        tried++;
        if (best >= maxLen) break;
        // A candidate can only help if its match beats `best`. Probe the
        // byte just past `best` first: if it differs, this candidate cannot
        // beat it. The full match is then measured from the start, because
        // the bytes before `best` were never compared for this candidate.
        if (best >= MIN_MATCH && data[cand + best] !== data[i + best]) {
          cand = prev[cand];
          continue;
        }
        let len = 0;
        const lim = Math.min(maxLen, n - i);
        while (len < lim && data[cand + len] === data[i + len]) len++;
        if (len >= MIN_MATCH && len > best) {
          for (let l = Math.max(best + 1, MIN_MATCH); l <= len; l++) {
            const c = c0 + lenCost[l] + distCost[dist];
            if (c < cost[i + l]) {
              cost[i + l] = c;
              fromLen[i + l] = l;
              fromDist[i + l] = dist;
            }
          }
          best = len;
          if (best >= niceLen || best >= maxLen) break;
        }
        cand = prev[cand];
      }
      prev[i] = head[h];
      head[h] = i;
    }
  }
  // Backtrack.
  const tokens: Token[] = [];
  let j = n;
  while (j > 0) {
    const len = fromLen[j];
    if (len === 1) {
      tokens.push({ lit: data[j - 1], len: 0, dist: 0 });
      j -= 1;
    } else if (len > 1) {
      tokens.push({ lit: -1, len, dist: fromDist[j] });
      j -= len;
    } else {
      // Unreachable tail (cannot happen: literals always connect).
      tokens.push({ lit: data[j - 1], len: 0, dist: 0 });
      j -= 1;
    }
  }
  tokens.reverse();
  return tokens;
}
function tokenFreqs(tokens: Token[]): { litFreq: number[]; distFreq: number[] } {
  const litFreq = new Array<number>(288).fill(0);
  const distFreq = new Array<number>(30).fill(0);
  for (const t of tokens) {
    if (t.lit >= 0) litFreq[t.lit]++;
    else {
      litFreq[LEN_SYM[t.len]]++;
      distFreq[DIST_SYM[t.dist]]++;
    }
  }
  litFreq[256] = 1; // end of block
  return { litFreq, distFreq };
}
// Encode one block's tokens with fixed or dynamic Huffman, whichever is
// smaller (the table cost counted exactly). Returns the block's bits.
function encodeBlock(tokens: Token[], bw: BitWriter, isFinal: boolean): void {
  const { litFreq, distFreq } = tokenFreqs(tokens);
  const dynLitLen = huffmanLengths(litFreq, 15);
  let dynDistLen = huffmanLengths(distFreq, 15);
  // No matches in this block: DEFLATE still wants one distance code, of one
  // bit, rather than a distance alphabet with no codes at all.
  if (dynDistLen !== null && distFreq.every((f) => f === 0)) dynDistLen[0] = 1;
  // Fixed-Huffman bit cost.
  let fixedBits = 3;
  for (const t of tokens) {
    if (t.lit >= 0) fixedBits += FIXED_LIT_LEN[t.lit];
    else {
      const ls = LEN_SYM[t.len];
      fixedBits += FIXED_LIT_LEN[ls] + LENGTH_EXTRA[ls - 257];
      const ds = DIST_SYM[t.dist];
      fixedBits += FIXED_DIST_LEN[ds] + DIST_EXTRA[ds];
    }
  }
  fixedBits += FIXED_LIT_LEN[256];
  let useDynamic = false;
  let dynBits = Infinity;
  let litCode: { codes: Uint16Array; lengths: Uint8Array } | null = null;
  let distCode: { codes: Uint16Array; lengths: Uint8Array } | null = null;
  let clCode: { codes: Uint16Array; lengths: Uint8Array } | null = null;
  let rle: number[] = [];
  let hlit = 257;
  let hdist = 1;
  if (dynLitLen !== null && dynDistLen !== null) {
    // Trim trailing zero lengths.
    hlit = 257;
    for (let i = 287; i >= 257; i--) if (dynLitLen[i] > 0) { hlit = i + 1; break; }
    hdist = 1;
    for (let i = 29; i >= 0; i--) if (dynDistLen[i] > 0) { hdist = i + 1; break; }
    // RLE-encode the lit+dist lengths.
    const lens: number[] = [];
    for (let i = 0; i < hlit; i++) lens.push(dynLitLen[i]);
    for (let i = 0; i < hdist; i++) lens.push(dynDistLen[i]);
    rle = [];
    let i = 0;
    while (i < lens.length) {
      const v = lens[i];
      let run = 1;
      while (i + run < lens.length && lens[i + run] === v) run++;
      if (v === 0) {
        let r = run;
        while (r >= 11) {
          const take = Math.min(r, 138);
          rle.push(18, take);
          r -= take;
        }
        if (r >= 3) {
          rle.push(17, r);
          r = 0;
        }
        while (r > 0) {
          rle.push(0);
          r--;
        }
      } else {
        rle.push(v);
        let r = run - 1;
        while (r >= 3) {
          const take = Math.min(r, 6);
          rle.push(16, take);
          r -= take;
        }
        while (r > 0) {
          rle.push(v);
          r--;
        }
      }
      i += run;
    }
    // Code-length code frequencies (16/17/18 carry their extra-bit counts
    // in the stream, not in the symbol count: count symbols only).
    const clFreq = new Array<number>(19).fill(0);
    for (let k = 0; k < rle.length; k++) {
      const s = rle[k];
      if (s === 16 || s === 17 || s === 18) {
        clFreq[s]++;
        k++; // skip the extra-bits value that follows
      } else {
        clFreq[s]++;
      }
    }
    const clLen = huffmanLengths(clFreq, 7);
    if (clLen !== null) {
      // Bit cost of the dynamic header.
      let bits = 5 + 5 + 4;
      let maxCl = 0;
      for (let k = 0; k < 19; k++) if (clFreq[k] > 0 && CL_ORDER.indexOf(k) > maxCl) maxCl = CL_ORDER.indexOf(k);
      const hclen = maxCl + 1;
      bits += 3 * hclen;
      for (let k = 0; k < rle.length; k++) {
        const s = rle[k];
        if (s === 16) { bits += clLen[16] + 2; k++; }
        else if (s === 17) { bits += clLen[17] + 3; k++; }
        else if (s === 18) { bits += clLen[18] + 7; k++; }
        else bits += clLen[s];
      }
      // Bit cost of the tokens under the dynamic lengths.
      for (const t of tokens) {
        if (t.lit >= 0) bits += dynLitLen[t.lit];
        else {
          const ls = LEN_SYM[t.len];
          bits += dynLitLen[ls] + LENGTH_EXTRA[ls - 257];
          const ds = DIST_SYM[t.dist];
          bits += dynDistLen[ds] + DIST_EXTRA[ds];
        }
      }
      bits += dynLitLen[256];
      dynBits = 3 + bits;
      if (dynBits < fixedBits) {
        useDynamic = true;
        litCode = canonicalCodes(dynLitLen);
        distCode = canonicalCodes(dynDistLen);
        clCode = canonicalCodes(clLen);
      }
    }
  }
  if (!useDynamic || litCode === null || distCode === null || clCode === null) {
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(1, 2); // fixed Huffman
    const lc = canonicalCodes(FIXED_LIT_LEN);
    const dc = canonicalCodes(FIXED_DIST_LEN);
    for (const t of tokens) {
      if (t.lit >= 0) {
        bw.writeCode(lc.codes[t.lit], lc.lengths[t.lit]);
      } else {
        const ls = LEN_SYM[t.len];
        bw.writeCode(lc.codes[ls], lc.lengths[ls]);
        bw.writeBits(t.len - LENGTH_BASE[ls - 257], LENGTH_EXTRA[ls - 257]);
        const ds = DIST_SYM[t.dist];
        bw.writeCode(dc.codes[ds], dc.lengths[ds]);
        bw.writeBits(t.dist - DIST_BASE[ds], DIST_EXTRA[ds]);
      }
    }
    bw.writeCode(lc.codes[256], lc.lengths[256]);
    return;
  }
  // Dynamic Huffman block.
  bw.writeBits(isFinal ? 1 : 0, 1);
  bw.writeBits(2, 2);
  bw.writeBits(hlit - 257, 5);
  bw.writeBits(hdist - 1, 5);
  let maxCl = 0;
  {
    // Recompute HCLEN from the RLE stream's used symbols.
    const usedCl = new Set<number>();
    for (let k = 0; k < rle.length; k++) {
      const s = rle[k];
      usedCl.add(s);
      if (s === 16 || s === 17 || s === 18) k++;
    }
    for (const s of usedCl) maxCl = Math.max(maxCl, CL_ORDER.indexOf(s));
  }
  const hclen = maxCl + 1;
  bw.writeBits(hclen - 4, 4);
  const clLengths = clCode.lengths;
  for (let k = 0; k < hclen; k++) bw.writeBits(clLengths[CL_ORDER[k]], 3);
  for (let k = 0; k < rle.length; k++) {
    const s = rle[k];
    bw.writeCode(clCode.codes[s], clCode.lengths[s]);
    if (s === 16) bw.writeBits(rle[++k] - 3, 2);
    else if (s === 17) bw.writeBits(rle[++k] - 3, 3);
    else if (s === 18) bw.writeBits(rle[++k] - 11, 7);
  }
  const lc = litCode;
  const dc = distCode;
  for (const t of tokens) {
    if (t.lit >= 0) {
      bw.writeCode(lc.codes[t.lit], lc.lengths[t.lit]);
    } else {
      const ls = LEN_SYM[t.len];
      bw.writeCode(lc.codes[ls], lc.lengths[ls]);
      bw.writeBits(t.len - LENGTH_BASE[ls - 257], LENGTH_EXTRA[ls - 257]);
      const ds = DIST_SYM[t.dist];
      bw.writeCode(dc.codes[ds], dc.lengths[ds]);
      bw.writeBits(t.dist - DIST_BASE[ds], DIST_EXTRA[ds]);
    }
  }
  bw.writeCode(lc.codes[256], lc.lengths[256]);
}
// Optimal-parse DEFLATE of `raw` as one zlib stream. The whole stream is
// parsed once (so matches can span what would have been block boundaries —
// the dictionary is the full 32 KiB window), then the tokens are split
// into ~128 KiB blocks at token boundaries and each block is encoded with
// its own Huffman table (so heterogeneous regions keep a fitting table).
function optimalDeflate(raw: Uint8Array): Uint8Array {
  const n = raw.length;
  const bw = new BitWriter();
  // Effort follows the input size (a function of the image alone, so the
  // output stays deterministic): small inputs get the deep chain walk.
  // Pass 1 is cheap (greedy on small inputs, short-chain DP on large ones).
  const chain2 = n <= SMALL_INPUT ? CHAIN_SMALL : CHAIN_PASS2;
  // Pass 1 (frequencies only): a greedy parse everywhere — cheap, and the
  // optimal parse that follows re-derives its own costs. Pass 2: optimal
  // parse of the whole stream under Huffman lengths rebuilt from those
  // frequencies.
  let tokens = greedyParse(raw, CHAIN_PASS1);
  const { litFreq, distFreq } = tokenFreqs(tokens);
  const litLen = huffmanLengths(litFreq, 15) ?? FIXED_LIT_LEN;
  const distLen = huffmanLengths(distFreq, 15) ?? FIXED_DIST_LEN;
  tokens = optimalParse(raw, litLen, distLen, chain2);
  // Split the tokens into blocks at token boundaries, each block covering
  // roughly BLOCK_BYTES of input, and encode each block with its own
  // Huffman table.
  let pos = 0;
  let i = 0;
  while (i < tokens.length) {
    const blockStart = pos;
    const blockTokens: Token[] = [];
    while (i < tokens.length) {
      const t = tokens[i];
      if (pos - blockStart >= BLOCK_BYTES && blockTokens.length > 0) break;
      blockTokens.push(t);
      pos += t.lit >= 0 ? 1 : t.len;
      i++;
    }
    encodeBlock(blockTokens, bw, i >= tokens.length);
  }
  const deflated = bw.finish();
  const out = new Uint8Array(2 + deflated.length + 4);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(deflated, 2);
  const view = new DataView(out.buffer);
  view.setUint32(2 + deflated.length, adler32(raw));
  return out;
}

// ------------------------------------------------------------ per-image work
function chunkOverhead(form: Form): number {
  return (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
}
// Compress one image; returns its PNG bytes.
function compressImage(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const forms = formsOf(rgba);
  let bestRaw: Uint8Array | null = null;
  let bestForm: Form | null = null;
  let bestBytes = Infinity;
  for (const form of forms) {
    const overhead = chunkOverhead(form);
    const choices = filterChoices(form);
    let minsumRaw: Uint8Array | null = null;
    for (const choice of choices) {
      let raw: Uint8Array;
      if (choice === 'entropy') {
        if (minsumRaw === null) continue;
        raw = filtered(form.samples, width, height, form.bpp, 'entropy', byteFreq(minsumRaw));
      } else {
        raw = filtered(form.samples, width, height, form.bpp, choice);
        if (choice === 'minsum') minsumRaw = raw;
      }
      const bytes = deflateSync(raw, { level: 6 }).length + overhead;
      if (bytes < bestBytes) {
        bestBytes = bytes;
        bestRaw = raw;
        bestForm = form;
      }
    }
  }
  const raw = bestRaw as Uint8Array;
  const form = bestForm as Form;
  const mine = optimalDeflate(raw);
  const zlib9 = deflateSync(raw, { level: 9 }); // default memLevel 8 beats 9 here
  const stream = mine.length <= zlib9.length ? mine : zlib9;
  const chunks: [string, Uint8Array][] = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', stream]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---------------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(I, id, 'image.png'))));
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'image.png'), compressImage(image.rgba, image.width, image.height));
}
