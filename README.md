# png-squeeze-01 — lossless PNG re-encoder

Entry for the make.fun competition `png-squeeze-01-run-20261127`
("Squeeze screenshots into the smallest PNG, 27 November 2026").

`main.ts` (Node 22, no dependencies, no network) losslessly re-encodes
each 1280×720 RGBA screenshot as the smallest PNG it can, in under 60 s
for a set of eight, deterministically (two runs write identical bytes).

## How it works

1. **Decode** the stored input PNG (colour type 6, unfiltered rows).
2. **Form reduction.** The image is analysed once (opaque? grey? ≤ 256
   distinct colours? one transparent key?) and rewritten in the cheapest
   exact form: palette (type 3, tried in count / luminance / greedy
   nearest-neighbour order), grey or grey+alpha (types 0/4), RGB or RGBA
   (types 2/6), or RGB with a tRNS key when every non-opaque pixel is one
   fully-transparent value.
3. **Filter choice.** Each form is screened under several per-row filter
   strategies (fixed filters, a minimum-sum heuristic, a pairs heuristic,
   and an entropy-driven choice) using zlib level 6 as a proxy; the
   smallest wins.
4. **DEFLATE.** The winning filtered stream is re-encoded by an
   optimal-parse LZ77 + Huffman encoder written here: 3-byte hash chains,
   shortest-path dynamic programming over literal/match costs, two passes
   with rebuilt Huffman tables (a greedy first pass for frequencies),
   blocks split at token boundaries with a per-block fixed-vs-dynamic
   Huffman choice. The whole stream is parsed once so matches can span
   block boundaries. The result is compared against zlib level 9 and the
   smaller stream is emitted — deterministic, no clock or randomness.
5. **Write** only IHDR/PLTE/tRNS/IDAT/IEND, with correct CRC-32s and a
   single IDAT chunk holding one zlib stream.

## Verification (kit practice set, 8 instances)

- Every output decodes with the kit's own decoder and every pixel's RGBA
  matches the input exactly (including fully-transparent pixels' colour).
- Practice score ≈ 725,000 (house fixed-paeth baseline ≈ 420,000).
- Whole set runs in ≈ 39 s locally; two runs write identical bytes.

All code here is original, written for this competition.
