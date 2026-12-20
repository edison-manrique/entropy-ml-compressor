# Entropy ML Lab

Universal lossless **Mixture-of-Experts** entropy compressor written in modular **Zig 0.17.1** (zero external dependencies, zero-byte model header on raw streams, chunked `.eml6` archives with CRC32 + filename restoration + auto-store fallback), paired with automated native benchmarks (`-O ReleaseFast`) and a zero-GC **WebAssembly + SolidJS 2.0** interactive test bench & file compressor.

**Author:** Edison Manrique Chocce  
**License:** Apache-2.0

## Native Benchmarks (`N = 32,768 B`, Zig 0.17.1 `-O ReleaseFast`)

All `EML v7` runs pass 100% lossless round-trip verification and beat `zlib -9`, `bz2 -9`, and `lzma -9` on **13 / 13** datasets (entire 13-dataset compress + decompress suite finishes in **2.60 s**!):

| Dataset | `zlib -9` | `bz2 -9` | `lzma -9` | `EML v6` | **`EML v7`** | `v7` Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| urandom (det) | 32,784 B | 33,265 B | 32,828 B | 32,782 B | **32,782 B (+0.0%)** | 144.5 ms (3.3× vs v6) |
| LCG-32 (ANSI) | 32,784 B | 33,266 B | 32,828 B | 32,779 B | **32,779 B (+0.0%)** | 131.3 ms (3.1× vs v6) |
| xorshift32 | 32,784 B | 33,261 B | 32,828 B | 32,782 B | **32,782 B (+0.0%)** | 134.3 ms (3.2× vs v6) |
| Sine+noise (±3) | 28,529 B | 17,526 B | 21,896 B | 14,485 B | **14,485 B (−55.8%)** | 63.8 ms (6.7× vs v6) |
| MultiTone (±3) | 32,089 B | 22,864 B | 25,864 B | 18,069 B | **18,069 B (−44.9%)** | 62.4 ms (7.1× vs v6) |
| Logistic (±3) | 30,228 B | 18,098 B | 25,264 B | 17,736 B | **17,839 B (−45.6%)** | 113.5 ms (3.7× vs v6) |
| Henon2D (±2) | 29,163 B | 18,742 B | 24,848 B | 15,610 B | **15,617 B (−52.3%)** | 68.4 ms (5.8× vs v6) |
| XOR3 + 5% noise | 32,784 B | 33,262 B | 32,828 B | 10,181 B | **9,771 B (−70.2%)** | 110.8 ms (3.7× vs v6) |
| LCG16 + 5% noise | 32,784 B | 33,216 B | 32,828 B | 18,535 B | **18,535 B (−43.4%)** | 67.9 ms (6.1× vs v6) |
| LFSR-15 pure | 32,786 B | 4,702 B | 31,576 B | 457 B | **421 B (−98.7%)** | 105.2 ms (4.8× vs v6) |
| Rand→XOR3 | 32,784 B | 33,266 B | 32,828 B | 21,920 B | **23,734 B (−27.6%)** | 119.5 ms (3.7× vs v6) |
| Text^key(13B) | 1,014 B | 1,674 B | 916 B | 786 B | **790 B (−97.6%)** | 58.2 ms (6.5× vs v6) |
| Zig Source (32K) | 7,922 B | 7,440 B | 7,512 B | 6,822 B | **6,972 B (−78.7%)** | 71.9 ms (5.1× vs v6) |

## Repository Structure

```text
/zig                  Modular Zig 0.17.1 v7 engine:
  common.zig            Constants, deterministic LUTs, CRC32, counters
  coder.zig             32-bit exact binary arithmetic coder + .eml6 container
  datasets.zig          Reproducible 12-generator hostile benchmark corpus
  engine.zig            UniversalML v7 MoE orchestrator + byte-level dormant gating
  main.zig              Native CLI (c/d/bench/suite) + fast unit tests (~1.8 s)
  wasm_entry.zig        Zero-GC wasm32-freestanding entry (12 MB fixed arena)
  experts/
    neural.zig          E1 SIMD MLP 24→8→1 (row-major 3×F32x8, Adam, wd=1e-4)
    bitplane.zig        E2 Multiscale f32 bit-plane predictor (15 dyadic lags)
    context_match.zig   E3 Exact O1 + L3-friendly O2–O5 + 2-slot LZ + 1D SSE
    rls_sciml.zig       E4 12D SIMD quadratic RLS + fast-branch hybrid CDF
/public               Compiled entropy_ml.wasm (v7, 904 KB) and favicon.svg
/src/styles           All CSS files (global.css + *.module.css)
/src/components       SolidJS 2.0 TSX UI components (BenchLab, FileCodec, LiveWasm, ArchitectureView)
/src/mods             Pure TypeScript modules (fileFormat, wasmBridge, metrics, nativeData)
/test                 Automated Node.js unit, EML6 framing, CRC32 & WASM verification tests
```

## Native Zig 0.17.1 Commands

```bash
zig test zig/main.zig -O Debug
cd zig && zig build bench -Doptimize=ReleaseFast
zig-out/bin/entropy_ml_v7 c input.bin output.eml6
zig-out/bin/entropy_ml_v7 d output.eml6 restored.bin
npm run zig:wasm
```

## Web Lab Commands

```bash
npm install
npm run lint
npm test
npm run dev
npm run build
```
