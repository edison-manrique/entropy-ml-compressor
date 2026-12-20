# Entropy ML Lab

Universal lossless **Mixture-of-Experts** entropy compressor written in **Zig 0.17.1** (zero external dependencies, zero-byte model header on raw streams, chunked `.eml6` archives with CRC32 + filename restoration + auto-store fallback), paired with automated native benchmarks (`-O ReleaseFast`) and a zero-GC **WebAssembly + SolidJS 2.0** interactive test bench & file compressor.

**Author:** Edison Manrique Chocce  
**License:** Apache-2.0

## Native Benchmarks (`N = 32,768 B`, Zig 0.17.1 `-O ReleaseFast`)

All `EML v6` runs pass 100% lossless round-trip verification and beat `zlib -9`, `bz2 -9`, and `lzma -9` on **13 / 13** datasets:

| Dataset | `zlib -9` | `bz2 -9` | `lzma -9` | `EML v5` | **`EML v6`** | `v6` Speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| urandom (det) | 32,784 B | 33,265 B | 32,828 B | 32,781 B | **32,782 B (+0.0%)** | 483 ms (2.43× vs v4) |
| LCG-32 (ANSI) | 32,784 B | 33,266 B | 32,828 B | 32,780 B | **32,779 B (+0.0%)** | 409 ms (2.86× vs v4) |
| xorshift32 | 32,784 B | 33,261 B | 32,828 B | 32,782 B | **32,782 B (+0.0%)** | 429 ms (2.90× vs v4) |
| Sine+noise (±3) | 28,529 B | 17,526 B | 21,896 B | 14,857 B | **14,485 B (−55.8%)** | 428 ms (2.81× vs v4) |
| MultiTone (±3) | 32,089 B | 22,864 B | 25,864 B | 18,340 B | **18,069 B (−44.9%)** | 440 ms (2.78× vs v4) |
| Logistic (±3) | 30,228 B | 18,098 B | 25,264 B | 17,761 B | **17,736 B (−45.9%)** | 423 ms (2.85× vs v4) |
| Henon2D (±2) | 29,163 B | 18,742 B | 24,848 B | 15,883 B | **15,610 B (−52.4%)** | 398 ms (2.96× vs v4) |
| XOR3 + 5% noise | 32,784 B | 33,262 B | 32,828 B | 10,181 B | **10,181 B (−68.9%)** | 414 ms (3.15× vs v4) |
| LCG16 + 5% noise | 32,784 B | 33,216 B | 32,828 B | 18,535 B | **18,535 B (−43.4%)** | 416 ms (3.11× vs v4) |
| LFSR-15 pure | 32,786 B | 4,702 B | 31,576 B | 458 B | **457 B (−98.6%)** | 507 ms (2.58× vs v4) |
| Rand→XOR3 | 32,784 B | 33,266 B | 32,828 B | 21,920 B | **21,920 B (−33.1%)** | 437 ms (2.63× vs v4) |
| Text^key(13B) | 1,014 B | 1,674 B | 916 B | 806 B | **786 B (−97.6%)** | 379 ms (3.07× vs v4) |
| Zig Source (32K) | 7,922 B | 7,440 B | 7,512 B | 6,888 B | **6,822 B (−79.2%)** | 369 ms (2.99× vs v4) |

## Repository Structure

```text
/zig                  Native Zig compressor (v4, v5, v6 optimized for Zig 0.17.1, wasm_entry.zig, build.zig)
/public               Compiled entropy_ml.wasm (v6) and favicon.svg
/src/styles           All CSS files (global.css + *.module.css)
/src/components       SolidJS 2.0 TSX UI components (BenchLab, FileCodec, LiveWasm, ArchitectureView)
/src/mods             Pure TypeScript modules (fileFormat, wasmBridge, metrics, nativeData)
/test                 Automated Node.js unit, EML6 framing, CRC32 & WASM verification tests
```

## Native Zig 0.17.1 Commands

```bash
zig test zig/entropy_ml_v6.zig -O ReleaseSafe
zig build bench -Doptimize=ReleaseFast
zig-out/bin/entropy_ml_v6 c input.bin output.eml6
zig-out/bin/entropy_ml_v6 d output.eml6 restored.bin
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
