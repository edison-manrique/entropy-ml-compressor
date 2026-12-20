import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { EntropyWasmEngine } from '../src/mods/wasmBridge';
import { crc32 } from '../src/mods/fileFormat';

const wasmBytes = fs.readFileSync(new URL('../public/entropy_ml.wasm', import.meta.url));

test('Zig 0.17.1 WASM engine loads, reports v6, and has zero arena leaks across hostile datasets', async () => {
  const engine = await EntropyWasmEngine.instantiate(wasmBytes);
  assert.equal(engine.version, 6);
  assert.ok(engine.arenaCapacity >= 24 * 1024 * 1024);

  const cases = [
    { id: 0, maxRatio: 1.01 }, // urandom
    { id: 3, maxRatio: 0.55 }, // Sine+noise
    { id: 5, maxRatio: 0.65 }, // Logistic
    { id: 7, maxRatio: 0.45 }, // XOR3+5%
    { id: 9, maxRatio: 0.08 }, // LFSR-15
    { id: 11, maxRatio: 0.30 }, // Text^key(13B)
  ];

  for (const c of cases) {
    const raw = engine.generateDataset(c.id, 4096);
    const res = engine.runRoundTrip(raw);
    assert.equal(res.verified, true, `round-trip failed for dataset ${c.id}`);
    assert.equal(res.arenaUsedAfter, 0, `arena leaked after dataset ${c.id}`);
    assert.equal(res.crc32Value, crc32(raw), `CRC32 mismatch between Zig WASM and TS on dataset ${c.id}`);
    assert.equal(res.trace.length, 64);
    assert.ok(
      res.compressedLen / res.inputLen <= c.maxRatio,
      `dataset ${c.id} ratio ${(res.compressedLen / res.inputLen).toFixed(3)} exceeded ${c.maxRatio}`,
    );
  }
});

test('Zig WASM chunked EML6 file compress/decompress handles mixed random+text with auto-store and CRC32 check', async () => {
  const engine = await EntropyWasmEngine.instantiate(wasmBytes);
  const randBlock = engine.generateDataset(0, 1024);
  const textBlock = new TextEncoder().encode('static inline int clamp(int x){return x;}\n'.repeat(25));
  const mixed = new Uint8Array(randBlock.length + textBlock.length);
  mixed.set(randBlock, 0);
  mixed.set(textBlock, randBlock.length);

  const compressed = await engine.compressFileChunked(mixed, 'mixed_sample.bin', {
    chunkSize: 1024,
    autoStore: true,
  });
  assert.equal(compressed.arenaUsedAfter, 0);
  assert.ok(compressed.storedBlocks >= 1, 'expected random chunk to auto-store raw');
  assert.ok(compressed.compressedBlocks >= 1, 'expected text chunk to compress');
  assert.ok(compressed.outputLen < mixed.length);

  const restored = await engine.decompressFileChunked(compressed.archiveBytes, compressed.outputFilename);
  assert.equal(restored.arenaUsedAfter, 0);
  assert.equal(restored.crcOk, true);
  assert.equal(restored.outputFilename, 'mixed_sample.bin');
  assert.deepEqual(restored.restoredBytes, mixed);

  // Flip CRC32 header byte and confirm detection
  const tampered = compressed.archiveBytes.slice();
  tampered[17] ^= 0xff;
  const bad = await engine.decompressFileChunked(tampered, compressed.outputFilename);
  assert.equal(bad.crcOk, false);
});

test('Zig WASM engine handles empty 0-byte file EML6 round-trip cleanly', async () => {
  const engine = await EntropyWasmEngine.instantiate(wasmBytes);
  const empty = new Uint8Array(0);
  const comp = await engine.compressFileChunked(empty, 'empty.txt');
  assert.equal(comp.totalBlocks, 0);
  const dec = await engine.decompressFileChunked(comp.archiveBytes, comp.outputFilename);
  assert.equal(dec.crcOk, true);
  assert.equal(dec.origLen, 0);
  assert.equal(dec.outputFilename, 'empty.txt');
});
