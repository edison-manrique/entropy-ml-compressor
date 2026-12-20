import test from 'node:test';
import assert from 'node:assert/strict';
import {
  averageSpeedup,
  averageSpeedupVsV6,
  bestBaselineBytes,
  bestBaselineName,
  calcBpb,
  calcGainVsBestStdPct,
  calcRatio,
  calcSavingsPct,
  calcThroughputKBs,
  countWinsAgainstStandards,
  filterRows,
  formatBytes,
  shannonEntropy,
  sortRows,
  verifyRoundTrip,
} from '../src/mods/metrics';
import {
  buildEml6Archive,
  crc32,
  detectArchiveFormat,
  parseEml5Archive,
  parseEml6Archive,
  sanitizeFilename,
} from '../src/mods/fileFormat';
import { NATIVE_BENCHMARK_ROWS } from '../src/mods/nativeData';

test('native benchmark suite shows 13/13 wins over zlib, bz2, and lzma', () => {
  assert.equal(NATIVE_BENCHMARK_ROWS.length, 13);
  assert.equal(countWinsAgainstStandards(NATIVE_BENCHMARK_ROWS), 13);
});

test('entropy RNG guard keeps expansion within +0.05%', () => {
  const entropyRows = NATIVE_BENCHMARK_ROWS.filter((r) => r.category === 'entropy');
  assert.equal(entropyRows.length, 3);
  for (const row of entropyRows) {
    const pct = calcSavingsPct(row.v7Bytes, row.rawBytes);
    assert.ok(pct <= 0.05, `${row.name} expanded by ${pct.toFixed(4)}%`);
  }
});

test('metrics math helpers handle normal and edge inputs', () => {
  assert.equal(calcSavingsPct(16384, 32768), -50);
  assert.equal(calcSavingsPct(0, 0), 0);
  assert.equal(calcRatio(32768, 8192), 4);
  assert.equal(calcRatio(100, 0), 0);
  assert.equal(calcBpb(16384, 32768), 4);
  assert.equal(calcThroughputKBs(32768, 500), 64);
  assert.ok(averageSpeedup(NATIVE_BENCHMARK_ROWS) > 10);
  assert.ok(averageSpeedupVsV6(NATIVE_BENCHMARK_ROWS) > 3.5);
  assert.equal(formatBytes(512), '512 B');
  assert.equal(formatBytes(2048), '2.00 KB');
  assert.equal(formatBytes(1048576), '1.00 MB');
});

test('baseline comparison selects smallest standard compressor accurately', () => {
  const textXor = NATIVE_BENCHMARK_ROWS.find((r) => r.id === 'text_xor13')!;
  assert.equal(bestBaselineBytes(textXor), 916);
  assert.equal(bestBaselineName(textXor), 'lzma -9');
  assert.ok(calcGainVsBestStdPct(textXor) < -10);

  const zigSrc = NATIVE_BENCHMARK_ROWS.find((r) => r.id === 'zig_source')!;
  assert.equal(bestBaselineBytes(zigSrc), 7440);
  assert.equal(bestBaselineName(zigSrc), 'bz2 -9');
});

test('filterRows and sortRows behave deterministically', () => {
  const chaos = filterRows(NATIVE_BENCHMARK_ROWS, 'chaos', '');
  assert.equal(chaos.length, 4);

  const q = filterRows(NATIVE_BENCHMARK_ROWS, 'all', 'lfsr');
  assert.equal(q.length, 1);
  assert.equal(q[0].id, 'lfsr15');

  const bySize = sortRows(NATIVE_BENCHMARK_ROWS, 'v7Bytes', 'asc');
  assert.equal(bySize[0].id, 'lfsr15');
  assert.ok(bySize[0].v7Bytes < bySize[bySize.length - 1].v7Bytes);
});

test('shannonEntropy and verifyRoundTrip detect equality and diffs', () => {
  const constant = new Uint8Array(256).fill(0x41);
  assert.equal(shannonEntropy(constant), 0);

  const uniform = new Uint8Array(256);
  for (let i = 0; i < 256; i += 1) uniform[i] = i;
  assert.ok(Math.abs(shannonEntropy(uniform) - 8) < 1e-9);

  const copy = uniform.slice();
  assert.deepEqual(verifyRoundTrip(uniform, copy), { ok: true, firstDiff: -1 });

  copy[42] ^= 1;
  assert.deepEqual(verifyRoundTrip(uniform, copy), { ok: false, firstDiff: 42 });
});

test('fileFormat CRC32, filename sanitization, EML6 framing, and EML5 detection work accurately', () => {
  const check = new TextEncoder().encode('123456789');
  assert.equal(crc32(check), 0xcbf43926);

  assert.equal(sanitizeFilename('../../etc/passwd'), 'passwd');
  assert.equal(sanitizeFilename('C:\\temp\\report.pdf'), 'report.pdf');
  assert.equal(sanitizeFilename(''), 'restored.bin');

  const payloadA = new TextEncoder().encode('abcd');
  const payloadB = new TextEncoder().encode('ef');
  const archive = buildEml6Archive({
    filename: 'datos_prueba.txt',
    origLen: 6,
    crc32Value: crc32(new TextEncoder().encode('abcdef')),
    chunkSize: 4,
    blocks: [
      { stored: true, payload: payloadA },
      { stored: true, payload: payloadB },
    ],
  });
  assert.equal(detectArchiveFormat(archive), 'eml6');
  const parsed = parseEml6Archive(archive);
  assert.equal(parsed.filename, 'datos_prueba.txt');
  assert.equal(parsed.blocks.length, 2);
  assert.equal(parsed.storedBlocks, 2);
  assert.equal(parsed.origLen, 6);

  const eml5 = new Uint8Array(16);
  eml5.set([0x45, 0x4d, 0x4c, 0x35], 0);
  new DataView(eml5.buffer).setBigUint64(4, 4n, true);
  assert.equal(detectArchiveFormat(eml5), 'eml5');
  assert.equal(parseEml5Archive(eml5).origLen, 4);
});
