import type { BenchmarkRow, DatasetCategory } from './nativeData.ts';

export type SortField = 'name' | 'v7Bytes' | 'savings' | 'gainVsBestStd' | 'v7CompressMs';
export type SortDir = 'asc' | 'desc';

export function calcSavingsPct(compressedBytes: number, rawBytes: number): number {
  if (rawBytes <= 0) return 0;
  return ((compressedBytes - rawBytes) / rawBytes) * 100;
}

export function calcRatio(rawBytes: number, compressedBytes: number): number {
  if (compressedBytes <= 0) return 0;
  return rawBytes / compressedBytes;
}

export function calcBpb(compressedBytes: number, rawBytes: number): number {
  if (rawBytes <= 0) return 0;
  return (compressedBytes * 8) / rawBytes;
}

export function calcThroughputKBs(bytes: number, elapsedMs: number): number {
  if (elapsedMs <= 0 || bytes <= 0) return 0;
  return bytes / 1024 / (elapsedMs / 1000);
}

export function bestBaselineBytes(row: Pick<BenchmarkRow, 'zlib9Bytes' | 'bz2Bytes' | 'lzma9Bytes'>): number {
  return Math.min(row.zlib9Bytes, row.bz2Bytes, row.lzma9Bytes);
}

export function bestBaselineName(row: Pick<BenchmarkRow, 'zlib9Bytes' | 'bz2Bytes' | 'lzma9Bytes'>): string {
  const min = bestBaselineBytes(row);
  if (row.lzma9Bytes === min) return 'lzma -9';
  if (row.bz2Bytes === min) return 'bz2 -9';
  return 'zlib -9';
}

export function calcGainVsBestStdPct(row: BenchmarkRow): number {
  const best = bestBaselineBytes(row);
  if (best <= 0) return 0;
  return ((row.v7Bytes - best) / best) * 100;
}

export function calcSpeedup(baseMs: number, fastMs: number): number {
  if (fastMs <= 0) return 0;
  return baseMs / fastMs;
}

export function countWinsAgainstStandards(rows: readonly BenchmarkRow[]): number {
  let wins = 0;
  for (const row of rows) {
    if (row.v7Bytes <= bestBaselineBytes(row)) wins += 1;
  }
  return wins;
}

export function filterRows(
  rows: readonly BenchmarkRow[],
  category: DatasetCategory | 'all',
  query: string,
): BenchmarkRow[] {
  const q = query.trim().toLowerCase();
  return rows.filter((row) => {
    if (category !== 'all' && row.category !== category) return false;
    if (!q) return true;
    return (
      row.name.toLowerCase().includes(q) ||
      row.description.toLowerCase().includes(q) ||
      row.dominantExpert.toLowerCase().includes(q)
    );
  });
}

export function sortRows(
  rows: readonly BenchmarkRow[],
  field: SortField,
  dir: SortDir,
): BenchmarkRow[] {
  const mult = dir === 'asc' ? 1 : -1;
  return [...rows].sort((a, b) => {
    switch (field) {
      case 'name':
        return a.name.localeCompare(b.name) * mult;
      case 'v7Bytes':
        return (a.v7Bytes - b.v7Bytes) * mult;
      case 'savings':
        return (calcSavingsPct(a.v7Bytes, a.rawBytes) - calcSavingsPct(b.v7Bytes, b.rawBytes)) * mult;
      case 'gainVsBestStd':
        return (calcGainVsBestStdPct(a) - calcGainVsBestStdPct(b)) * mult;
      case 'v7CompressMs':
        return (a.v7CompressMs - b.v7CompressMs) * mult;
    }
  });
}

export function shannonEntropy(bytes: Uint8Array): number {
  if (bytes.length === 0) return 0;
  const counts = new Uint32Array(256);
  for (let i = 0; i < bytes.length; i += 1) {
    counts[bytes[i]] += 1;
  }
  let h = 0;
  const len = bytes.length;
  for (let i = 0; i < 256; i += 1) {
    if (counts[i] === 0) continue;
    const p = counts[i] / len;
    h -= p * Math.log2(p);
  }
  return h;
}

export function verifyRoundTrip(original: Uint8Array, restored: Uint8Array): { ok: boolean; firstDiff: number } {
  if (original.length !== restored.length) {
    return { ok: false, firstDiff: Math.min(original.length, restored.length) };
  }
  for (let i = 0; i < original.length; i += 1) {
    if (original[i] !== restored[i]) {
      return { ok: false, firstDiff: i };
    }
  }
  return { ok: true, firstDiff: -1 };
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes.toLocaleString('en-US')} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(2)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatSignedPct(value: number, digits = 1): string {
  const fixed = value.toFixed(digits);
  if (Number(fixed) === 0) return `${(0).toFixed(digits)}%`;
  const sign = value > 0 ? '+' : '';
  return `${sign}${fixed}%`;
}

export function averageSpeedup(rows: readonly BenchmarkRow[]): number {
  if (rows.length === 0) return 0;
  let total = 0;
  for (const r of rows) {
    total += calcSpeedup(r.v4Ms, r.v7CompressMs);
  }
  return total / rows.length;
}

export function averageSpeedupVsV6(rows: readonly BenchmarkRow[]): number {
  if (rows.length === 0) return 0;
  let total = 0;
  for (const r of rows) {
    total += calcSpeedup(r.v6CompressMs, r.v7CompressMs);
  }
  return total / rows.length;
}
