export const EML6_MAGIC = new Uint8Array([0x45, 0x4d, 0x4c, 0x36]); // "EML6"
export const EML5_MAGIC = new Uint8Array([0x45, 0x4d, 0x4c, 0x35]); // "EML5"

export const EML6_FLAG_STORED = 0x01;
export const EML6_FLAG_HAS_CRC = 0x02;
export const EML6_FLAG_CHUNKED = 0x04;
export const EML6_HEADER_BASE = 23;
export const DEFAULT_CHUNK_SIZE = 32768;

export type ArchiveFormat = 'eml6' | 'eml5' | 'raw';

export interface Eml6Block {
  flags: number;
  stored: boolean;
  payload: Uint8Array;
  origLen: number;
}

export interface ParsedEml6 {
  format: 'eml6';
  flags: number;
  chunkSize: number;
  origLen: number;
  expectedCrc32: number;
  hasCrc: boolean;
  chunked: boolean;
  filename: string;
  blocks: Eml6Block[];
  storedBlocks: number;
  compressedBlocks: number;
}

export interface ParsedEml5 {
  format: 'eml5';
  origLen: number;
  payload: Uint8Array;
}

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i += 1) {
    let c = i;
    for (let j = 0; j < 8; j += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export function crc32(data: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < data.length; i += 1) {
    c = CRC32_TABLE[(c ^ data[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function crc32Hex(value: number): string {
  return (value >>> 0).toString(16).padStart(8, '0');
}

export function sanitizeFilename(rawName: string): string {
  const base = rawName.split(/[\\/]/).pop() ?? 'file.bin';
  const cleaned = base.replace(/[\x00-\x1f\x7f]/g, '').trim();
  const safe = cleaned.length > 0 && cleaned !== '.' && cleaned !== '..' ? cleaned : 'restored.bin';
  const enc = new TextEncoder().encode(safe);
  if (enc.length <= 1024) return safe;
  // Truncate safely on UTF-8 bytes
  return new TextDecoder('utf-8', { fatal: false }).decode(enc.slice(0, 1024));
}

export function detectArchiveFormat(bytes: Uint8Array): ArchiveFormat {
  if (bytes.length >= 4) {
    if (
      bytes[0] === EML6_MAGIC[0] &&
      bytes[1] === EML6_MAGIC[1] &&
      bytes[2] === EML6_MAGIC[2] &&
      bytes[3] === EML6_MAGIC[3]
    ) {
      return 'eml6';
    }
    if (
      bytes[0] === EML5_MAGIC[0] &&
      bytes[1] === EML5_MAGIC[1] &&
      bytes[2] === EML5_MAGIC[2] &&
      bytes[3] === EML5_MAGIC[3]
    ) {
      return 'eml5';
    }
  }
  return 'raw';
}

export function buildEml6Archive(params: {
  filename: string;
  origLen: number;
  crc32Value: number;
  chunkSize: number;
  blocks: { stored: boolean; payload: Uint8Array }[];
}): Uint8Array {
  const safeName = sanitizeFilename(params.filename);
  const nameBytes = new TextEncoder().encode(safeName);
  const cs = params.chunkSize > 0 ? params.chunkSize : DEFAULT_CHUNK_SIZE;

  let bodyBytes = 0;
  for (const b of params.blocks) {
    bodyBytes += 5 + b.payload.length;
  }

  const totalLen = EML6_HEADER_BASE + nameBytes.length + bodyBytes;
  const out = new Uint8Array(totalLen);
  const view = new DataView(out.buffer);

  out.set(EML6_MAGIC, 0);
  out[4] = EML6_FLAG_HAS_CRC | EML6_FLAG_CHUNKED;
  view.setUint32(5, cs >>> 0, true);
  view.setBigUint64(9, BigInt(params.origLen), true);
  view.setUint32(17, params.crc32Value >>> 0, true);
  view.setUint16(21, nameBytes.length, true);
  out.set(nameBytes, EML6_HEADER_BASE);

  let cursor = EML6_HEADER_BASE + nameBytes.length;
  for (const b of params.blocks) {
    out[cursor] = b.stored ? EML6_FLAG_STORED : 0;
    view.setUint32(cursor + 1, b.payload.length >>> 0, true);
    out.set(b.payload, cursor + 5);
    cursor += 5 + b.payload.length;
  }

  return out;
}

export function parseEml6Archive(bytes: Uint8Array): ParsedEml6 {
  if (bytes.length < EML6_HEADER_BASE || detectArchiveFormat(bytes) !== 'eml6') {
    throw new Error('Invalid EML6 archive header.');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const flags = bytes[4];
  const chunkSize = view.getUint32(5, true) || DEFAULT_CHUNK_SIZE;
  const origLenBig = view.getBigUint64(9, true);
  if (origLenBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new Error('Archive original length exceeds safe browser limit.');
  }
  const origLen = Number(origLenBig);
  const expectedCrc32 = view.getUint32(17, true);
  const nameLen = view.getUint16(21, true);
  const headerEnd = EML6_HEADER_BASE + nameLen;
  if (bytes.length < headerEnd) {
    throw new Error('Truncated EML6 filename header.');
  }
  const rawName = new TextDecoder('utf-8', { fatal: false }).decode(bytes.subarray(EML6_HEADER_BASE, headerEnd));
  const filename = sanitizeFilename(rawName);
  const hasCrc = (flags & EML6_FLAG_HAS_CRC) !== 0;
  const chunked = (flags & EML6_FLAG_CHUNKED) !== 0;

  const blocks: Eml6Block[] = [];
  let storedBlocks = 0;
  let compressedBlocks = 0;
  let cursor = headerEnd;

  if (!chunked) {
    if (bytes.length < cursor + 4) {
      throw new Error('Truncated EML6 single-block header.');
    }
    const payloadLen = view.getUint32(cursor, true);
    cursor += 4;
    if (bytes.length < cursor + payloadLen) {
      throw new Error('Truncated EML6 payload.');
    }
    const stored = (flags & EML6_FLAG_STORED) !== 0;
    if (stored) storedBlocks += 1;
    else compressedBlocks += 1;
    blocks.push({
      flags,
      stored,
      payload: bytes.subarray(cursor, cursor + payloadLen),
      origLen,
    });
  } else {
    let remaining = origLen;
    while (remaining > 0) {
      if (bytes.length < cursor + 5) {
        throw new Error('Truncated EML6 chunk header.');
      }
      const bflags = bytes[cursor];
      const payloadLen = view.getUint32(cursor + 1, true);
      cursor += 5;
      if (bytes.length < cursor + payloadLen) {
        throw new Error('Truncated EML6 chunk payload.');
      }
      const blockOrigLen = Math.min(chunkSize, remaining);
      const stored = (bflags & EML6_FLAG_STORED) !== 0;
      if (stored) {
        if (payloadLen !== blockOrigLen) {
          throw new Error('Corrupted EML6 stored block size.');
        }
        storedBlocks += 1;
      } else {
        compressedBlocks += 1;
      }
      blocks.push({
        flags: bflags,
        stored,
        payload: bytes.subarray(cursor, cursor + payloadLen),
        origLen: blockOrigLen,
      });
      cursor += payloadLen;
      remaining -= blockOrigLen;
    }
  }

  return {
    format: 'eml6',
    flags,
    chunkSize,
    origLen,
    expectedCrc32,
    hasCrc,
    chunked,
    filename,
    blocks,
    storedBlocks,
    compressedBlocks,
  };
}

export function parseEml5Archive(bytes: Uint8Array, fallbackName = 'restored.bin'): ParsedEml5 {
  if (bytes.length < 12 || detectArchiveFormat(bytes) !== 'eml5') {
    throw new Error('Invalid EML5 archive header.');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const origLenBig = view.getBigUint64(4, true);
  if (origLenBig > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new Error('EML5 archive length exceeds safe browser limit.');
  }
  void fallbackName;
  return {
    format: 'eml5',
    origLen: Number(origLenBig),
    payload: bytes.subarray(12),
  };
}

export function buildCompressedFilename(origName: string): string {
  const safe = sanitizeFilename(origName);
  return `${safe}.eml6`;
}

export function buildRestoredFilename(archiveName: string, embeddedName?: string): string {
  if (embeddedName && embeddedName.length > 0) return sanitizeFilename(embeddedName);
  const safe = sanitizeFilename(archiveName);
  if (safe.toLowerCase().endsWith('.eml6') || safe.toLowerCase().endsWith('.eml5')) {
    const stripped = safe.slice(0, -5);
    return stripped.length > 0 ? stripped : 'restored.bin';
  }
  return `${safe}.restored`;
}
