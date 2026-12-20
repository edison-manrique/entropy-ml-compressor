import { shannonEntropy, verifyRoundTrip } from './metrics.ts';
import {
  DEFAULT_CHUNK_SIZE,
  buildEml6Archive,
  buildRestoredFilename,
  crc32,
  detectArchiveFormat,
  parseEml5Archive,
  parseEml6Archive,
} from './fileFormat.ts';

export interface WasmExports {
  memory: WebAssembly.Memory;
  eml_version(): number;
  eml_in_ptr(): number;
  eml_out_ptr(): number;
  eml_io_capacity(): number;
  eml_arena_reset(): void;
  eml_arena_used(): number;
  eml_arena_peak(): number;
  eml_arena_capacity(): number;
  eml_last_error(): number;
  eml_avg_weights_ptr(): number;
  eml_trace_ptr(): number;
  eml_trace_points(): number;
  eml_num_experts(): number;
  eml_default_lr(): number;
  eml_crc32(len: number): number;
  eml_compress(inLen: number, lr: number, recordTrace: number): number;
  eml_decompress(compLen: number, origLen: number, lr: number): number;
  eml_gen_dataset(datasetId: number, len: number): number;
}

export interface WasmRunResult {
  inputBytes: Uint8Array;
  compressedBytes: Uint8Array;
  restoredBytes: Uint8Array;
  inputLen: number;
  compressedLen: number;
  compressMs: number;
  decompressMs: number;
  verified: boolean;
  firstDiff: number;
  crc32Value: number;
  sourceEntropyBpb: number;
  avgWeights: [number, number, number, number, number];
  trace: number[][]; // [points][5]
  arenaUsedAfter: number;
  arenaPeakBytes: number;
  arenaCapacityBytes: number;
  lrUsed: number;
}

export interface FileProgressEvent {
  currentBlock: number;
  totalBlocks: number;
  bytesDone: number;
  totalBytes: number;
  elapsedMs: number;
}

export interface FileCompressResult {
  archiveBytes: Uint8Array;
  outputFilename: string;
  origLen: number;
  outputLen: number;
  crc32Value: number;
  chunkSize: number;
  totalBlocks: number;
  storedBlocks: number;
  compressedBlocks: number;
  elapsedMs: number;
  arenaUsedAfter: number;
  arenaPeakBytes: number;
}

export interface FileDecompressResult {
  restoredBytes: Uint8Array;
  outputFilename: string;
  format: 'eml6' | 'eml5';
  archiveLen: number;
  origLen: number;
  crcOk: boolean;
  hasCrc: boolean;
  expectedCrc32: number;
  actualCrc32: number;
  totalBlocks: number;
  storedBlocks: number;
  compressedBlocks: number;
  elapsedMs: number;
  arenaUsedAfter: number;
}

const ERROR_MESSAGES: Record<number, string> = {
  1: 'Block exceeds the 2 MB WASM I/O arena limit.',
  2: 'Out of memory inside the 12 MB fixed Zig arena.',
  3: 'Compressed block exceeded the 2 MB I/O buffer.',
  4: 'Unknown dataset generator ID.',
};

const yieldToUi = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

export class EntropyWasmEngine {
  private readonly ex: WasmExports;

  private constructor(exportsObj: WasmExports) {
    this.ex = exportsObj;
  }

  static async loadFromUrl(url = './entropy_ml.wasm'): Promise<EntropyWasmEngine> {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(`Failed to fetch WASM binary (${res.status} ${res.statusText}).`);
    }
    const bytes = await res.arrayBuffer();
    return EntropyWasmEngine.instantiate(bytes);
  }

  static async instantiate(bytes: ArrayBuffer | Uint8Array): Promise<EntropyWasmEngine> {
    const source = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    const { instance } = await WebAssembly.instantiate(source, {});
    return new EntropyWasmEngine(instance.exports as unknown as WasmExports);
  }

  get version(): number {
    return this.ex.eml_version();
  }

  get defaultLr(): number {
    return this.ex.eml_default_lr();
  }

  get ioCapacity(): number {
    return this.ex.eml_io_capacity();
  }

  get arenaCapacity(): number {
    return this.ex.eml_arena_capacity();
  }

  computeCrc32(input: Uint8Array): number {
    if (input.length <= this.ioCapacity) {
      const inPtr = this.ex.eml_in_ptr();
      new Uint8Array(this.ex.memory.buffer, inPtr, input.length).set(input);
      return this.ex.eml_crc32(input.length) >>> 0;
    }
    return crc32(input);
  }

  generateDataset(datasetId: number, len: number): Uint8Array {
    if (len < 0 || len > this.ioCapacity) {
      throw new Error(`Dataset length must be between 0 and ${this.ioCapacity} bytes.`);
    }
    const written = this.ex.eml_gen_dataset(datasetId, len);
    const err = this.ex.eml_last_error();
    if (err !== 0 || written !== len) {
      throw new Error(ERROR_MESSAGES[err] ?? `Dataset generation failed (code ${err}).`);
    }
    this.assertZeroLeak();
    const inPtr = this.ex.eml_in_ptr();
    return new Uint8Array(this.ex.memory.buffer.slice(inPtr, inPtr + written));
  }

  compressBlock(block: Uint8Array, lr?: number, recordTrace = false): Uint8Array {
    if (block.length > this.ioCapacity) {
      throw new Error(ERROR_MESSAGES[1]);
    }
    const lrVal = lr ?? this.defaultLr;
    const inPtr = this.ex.eml_in_ptr();
    const outPtr = this.ex.eml_out_ptr();
    new Uint8Array(this.ex.memory.buffer, inPtr, block.length).set(block);
    const compLen = this.ex.eml_compress(block.length, lrVal, recordTrace ? 1 : 0);
    const err = this.ex.eml_last_error();
    if (err !== 0) {
      throw new Error(ERROR_MESSAGES[err] ?? `WASM compression error ${err}.`);
    }
    this.assertZeroLeak();
    return new Uint8Array(this.ex.memory.buffer.slice(outPtr, outPtr + compLen));
  }

  decompressBlock(comp: Uint8Array, origLen: number, lr?: number): Uint8Array {
    if (comp.length > this.ioCapacity || origLen > this.ioCapacity) {
      throw new Error(ERROR_MESSAGES[1]);
    }
    if (origLen === 0) return new Uint8Array(0);
    const lrVal = lr ?? this.defaultLr;
    const inPtr = this.ex.eml_in_ptr();
    const outPtr = this.ex.eml_out_ptr();
    new Uint8Array(this.ex.memory.buffer, inPtr, comp.length).set(comp);
    const restLen = this.ex.eml_decompress(comp.length, origLen, lrVal);
    const err = this.ex.eml_last_error();
    if (err !== 0) {
      throw new Error(ERROR_MESSAGES[err] ?? `WASM decompression error ${err}.`);
    }
    this.assertZeroLeak();
    return new Uint8Array(this.ex.memory.buffer.slice(outPtr, outPtr + restLen));
  }

  runRoundTrip(input: Uint8Array, lr?: number): WasmRunResult {
    const inLen = input.length;
    if (inLen > this.ioCapacity) {
      throw new Error(ERROR_MESSAGES[1]);
    }
    const lrVal = lr ?? this.defaultLr;
    const crcVal = this.computeCrc32(input);

    const t0 = performance.now();
    const compressedBytes = this.compressBlock(input, lrVal, true);
    const compressMs = performance.now() - t0;

    const wPtr = this.ex.eml_avg_weights_ptr();
    const wView = new Float32Array(this.ex.memory.buffer, wPtr, 5);
    const avgWeights: [number, number, number, number, number] = [
      wView[0],
      wView[1],
      wView[2],
      wView[3],
      wView[4],
    ];

    const tracePoints = this.ex.eml_trace_points();
    const numExp = this.ex.eml_num_experts();
    const tPtr = this.ex.eml_trace_ptr();
    const tView = new Float32Array(this.ex.memory.buffer, tPtr, tracePoints * numExp);
    const trace: number[][] = [];
    for (let i = 0; i < tracePoints; i += 1) {
      const base = i * numExp;
      trace.push([tView[base], tView[base + 1], tView[base + 2], tView[base + 3], tView[base + 4]]);
    }

    const t1 = performance.now();
    const restoredBytes = this.decompressBlock(compressedBytes, inLen, lrVal);
    const decompressMs = performance.now() - t1;

    const check = verifyRoundTrip(input, restoredBytes);

    return {
      inputBytes: input,
      compressedBytes,
      restoredBytes,
      inputLen: inLen,
      compressedLen: compressedBytes.length,
      compressMs,
      decompressMs,
      verified: check.ok,
      firstDiff: check.firstDiff,
      crc32Value: crcVal,
      sourceEntropyBpb: shannonEntropy(input),
      avgWeights,
      trace,
      arenaUsedAfter: this.ex.eml_arena_used(),
      arenaPeakBytes: this.ex.eml_arena_peak(),
      arenaCapacityBytes: this.ex.eml_arena_capacity(),
      lrUsed: lrVal,
    };
  }

  async compressFileChunked(
    input: Uint8Array,
    filename: string,
    options?: {
      chunkSize?: number;
      autoStore?: boolean;
      lr?: number;
      signal?: AbortSignal;
      onProgress?: (ev: FileProgressEvent) => void;
    },
  ): Promise<FileCompressResult> {
    const chunkSize = options?.chunkSize ?? DEFAULT_CHUNK_SIZE;
    const autoStore = options?.autoStore ?? true;
    const lrVal = options?.lr ?? this.defaultLr;
    const tStart = performance.now();
    const totalBlocks = input.length === 0 ? 0 : Math.ceil(input.length / chunkSize);
    const fileCrc = crc32(input);

    const blocks: { stored: boolean; payload: Uint8Array }[] = [];
    let storedBlocks = 0;
    let compressedBlocks = 0;
    let bytesDone = 0;

    for (let i = 0; i < totalBlocks; i += 1) {
      if (options?.signal?.aborted) {
        throw new Error('Compression cancelled.');
      }
      const start = i * chunkSize;
      const end = Math.min(start + chunkSize, input.length);
      const slice = input.subarray(start, end);

      const comp = this.compressBlock(slice, lrVal, false);
      const useStored = autoStore && comp.length >= slice.length;
      if (useStored) {
        storedBlocks += 1;
        blocks.push({ stored: true, payload: slice });
      } else {
        compressedBlocks += 1;
        blocks.push({ stored: false, payload: comp });
      }

      bytesDone = end;
      options?.onProgress?.({
        currentBlock: i + 1,
        totalBlocks,
        bytesDone,
        totalBytes: input.length,
        elapsedMs: performance.now() - tStart,
      });
      if (totalBlocks > 1 && i < totalBlocks - 1) {
        await yieldToUi();
      }
    }

    const archiveBytes = buildEml6Archive({
      filename,
      origLen: input.length,
      crc32Value: fileCrc,
      chunkSize,
      blocks,
    });

    return {
      archiveBytes,
      outputFilename: `${filename}.eml6`,
      origLen: input.length,
      outputLen: archiveBytes.length,
      crc32Value: fileCrc,
      chunkSize,
      totalBlocks,
      storedBlocks,
      compressedBlocks,
      elapsedMs: performance.now() - tStart,
      arenaUsedAfter: this.ex.eml_arena_used(),
      arenaPeakBytes: this.ex.eml_arena_peak(),
    };
  }

  async decompressFileChunked(
    archiveBytes: Uint8Array,
    archiveFilename: string,
    options?: {
      lr?: number;
      signal?: AbortSignal;
      onProgress?: (ev: FileProgressEvent) => void;
    },
  ): Promise<FileDecompressResult> {
    const lrVal = options?.lr ?? this.defaultLr;
    const tStart = performance.now();
    const fmt = detectArchiveFormat(archiveBytes);

    if (fmt === 'eml6') {
      const parsed = parseEml6Archive(archiveBytes);
      const out = new Uint8Array(parsed.origLen);
      let written = 0;

      for (let i = 0; i < parsed.blocks.length; i += 1) {
        if (options?.signal?.aborted) {
          throw new Error('Decompression cancelled.');
        }
        const blk = parsed.blocks[i];
        const decoded = blk.stored
          ? blk.payload
          : this.decompressBlock(blk.payload, blk.origLen, lrVal);
        out.set(decoded, written);
        written += blk.origLen;
        options?.onProgress?.({
          currentBlock: i + 1,
          totalBlocks: parsed.blocks.length,
          bytesDone: written,
          totalBytes: parsed.origLen,
          elapsedMs: performance.now() - tStart,
        });
        if (parsed.blocks.length > 1 && i < parsed.blocks.length - 1) {
          await yieldToUi();
        }
      }

      const actualCrc = crc32(out);
      const crcOk = parsed.hasCrc ? actualCrc === parsed.expectedCrc32 : true;

      return {
        restoredBytes: out,
        outputFilename: buildRestoredFilename(archiveFilename, parsed.filename),
        format: 'eml6',
        archiveLen: archiveBytes.length,
        origLen: parsed.origLen,
        crcOk,
        hasCrc: parsed.hasCrc,
        expectedCrc32: parsed.expectedCrc32,
        actualCrc32: actualCrc,
        totalBlocks: parsed.blocks.length,
        storedBlocks: parsed.storedBlocks,
        compressedBlocks: parsed.compressedBlocks,
        elapsedMs: performance.now() - tStart,
        arenaUsedAfter: this.ex.eml_arena_used(),
      };
    }

    if (fmt === 'eml5') {
      const parsed = parseEml5Archive(archiveBytes, archiveFilename);
      const restored = this.decompressBlock(parsed.payload, parsed.origLen, lrVal);
      const actualCrc = crc32(restored);
      options?.onProgress?.({
        currentBlock: 1,
        totalBlocks: 1,
        bytesDone: parsed.origLen,
        totalBytes: parsed.origLen,
        elapsedMs: performance.now() - tStart,
      });
      return {
        restoredBytes: restored,
        outputFilename: buildRestoredFilename(archiveFilename),
        format: 'eml5',
        archiveLen: archiveBytes.length,
        origLen: parsed.origLen,
        crcOk: true,
        hasCrc: false,
        expectedCrc32: 0,
        actualCrc32: actualCrc,
        totalBlocks: 1,
        storedBlocks: 0,
        compressedBlocks: 1,
        elapsedMs: performance.now() - tStart,
        arenaUsedAfter: this.ex.eml_arena_used(),
      };
    }

    throw new Error('Selected file is not a valid .eml6 or .eml5 archive.');
  }

  packEml6Single(filename: string, rawBytes: Uint8Array, compressedPayload: Uint8Array): Uint8Array {
    const useStored = compressedPayload.length >= rawBytes.length;
    return buildEml6Archive({
      filename,
      origLen: rawBytes.length,
      crc32Value: this.computeCrc32(rawBytes),
      chunkSize: Math.max(DEFAULT_CHUNK_SIZE, rawBytes.length || DEFAULT_CHUNK_SIZE),
      blocks: [{ stored: useStored, payload: useStored ? rawBytes : compressedPayload }],
    });
  }

  private assertZeroLeak(): void {
    const used = this.ex.eml_arena_used();
    if (used !== 0) {
      this.ex.eml_arena_reset();
      throw new Error(`Arena leak detected: ${used} bytes remained allocated.`);
    }
  }
}
