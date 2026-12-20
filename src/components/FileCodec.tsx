import { For, Show, createSignal } from 'solid-js';
import {
  DEFAULT_CHUNK_SIZE,
  crc32Hex,
  detectArchiveFormat,
  parseEml5Archive,
  parseEml6Archive,
  type ArchiveFormat,
} from '../mods/fileFormat.ts';
import {
  calcRatio,
  calcSavingsPct,
  calcThroughputKBs,
  formatBytes,
  formatSignedPct,
  verifyRoundTrip,
} from '../mods/metrics.ts';
import type {
  EntropyWasmEngine,
  FileCompressResult,
  FileDecompressResult,
  FileProgressEvent,
} from '../mods/wasmBridge.ts';
import styles from '../styles/FileCodec.module.css';

export type FileMode = 'compress' | 'decompress';

export interface FileCodecProps {
  engine: EntropyWasmEngine | null;
  wasmError: string | null;
}

interface SelectedFileMeta {
  name: string;
  size: number;
  bytes: Uint8Array;
  detectedFormat: ArchiveFormat;
  headerSummary: string | null;
}

const CHUNK_OPTIONS = [
  { value: 16384, label: '16 KB' },
  { value: 32768, label: '32 KB' },
  { value: 65536, label: '64 KB' },
] as const;

function triggerDownload(bytes: Uint8Array, filename: string): void {
  const copy = new Uint8Array(bytes.length);
  copy.set(bytes);
  const blob = new Blob([copy.buffer], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function FileCodec(props: FileCodecProps) {
  const [mode, setMode] = createSignal<FileMode>('compress');
  const [chunkSize, setChunkSize] = createSignal<number>(DEFAULT_CHUNK_SIZE);
  const [autoStore, setAutoStore] = createSignal<boolean>(true);
  const [dragActive, setDragActive] = createSignal<boolean>(false);
  const [selected, setSelected] = createSignal<SelectedFileMeta | null>(null);
  const [busy, setBusy] = createSignal<boolean>(false);
  const [progress, setProgress] = createSignal<FileProgressEvent | null>(null);
  const [errorMsg, setErrorMsg] = createSignal<string | null>(null);
  const [compressRes, setCompressRes] = createSignal<FileCompressResult | null>(null);
  const [decompressRes, setDecompressRes] = createSignal<FileDecompressResult | null>(null);
  const [roundTripStatus, setRoundTripStatus] = createSignal<string | null>(null);
  let abortCtrl: AbortController | null = null;

  const inspectAndLoad = async (file: File) => {
    setErrorMsg(null);
    setCompressRes(null);
    setDecompressRes(null);
    setRoundTripStatus(null);
    setProgress(null);

    if (file.size > 16 * 1024 * 1024) {
      setErrorMsg('Browser files above 16 MB should be processed with the native Zig CLI (entropy_ml_v6 c / d).');
      return;
    }

    const bytes = new Uint8Array(await file.arrayBuffer());
    const fmt = detectArchiveFormat(bytes);
    let summary: string | null = null;

    if (fmt === 'eml6') {
      try {
        const parsed = parseEml6Archive(bytes);
        summary = `EML6 · origin "${parsed.filename}" · ${formatBytes(parsed.origLen)} · ${parsed.blocks.length} block(s) · CRC ${crc32Hex(parsed.expectedCrc32)}`;
        setMode('decompress');
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Malformed EML6 archive.');
        setMode('decompress');
      }
    } else if (fmt === 'eml5') {
      try {
        const parsed = parseEml5Archive(bytes, file.name);
        summary = `EML5 (legacy) · original length ${formatBytes(parsed.origLen)}`;
        setMode('decompress');
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Malformed EML5 archive.');
        setMode('decompress');
      }
    } else {
      setMode('compress');
    }

    setSelected({
      name: file.name,
      size: bytes.length,
      bytes,
      detectedFormat: fmt,
      headerSummary: summary,
    });
  };

  const handleFileInput = (e: Event) => {
    const input = e.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (file) void inspectAndLoad(file);
    input.value = '';
  };

  const handleDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) void inspectAndLoad(file);
  };

  const runAction = async () => {
    const eng = props.engine;
    const item = selected();
    if (!eng || !item) return;

    setErrorMsg(null);
    setRoundTripStatus(null);
    setBusy(true);
    setProgress({
      currentBlock: 0,
      totalBlocks: Math.max(1, Math.ceil(item.size / chunkSize())),
      bytesDone: 0,
      totalBytes: item.size,
      elapsedMs: 0,
    });

    abortCtrl = new AbortController();
    try {
      if (mode() === 'compress') {
        setDecompressRes(null);
        const res = await eng.compressFileChunked(item.bytes, item.name, {
          chunkSize: chunkSize(),
          autoStore: autoStore(),
          signal: abortCtrl.signal,
          onProgress: (ev) => setProgress(ev),
        });
        setCompressRes(res);
      } else {
        setCompressRes(null);
        const res = await eng.decompressFileChunked(item.bytes, item.name, {
          signal: abortCtrl.signal,
          onProgress: (ev) => setProgress(ev),
        });
        setDecompressRes(res);
        if (res.hasCrc && !res.crcOk) {
          setErrorMsg(
            `CRC32 mismatch: expected ${crc32Hex(res.expectedCrc32)}, got ${crc32Hex(res.actualCrc32)}. Archive may be corrupted.`,
          );
        }
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      abortCtrl = null;
      setBusy(false);
    }
  };

  const cancelRun = () => {
    abortCtrl?.abort();
  };

  const verifyCompressedArchive = async () => {
    const eng = props.engine;
    const item = selected();
    const res = compressRes();
    if (!eng || !item || !res) return;

    setBusy(true);
    setErrorMsg(null);
    setRoundTripStatus('Verifying byte-for-byte…');
    try {
      const dec = await eng.decompressFileChunked(res.archiveBytes, res.outputFilename, {
        onProgress: (ev) => setProgress(ev),
      });
      const cmp = verifyRoundTrip(item.bytes, dec.restoredBytes);
      if (cmp.ok && dec.crcOk) {
        setRoundTripStatus(`Exact Match (${dec.origLen.toLocaleString('en-US')} B · CRC ${crc32Hex(dec.actualCrc32)})`);
      } else {
        setRoundTripStatus(`Mismatch at byte ${cmp.firstDiff}`);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setRoundTripStatus(null);
    } finally {
      setBusy(false);
    }
  };

  const progressPct = () => {
    const p = progress();
    if (!p || p.totalBlocks === 0) return 0;
    return Math.min(100, (p.currentBlock / p.totalBlocks) * 100);
  };

  return (
    <div>
      <div class={styles.pageHeader}>
        <div class={styles.titleBlock}>
          <h1 class={styles.title}>File Compressor &amp; Decompressor</h1>
          <p class={styles.subtitle}>
            Compress any binary or text file into a chunked .eml6 archive with CRC32 verification and original filename
            metadata, or restore .eml6 and legacy .eml5 archives directly in WebAssembly.
          </p>
        </div>
        <div class={styles.metaLine}>EML6 container · CRC32 ISO-HDLC · 100% local (no uploads)</div>
      </div>

      <div class={styles.layout}>
        <aside class={styles.panel} aria-label="File codec controls">
          <div class={styles.field}>
            <span class={styles.label}>Operation mode</span>
            <div class={styles.segmented} role="tablist" aria-label="Compress or decompress mode">
              <button
                type="button"
                role="tab"
                aria-selected={mode() === 'compress' ? 'true' : 'false'}
                class={`${styles.segBtn} ${mode() === 'compress' ? styles.segBtnActive : ''}`}
                disabled={busy()}
                onClick={() => {
                  setMode('compress');
                  setErrorMsg(null);
                }}
              >
                Compress
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode() === 'decompress' ? 'true' : 'false'}
                class={`${styles.segBtn} ${mode() === 'decompress' ? styles.segBtnActive : ''}`}
                disabled={busy()}
                onClick={() => {
                  setMode('decompress');
                  setErrorMsg(null);
                }}
              >
                Decompress
              </button>
            </div>
          </div>

          <div class={styles.field}>
            <span class={styles.label}>
              <span>Select any file</span>
              <Show when={selected()}>
                {(f) => <span class={styles.labelValue}>{formatBytes(f().size)}</span>}
              </Show>
            </span>
            <label
              class={`${styles.dropZone} ${dragActive() ? styles.dropZoneActive : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              data-testid="file-dropzone"
            >
              <input
                type="file"
                class={styles.dropInput}
                onChange={handleFileInput}
                data-testid="file-codec-input"
              />
              <Show
                when={selected()}
                fallback={
                  <>
                    <span class={styles.dropPrimary}>Drop any file here or click to browse</span>
                    <span class={styles.dropHint}>
                      .eml6 / .eml5 archives auto-switch to Decompress mode
                    </span>
                  </>
                }
              >
                {(f) => (
                  <>
                    <span class={styles.dropPrimary}>{f().name}</span>
                    <span class={styles.dropMono}>
                      {formatBytes(f().size)} · detected: {f().detectedFormat.toUpperCase()}
                    </span>
                    <Show when={f().headerSummary}>
                      {(sum) => <span class={styles.dropHint}>{sum()}</span>}
                    </Show>
                  </>
                )}
              </Show>
            </label>
          </div>

          <Show when={mode() === 'compress'}>
            <div class={styles.field}>
              <span class={styles.label}>Block size (chunked streaming)</span>
              <div class={styles.chunkRow}>
                <For each={CHUNK_OPTIONS}>
                  {(opt) => (
                    <button
                      type="button"
                      disabled={busy()}
                      class={`${styles.chunkBtn} ${chunkSize() === opt.value ? styles.chunkBtnActive : ''}`}
                      onClick={() => setChunkSize(opt.value)}
                    >
                      {opt.label}
                    </button>
                  )}
                </For>
              </div>
            </div>

            <label class={styles.checkboxRow}>
              <input
                type="checkbox"
                checked={autoStore()}
                disabled={busy()}
                onChange={(e) => setAutoStore(e.currentTarget.checked)}
              />
              <span>
                Auto-store incompressible blocks raw (prevents .png, .zip, or encrypted files from expanding)
              </span>
            </label>
          </Show>

          <Show when={props.wasmError || errorMsg()}>
            <div class={styles.errorBanner} role="alert" data-testid="file-codec-error">
              {props.wasmError ?? errorMsg()}
            </div>
          </Show>

          <div class={styles.btnRow}>
            <button
              type="button"
              class={styles.primaryBtn}
              disabled={!props.engine || !selected() || busy()}
              onClick={() => void runAction()}
              data-testid="file-codec-run"
            >
              {busy()
                ? mode() === 'compress'
                  ? 'Compressing…'
                  : 'Decompressing…'
                : mode() === 'compress'
                  ? 'Compress to .eml6'
                  : 'Decompress Archive'}
            </button>
            <Show when={busy()}>
              <button type="button" class={styles.secondaryBtn} onClick={cancelRun}>
                Cancel
              </button>
            </Show>
          </div>
        </aside>

        <div class={styles.stage}>
          <Show when={busy() || progress()}>
            <div class={styles.card}>
              <div class={styles.cardHeader}>
                <h2 class={styles.cardTitle}>
                  {busy() ? 'Processing blocks in Zig WASM…' : 'Last run progress'}
                </h2>
                <span class={styles.cardMeta}>{progressPct().toFixed(0)}%</span>
              </div>
              <div class={styles.progressTrack}>
                <div class={styles.progressFill} style={{ width: `${progressPct()}%` }} />
              </div>
              <Show when={progress()}>
                {(p) => (
                  <div class={styles.progressMeta}>
                    <span>
                      Block {p().currentBlock} / {p().totalBlocks}
                    </span>
                    <span>
                      {formatBytes(p().bytesDone)} / {formatBytes(p().totalBytes)}
                    </span>
                    <span>
                      {p().elapsedMs.toFixed(0)} ms · {calcThroughputKBs(p().bytesDone, p().elapsedMs).toFixed(1)} KB/s
                    </span>
                  </div>
                )}
              </Show>
            </div>
          </Show>

          <Show when={compressRes()}>
            {(res) => {
              const delta = () => calcSavingsPct(res().outputLen, res().origLen);
              const ratio = () => calcRatio(res().origLen, res().outputLen);
              return (
                <section class={styles.card} data-testid="file-compress-result">
                  <div class={styles.cardHeader}>
                    <h2 class={styles.cardTitle}>Archive ready · {res().outputFilename}</h2>
                    <span class={styles.cardMeta}>CRC32 {crc32Hex(res().crc32Value)}</span>
                  </div>

                  <div class={styles.metaGrid}>
                    <div class={styles.metaCell}>
                      <span class={styles.metaLabel}>Original</span>
                      <span class={styles.metaVal}>{formatBytes(res().origLen)}</span>
                      <span class={styles.metaSub}>{res().origLen.toLocaleString('en-US')} B</span>
                    </div>
                    <div class={styles.metaCell}>
                      <span class={styles.metaLabel}>EML6 Size</span>
                      <span class={styles.metaVal}>{formatBytes(res().outputLen)}</span>
                      <span class={`${styles.metaSub} ${delta() <= 0 ? styles.okText : styles.warnText}`}>
                        {formatSignedPct(delta())} ({ratio().toFixed(2)}×)
                      </span>
                    </div>
                    <div class={styles.metaCell}>
                      <span class={styles.metaLabel}>Blocks</span>
                      <span class={styles.metaVal}>
                        {res().compressedBlocks}C / {res().storedBlocks}S
                      </span>
                      <span class={styles.metaSub}>
                        {res().totalBlocks} total ({res().chunkSize / 1024} KB)
                      </span>
                    </div>
                    <div class={styles.metaCell}>
                      <span class={styles.metaLabel}>Time &amp; Memory</span>
                      <span class={styles.metaVal}>{res().elapsedMs.toFixed(0)} ms</span>
                      <span class={styles.metaSub}>
                        {calcThroughputKBs(res().origLen, res().elapsedMs).toFixed(1)} KB/s · leak {res().arenaUsedAfter} B
                      </span>
                    </div>
                  </div>

                  <Show when={roundTripStatus()}>
                    {(msg) => (
                      <div class={msg().startsWith('Exact Match') ? styles.okText : styles.failText}>
                        {msg()}
                      </div>
                    )}
                  </Show>

                  <div class={styles.actionRow}>
                    <button
                      type="button"
                      class={styles.primaryBtn}
                      onClick={() => triggerDownload(res().archiveBytes, res().outputFilename)}
                      data-testid="file-download-btn"
                    >
                      Download {res().outputFilename}
                    </button>
                    <button
                      type="button"
                      class={styles.secondaryBtn}
                      disabled={busy()}
                      onClick={() => void verifyCompressedArchive()}
                      data-testid="file-verify-btn"
                    >
                      Verify Round-Trip Lossless
                    </button>
                  </div>
                </section>
              );
            }}
          </Show>

          <Show when={decompressRes()}>
            {(res) => (
              <section class={styles.card} data-testid="file-decompress-result">
                <div class={styles.cardHeader}>
                  <h2 class={styles.cardTitle}>Restored · {res().outputFilename}</h2>
                  <span class={styles.cardMeta}>
                    {res().format.toUpperCase()} · CRC32 {crc32Hex(res().actualCrc32)}
                  </span>
                </div>

                <div class={styles.metaGrid}>
                  <div class={styles.metaCell}>
                    <span class={styles.metaLabel}>Archive</span>
                    <span class={styles.metaVal}>{formatBytes(res().archiveLen)}</span>
                    <span class={styles.metaSub}>{res().archiveLen.toLocaleString('en-US')} B</span>
                  </div>
                  <div class={styles.metaCell}>
                    <span class={styles.metaLabel}>Restored</span>
                    <span class={styles.metaVal}>{formatBytes(res().origLen)}</span>
                    <span class={styles.metaSub}>{res().origLen.toLocaleString('en-US')} B</span>
                  </div>
                  <div class={styles.metaCell}>
                    <span class={styles.metaLabel}>Integrity</span>
                    <span class={`${styles.metaVal} ${res().crcOk ? styles.okText : styles.failText}`}>
                      {res().hasCrc ? (res().crcOk ? 'CRC OK' : 'CRC FAIL') : 'Legacy EML5'}
                    </span>
                    <span class={styles.metaSub}>
                      {res().compressedBlocks}C / {res().storedBlocks}S blocks
                    </span>
                  </div>
                  <div class={styles.metaCell}>
                    <span class={styles.metaLabel}>Time &amp; Memory</span>
                    <span class={styles.metaVal}>{res().elapsedMs.toFixed(0)} ms</span>
                    <span class={styles.metaSub}>
                      {calcThroughputKBs(res().origLen, res().elapsedMs).toFixed(1)} KB/s · leak {res().arenaUsedAfter} B
                    </span>
                  </div>
                </div>

                <div class={styles.actionRow}>
                  <button
                    type="button"
                    class={styles.primaryBtn}
                    onClick={() => triggerDownload(res().restoredBytes, res().outputFilename)}
                    data-testid="file-download-restored-btn"
                  >
                    Download {res().outputFilename}
                  </button>
                </div>
              </section>
            )}
          </Show>

          <Show when={!compressRes() && !decompressRes() && !busy()}>
            <div class={styles.emptyStage}>
              <h2 class={styles.emptyTitle}>Universal client-side file archive (.eml6)</h2>
              <p class={styles.emptyCopy}>
                All compression and decompression runs 100% locally inside your browser using the Zig 0.17.1
                WebAssembly engine. Files are split into deterministic chunks compatible with the native CLI
                (entropy_ml_v6 c / d).
              </p>
              <div class={styles.specList}>
                <div class={styles.specItem}>
                  <div class={styles.specHead}>Any file format</div>
                  <div class={styles.specText}>
                    Code, logs, CSV, JSON, firmware, images, or arbitrary binary streams up to 16 MB in browser.
                  </div>
                </div>
                <div class={styles.specItem}>
                  <div class={styles.specHead}>Auto-store protection</div>
                  <div class={styles.specText}>
                    Incompressible chunks (already-zipped or random data) are stored raw with only 5 B framing.
                  </div>
                </div>
                <div class={styles.specItem}>
                  <div class={styles.specHead}>CRC32 &amp; name recovery</div>
                  <div class={styles.specText}>
                    Verifies ISO-HDLC CRC32 integrity on restore and recovers the exact original UTF-8 filename.
                  </div>
                </div>
              </div>
            </div>
          </Show>
        </div>
      </div>
    </div>
  );
}
