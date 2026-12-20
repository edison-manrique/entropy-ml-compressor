import { For, Show, createSignal, untrack } from 'solid-js';
import { EXPERTS, NATIVE_BENCHMARK_ROWS } from '../mods/nativeData.ts';
import {
  calcBpb,
  calcRatio,
  calcSavingsPct,
  calcThroughputKBs,
  formatBytes,
  formatSignedPct,
} from '../mods/metrics.ts';
import type { EntropyWasmEngine, WasmRunResult } from '../mods/wasmBridge.ts';
import { ExpertTraceChart } from './ExpertTraceChart.tsx';
import styles from '../styles/LiveWasm.module.css';

export type InputSourceMode = 'dataset' | 'text' | 'file';

export interface LiveWasmProps {
  engine: EntropyWasmEngine | null;
  wasmError: string | null;
  initialDatasetId: number;
}

const WASM_DATASETS = NATIVE_BENCHMARK_ROWS.filter((r) => r.wasmDatasetId !== null);
const SIZE_OPTIONS = [1024, 2048, 4096, 8192] as const;

const DEFAULT_SAMPLE_TEXT = `// Entropy ML v6 live test payload
const mix = (x: number, k: number) => ((x ^ (x >>> 16)) * k) >>> 0;
export function encodeBlock(bytes: Uint8Array): number {
  let acc = 0;
  for (let i = 0; i < bytes.length; i += 1) {
    acc = (acc + bytes[i] * (i & 7)) & 0xffffffff;
  }
  return acc;
}
`.repeat(6);

function toHexPreview(bytes: Uint8Array, limit = 96): string {
  const slice = bytes.slice(0, limit);
  const parts: string[] = [];
  for (let i = 0; i < slice.length; i += 1) {
    parts.push(slice[i].toString(16).padStart(2, '0'));
  }
  return parts.join(' ') + (bytes.length > limit ? ' …' : '');
}

export function LiveWasm(props: LiveWasmProps) {
  const [mode, setMode] = createSignal<InputSourceMode>('dataset');
  const [datasetId, setDatasetId] = createSignal<number>(untrack(() => props.initialDatasetId));
  const [size, setSize] = createSignal<number>(4096);
  const [lr, setLr] = createSignal<number>(0.0085);
  const [textInput, setTextInput] = createSignal<string>(DEFAULT_SAMPLE_TEXT);
  const [uploadedFile, setUploadedFile] = createSignal<{ name: string; bytes: Uint8Array } | null>(null);
  const [busy, setBusy] = createSignal<boolean>(false);
  const [runError, setRunError] = createSignal<string | null>(null);
  const [result, setResult] = createSignal<WasmRunResult | null>(null);
  const [lastLabel, setLastLabel] = createSignal<string>('');

  const handleFileChange = async (e: Event) => {
    const input = e.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    if (file.size > 512 * 1024) {
      setRunError('Please keep browser test files under 512 KB. Use the native Zig CLI for larger archives.');
      return;
    }
    setRunError(null);
    const buf = new Uint8Array(await file.arrayBuffer());
    setUploadedFile({ name: file.name, bytes: buf });
  };

  const execute = async () => {
    const eng = props.engine;
    if (!eng) return;
    setBusy(true);
    setRunError(null);
    await new Promise((r) => setTimeout(r, 16));
    try {
      let raw: Uint8Array;
      let label: string;
      if (mode() === 'dataset') {
        const meta = WASM_DATASETS.find((d) => d.wasmDatasetId === datasetId());
        raw = eng.generateDataset(datasetId(), size());
        label = `${meta?.name ?? `Dataset #${datasetId()}`} (${formatBytes(size())})`;
      } else if (mode() === 'text') {
        raw = new TextEncoder().encode(textInput());
        if (raw.length === 0) {
          throw new Error('Enter at least 1 byte of text to compress.');
        }
        label = `Custom text (${formatBytes(raw.length)})`;
      } else {
        const f = uploadedFile();
        if (!f) {
          throw new Error('Select a local file before compressing.');
        }
        raw = f.bytes;
        label = `${f.name} (${formatBytes(f.bytes.length)})`;
      }
      const res = eng.runRoundTrip(raw, lr());
      setResult(res);
      setLastLabel(label);
    } catch (err) {
      setRunError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const downloadEml6 = () => {
    const eng = props.engine;
    const res = result();
    if (!eng || !res) return;
    const baseName =
      mode() === 'file' && uploadedFile()
        ? uploadedFile()!.name
        : `entropy_ml_v6_${res.inputLen}B.bin`;
    const packed = eng.packEml6Single(baseName, res.inputBytes, res.compressedBytes);
    const copy = new Uint8Array(packed.length);
    copy.set(packed);
    const blob = new Blob([copy.buffer], { type: 'application/octet-stream' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${baseName}.eml6`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div class={styles.layout}>
      {/* Left control rail */}
      <aside class={styles.panel} aria-label="WebAssembly test parameters">
        <div>
          <h1 class={styles.panelTitle}>WASM Compression Lab</h1>
          <p class={styles.panelSub}>
            Runs compiled Zig 0.17.1 (entropy_ml.wasm, zero-GC arena) directly in your browser.
          </p>
        </div>

        <div class={styles.field}>
          <span class={styles.label}>Input source</span>
          <div class={styles.segmented} role="tablist" aria-label="Input source type">
            <button
              type="button"
              role="tab"
              aria-selected={mode() === 'dataset' ? 'true' : 'false'}
              class={`${styles.segBtn} ${mode() === 'dataset' ? styles.segBtnActive : ''}`}
              onClick={() => setMode('dataset')}
            >
              Generator
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode() === 'text' ? 'true' : 'false'}
              class={`${styles.segBtn} ${mode() === 'text' ? styles.segBtnActive : ''}`}
              onClick={() => setMode('text')}
            >
              Text
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode() === 'file' ? 'true' : 'false'}
              class={`${styles.segBtn} ${mode() === 'file' ? styles.segBtnActive : ''}`}
              onClick={() => setMode('file')}
            >
              File
            </button>
          </div>
        </div>

        <Show when={mode() === 'dataset'}>
          <div class={styles.field}>
            <label class={styles.label} for="wasm-dataset-select">
              Hostile generator (Zig)
            </label>
            <select
              id="wasm-dataset-select"
              class={styles.select}
              value={datasetId()}
              onChange={(e) => setDatasetId(Number(e.currentTarget.value))}
            >
              <For each={WASM_DATASETS}>
                {(ds) => (
                  <option value={ds.wasmDatasetId ?? 0}>
                    {ds.name} ({ds.dominantExpert.toUpperCase()})
                  </option>
                )}
              </For>
            </select>
          </div>

          <div class={styles.field}>
            <span class={styles.label}>Sample length</span>
            <div class={styles.sizeRow}>
              <For each={SIZE_OPTIONS}>
                {(opt) => (
                  <button
                    type="button"
                    class={`${styles.sizeBtn} ${size() === opt ? styles.sizeBtnActive : ''}`}
                    onClick={() => setSize(opt)}
                  >
                    {opt / 1024}K
                  </button>
                )}
              </For>
            </div>
          </div>
        </Show>

        <Show when={mode() === 'text'}>
          <div class={styles.field}>
            <label class={styles.label} for="wasm-text-input">
              <span>UTF-8 payload</span>
              <span class={styles.labelValue}>{new TextEncoder().encode(textInput()).length} B</span>
            </label>
            <textarea
              id="wasm-text-input"
              class={styles.textarea}
              value={textInput()}
              onInput={(e) => setTextInput(e.currentTarget.value)}
            />
          </div>
        </Show>

        <Show when={mode() === 'file'}>
          <div class={styles.field}>
            <span class={styles.label}>Local binary file (max 512 KB)</span>
            <label class={styles.fileDrop}>
              <input
                type="file"
                class={styles.fileInputHidden}
                onChange={handleFileChange}
              />
              <Show
                when={uploadedFile()}
                fallback={<span>Click to choose a file for lossless round-trip</span>}
              >
                {(f) => (
                  <span>
                    {f().name} ({formatBytes(f().bytes.length)})
                  </span>
                )}
              </Show>
            </label>
          </div>
        </Show>

        <div class={styles.field}>
          <label class={styles.label} for="wasm-lr-range">
            <span>MLP learning rate (Adam)</span>
            <span class={styles.labelValue}>{lr().toFixed(4)}</span>
          </label>
          <input
            id="wasm-lr-range"
            type="range"
            class={styles.range}
            min="0.002"
            max="0.02"
            step="0.0005"
            value={lr()}
            onInput={(e) => setLr(Number(e.currentTarget.value))}
          />
        </div>

        <Show when={props.wasmError || runError()}>
          <div class={styles.errorBanner} role="alert">
            {props.wasmError ?? runError()}
          </div>
        </Show>

        <div class={styles.btnRow}>
          <button
            type="button"
            class={styles.primaryBtn}
            disabled={!props.engine || busy()}
            onClick={execute}
          >
            {busy() ? 'Compressing & Verifying…' : 'Compress & Verify Lossless'}
          </button>
          <button
            type="button"
            class={styles.secondaryBtn}
            disabled={!result()}
            onClick={downloadEml6}
          >
            Download .eml6 Archive
          </button>
        </div>
      </aside>

      {/* Right stage */}
      <div class={styles.stage}>
        <Show
          when={result()}
          fallback={
            <div class={styles.emptyStage}>
              <p>Select a Zig dataset, enter UTF-8 text, or pick a file, then press Compress &amp; Verify Lossless.</p>
            </div>
          }
        >
          {(res) => {
            const savings = () => calcSavingsPct(res().compressedLen, res().inputLen);
            const ratio = () => calcRatio(res().inputLen, res().compressedLen);
            const bpb = () => calcBpb(res().compressedLen, res().inputLen);
            return (
              <>
                <div class={styles.metricsRow} data-testid="wasm-metrics">
                  <div class={styles.metricCell}>
                    <div class={styles.metricLabel}>Compressed Size</div>
                    <div class={styles.metricVal}>{res().compressedLen.toLocaleString('en-US')} B</div>
                    <div class={styles.metricSub}>
                      of {res().inputLen.toLocaleString('en-US')} B ({formatSignedPct(savings())})
                    </div>
                  </div>
                  <div class={styles.metricCell}>
                    <div class={styles.metricLabel}>Efficiency / Entropy</div>
                    <div class={styles.metricVal}>{bpb().toFixed(3)} bpb</div>
                    <div class={styles.metricSub}>
                      {ratio().toFixed(2)}× · H₀ = {res().sourceEntropyBpb.toFixed(3)} bpb
                    </div>
                  </div>
                  <div class={styles.metricCell}>
                    <div class={styles.metricLabel}>WASM Speed (c / d)</div>
                    <div class={styles.metricVal}>{res().compressMs.toFixed(0)} ms</div>
                    <div class={styles.metricSub}>
                      d={res().decompressMs.toFixed(0)} ms ·{' '}
                      {calcThroughputKBs(res().inputLen, res().compressMs).toFixed(1)} KB/s
                    </div>
                  </div>
                  <div class={styles.metricCell}>
                    <div class={styles.metricLabel}>Round-Trip Check</div>
                    <div class={`${styles.metricVal} ${res().verified ? styles.verifiedText : styles.failText}`}>
                      {res().verified ? 'Exact Match' : `Diff @${res().firstDiff}`}
                    </div>
                    <div class={styles.metricSub}>
                      Arena leaked: {res().arenaUsedAfter} B
                    </div>
                  </div>
                </div>

                <div class={styles.chartCard}>
                  <div class={styles.cardHeader}>
                    <h2 class={styles.cardTitle}>Bayesian Meta-Gating Trajectory · {lastLabel()}</h2>
                    <span class={styles.cardMeta}>
                      64 checkpoints · avg:{' '}
                      {EXPERTS.map((e, i) => `${e.shortLabel} ${(res().avgWeights[i] * 100).toFixed(1)}%`).join(' · ')}
                    </span>
                  </div>
                  <ExpertTraceChart trace={res().trace} inputLen={res().inputLen} />
                  <div class={styles.memoryLine}>
                    <span>Zero-GC Zig Arena Peak: {formatBytes(res().arenaPeakBytes)} / {formatBytes(res().arenaCapacityBytes)}</span>
                    <span>Post-call Arena Used: {res().arenaUsedAfter} B (no leaks)</span>
                    <span>lr = {res().lrUsed.toFixed(4)}</span>
                  </div>
                </div>

                <div class={styles.chartCard}>
                  <div class={styles.cardHeader}>
                    <h2 class={styles.cardTitle}>Binary Stream Preview</h2>
                    <span class={styles.cardMeta}>First 96 bytes (hexadecimal)</span>
                  </div>
                  <div class={styles.previewGrid}>
                    <div>
                      <div class={styles.metricLabel}>Original input</div>
                      <pre class={styles.hexBlock}>{toHexPreview(res().inputBytes)}</pre>
                    </div>
                    <div>
                      <div class={styles.metricLabel}>EML6 raw arithmetic bitstream</div>
                      <pre class={styles.hexBlock}>{toHexPreview(res().compressedBytes)}</pre>
                    </div>
                  </div>
                </div>
              </>
            );
          }}
        </Show>
      </div>
    </div>
  );
}
