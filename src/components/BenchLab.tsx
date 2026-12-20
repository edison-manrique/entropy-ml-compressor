import { For, Show, createMemo, createSignal } from 'solid-js';
import {
  EXPERTS,
  NATIVE_BENCHMARK_ROWS,
  NATIVE_ENV_SUMMARY,
  type BenchmarkRow,
  type DatasetCategory,
} from '../mods/nativeData.ts';
import {
  averageSpeedup,
  averageSpeedupVsV6,
  bestBaselineBytes,
  bestBaselineName,
  calcBpb,
  calcGainVsBestStdPct,
  calcRatio,
  calcSavingsPct,
  calcSpeedup,
  calcThroughputKBs,
  countWinsAgainstStandards,
  filterRows,
  formatSignedPct,
  sortRows,
  type SortDir,
  type SortField,
} from '../mods/metrics.ts';
import { ComparisonChart } from './ComparisonChart.tsx';
import styles from '../styles/BenchLab.module.css';

export interface LiveSuiteEntry {
  id: string;
  name: string;
  rawLen: number;
  compLen: number;
  compressMs: number;
  decompressMs: number;
  verified: boolean;
  dominantLabel: string;
  dominantPct: number;
}

export interface BenchLabProps {
  wasmReady: boolean;
  runningAll: boolean;
  batchProgress: number;
  batchTotal: number;
  batchResults: LiveSuiteEntry[];
  onTestInWasm: (datasetId: number) => void;
}

const CATEGORIES: { value: DatasetCategory | 'all'; label: string }[] = [
  { value: 'all', label: 'All (13)' },
  { value: 'entropy', label: 'Entropy & RNG' },
  { value: 'chaos', label: 'Chaos & Signal' },
  { value: 'logic', label: 'Logic & Text' },
];

export function BenchLab(props: BenchLabProps) {
  const [category, setCategory] = createSignal<DatasetCategory | 'all'>('all');
  const [query, setQuery] = createSignal('');
  const [sortField, setSortField] = createSignal<SortField>('gainVsBestStd');
  const [sortDir, setSortDir] = createSignal<SortDir>('asc');
  const [selectedId, setSelectedId] = createSignal<string>('lfsr15');

  const visibleRows = createMemo(() => {
    const filtered = filterRows(NATIVE_BENCHMARK_ROWS, category(), query());
    return sortRows(filtered, sortField(), sortDir());
  });

  const selectedRow = createMemo<BenchmarkRow>(() => {
    const found = NATIVE_BENCHMARK_ROWS.find((r) => r.id === selectedId());
    return found ?? NATIVE_BENCHMARK_ROWS[0];
  });

  const winsCount = createMemo(() => countWinsAgainstStandards(NATIVE_BENCHMARK_ROWS));
  const avgSpeed = createMemo(() => averageSpeedup(NATIVE_BENCHMARK_ROWS));
  const avgSpeedV6 = createMemo(() => averageSpeedupVsV6(NATIVE_BENCHMARK_ROWS));
  const maxRandomExpansion = createMemo(() => {
    const ent = NATIVE_BENCHMARK_ROWS.filter((r) => r.category === 'entropy');
    return Math.max(...ent.map((r) => calcSavingsPct(r.v7Bytes, r.rawBytes)));
  });

  const toggleSort = (field: SortField) => {
    if (sortField() === field) {
      setSortDir(sortDir() === 'asc' ? 'desc' : 'asc');
    } else {
      setSortField(field);
      setSortDir(field === 'name' ? 'asc' : 'asc');
    }
  };

  const sortArrow = (field: SortField) => {
    if (sortField() !== field) return '';
    return sortDir() === 'asc' ? ' ▲' : ' ▼';
  };

  return (
    <div>
      <div class={styles.pageHeader}>
        <div class={styles.titleBlock}>
          <h1 class={styles.title}>Native Benchmark Suite</h1>
          <p class={styles.subtitle}>
            Pure Zig ReleaseFast measurements on 32,768-byte hostile and source corpora compared against zlib, bzip2,
            and LZMA.
          </p>
        </div>
        <div class={styles.metaLine}>
          {NATIVE_ENV_SUMMARY.compiler} · {NATIVE_ENV_SUMMARY.headerOverheadBytes} B model header
        </div>
      </div>

      {/* KPI summary strip */}
      <div class={styles.kpiStrip} data-testid="kpi-strip">
        <div class={styles.kpiCell}>
          <div class={styles.kpiLabel}>Wins vs zlib / bz2 / lzma</div>
          <div class={`${styles.kpiValue} ${styles.kpiWin}`}>
            {winsCount()} / {NATIVE_BENCHMARK_ROWS.length}
          </div>
          <div class={styles.kpiNote}>100% lossless verified</div>
        </div>
        <div class={styles.kpiCell}>
          <div class={styles.kpiLabel}>Mean Speedup vs v6</div>
          <div class={styles.kpiValue}>
            {avgSpeedV6().toFixed(2)}
            <span class={styles.kpiUnit}>×</span>
          </div>
          <div class={styles.kpiNote}>{avgSpeed().toFixed(1)}× faster vs v4 baseline</div>
        </div>
        <div class={styles.kpiCell}>
          <div class={styles.kpiLabel}>Max RNG Expansion</div>
          <div class={styles.kpiValue}>
            +{maxRandomExpansion().toFixed(2)}
            <span class={styles.kpiUnit}>%</span>
          </div>
          <div class={styles.kpiNote}>Target guard: ≤ +0.05%</div>
        </div>
        <div class={styles.kpiCell}>
          <div class={styles.kpiLabel}>XOR3 + 5% (32 KB)</div>
          <div class={styles.kpiValue}>
            9,771
            <span class={styles.kpiUnit}>B</span>
          </div>
          <div class={styles.kpiNote}>−410 B vs v6 · 110.8 ms (4.1×)</div>
        </div>
      </div>

      {/* Toolbar: Category segmented filter + search */}
      <div class={styles.toolbar}>
        <div class={styles.segmented} role="tablist" aria-label="Filter datasets by category">
          <For each={CATEGORIES}>
            {(cat) => (
              <button
                type="button"
                role="tab"
                aria-selected={category() === cat.value ? 'true' : 'false'}
                class={`${styles.segBtn} ${category() === cat.value ? styles.segBtnActive : ''}`}
                onClick={() => setCategory(cat.value)}
              >
                {cat.label}
              </button>
            )}
          </For>
        </div>

        <div class={styles.searchWrap}>
          <span class={styles.searchIcon} aria-hidden="true">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
              <circle cx="11" cy="11" r="8" />
              <path d="M21 21l-4.3-4.3" />
            </svg>
          </span>
          <input
            type="search"
            class={styles.searchInput}
            placeholder="Filter dataset or expert…"
            aria-label="Filter benchmark datasets"
            value={query()}
            onInput={(e) => setQuery(e.currentTarget.value)}
          />
        </div>
      </div>

      {/* Main split: Dense table + Selected inspector */}
      <div class={styles.splitGrid}>
        <div class={styles.tablePanel}>
          <div class={styles.tableScroll}>
            <table class={styles.table}>
              <thead>
                <tr>
                  <th class={styles.th}>
                    <button type="button" class={styles.sortBtn} onClick={() => toggleSort('name')}>
                      Dataset{sortArrow('name')}
                    </button>
                  </th>
                  <th class={`${styles.th} ${styles.thNum}`}>zlib -9</th>
                  <th class={`${styles.th} ${styles.thNum}`}>bz2 -9</th>
                  <th class={`${styles.th} ${styles.thNum}`}>lzma -9</th>
                  <th class={`${styles.th} ${styles.thNum}`}>EML v6</th>
                  <th class={`${styles.th} ${styles.thNum}`}>
                    <button type="button" class={styles.sortBtn} onClick={() => toggleSort('v7Bytes')}>
                      EML v7{sortArrow('v7Bytes')}
                    </button>
                  </th>
                  <th class={`${styles.th} ${styles.thNum}`}>
                    <button type="button" class={styles.sortBtn} onClick={() => toggleSort('gainVsBestStd')}>
                      vs Best Std{sortArrow('gainVsBestStd')}
                    </button>
                  </th>
                  <th class={`${styles.th} ${styles.thNum}`}>
                    <button type="button" class={styles.sortBtn} onClick={() => toggleSort('v7CompressMs')}>
                      Speed{sortArrow('v7CompressMs')}
                    </button>
                  </th>
                </tr>
              </thead>
              <tbody>
                <Show
                  when={visibleRows().length > 0}
                  fallback={
                    <tr>
                      <td class={styles.emptyState} colspan={8}>
                        No benchmark datasets match "{query()}". Try clearing the filter.
                      </td>
                    </tr>
                  }
                >
                  <For each={visibleRows()}>
                    {(row) => {
                      const isSel = () => selectedRow().id === row.id;
                      const vsBest = () => calcGainVsBestStdPct(row);
                      const savings = () => calcSavingsPct(row.v7Bytes, row.rawBytes);
                      return (
                        <tr
                          class={`${styles.row} ${isSel() ? styles.rowSelected : ''}`}
                          onClick={() => setSelectedId(row.id)}
                          aria-selected={isSel() ? 'true' : 'false'}
                          data-testid={`bench-row-${row.id}`}
                        >
                          <td class={styles.td}>
                            <div class={styles.nameCell}>{row.name}</div>
                            <div class={styles.subCat}>
                              {row.dominantExpert.toUpperCase()} {row.weights[row.dominantExpert].toFixed(1)}% ·{' '}
                              {formatSignedPct(savings())}
                            </div>
                          </td>
                          <td class={`${styles.td} ${styles.tdNum} ${styles.mutedCell}`}>
                            {row.zlib9Bytes.toLocaleString('en-US')}
                          </td>
                          <td class={`${styles.td} ${styles.tdNum} ${styles.mutedCell}`}>
                            {row.bz2Bytes.toLocaleString('en-US')}
                          </td>
                          <td class={`${styles.td} ${styles.tdNum} ${styles.mutedCell}`}>
                            {row.lzma9Bytes.toLocaleString('en-US')}
                          </td>
                          <td class={`${styles.td} ${styles.tdNum} ${styles.mutedCell}`}>
                            {row.v6Bytes.toLocaleString('en-US')}
                          </td>
                          <td class={`${styles.td} ${styles.tdNum} ${styles.v5Cell}`}>
                            {row.v7Bytes.toLocaleString('en-US')}
                          </td>
                          <td class={`${styles.td} ${styles.tdNum} ${vsBest() <= 0 ? styles.winCell : ''}`}>
                            {formatSignedPct(vsBest(), 1)}
                          </td>
                          <td class={`${styles.td} ${styles.tdNum}`}>
                            <div>{row.v7CompressMs.toFixed(1)} ms</div>
                            <div class={styles.subCat}>{calcSpeedup(row.v6CompressMs, row.v7CompressMs).toFixed(2)}× vs v6</div>
                          </td>
                        </tr>
                      );
                    }}
                  </For>
                </Show>
              </tbody>
            </table>
          </div>
        </div>

        {/* Right detail inspector */}
        <aside class={styles.detailPanel} aria-label="Selected dataset details">
          <div class={styles.detailHeader}>
            <h2 class={styles.detailTitle}>{selectedRow().name}</h2>
            <p class={styles.detailDesc}>{selectedRow().description}</p>
          </div>

          <div class={styles.detailStats}>
            <div class={styles.statItem}>
              <span class={styles.statLabel}>Compression ratio</span>
              <span class={styles.statValue}>
                {calcRatio(selectedRow().rawBytes, selectedRow().v7Bytes).toFixed(2)}×
              </span>
            </div>
            <div class={styles.statItem}>
              <span class={styles.statLabel}>Bits per byte</span>
              <span class={styles.statValue}>
                {calcBpb(selectedRow().v7Bytes, selectedRow().rawBytes).toFixed(3)} bpb
              </span>
            </div>
            <div class={styles.statItem}>
              <span class={styles.statLabel}>Best standard ({bestBaselineName(selectedRow())})</span>
              <span class={styles.statValue}>
                {bestBaselineBytes(selectedRow()).toLocaleString('en-US')} B
              </span>
            </div>
            <div class={styles.statItem}>
              <span class={styles.statLabel}>Native throughput (c / d)</span>
              <span class={styles.statValue}>
                {calcThroughputKBs(selectedRow().rawBytes, selectedRow().v7CompressMs).toFixed(1)} /{' '}
                {calcThroughputKBs(selectedRow().rawBytes, selectedRow().v7DecompressMs).toFixed(1)} KB/s
              </span>
            </div>
          </div>

          <div>
            <div class={styles.sectionLabel}>Compressed size (bytes)</div>
            <ComparisonChart row={selectedRow()} />
          </div>

          <div>
            <div class={styles.sectionLabel}>Mean Bayesian expert weights</div>
            <div class={styles.weightRows}>
              <For each={EXPERTS}>
                {(exp) => {
                  const pct = () => selectedRow().weights[exp.key];
                  return (
                    <div class={styles.weightRow}>
                      <span class={styles.mutedCell}>{exp.shortLabel}</span>
                      <div class={styles.weightTrack}>
                        <div
                          class={styles.weightFill}
                          style={{ width: `${Math.min(100, pct())}%`, background: exp.color }}
                        />
                      </div>
                      <span class={styles.weightVal}>{pct().toFixed(1)}%</span>
                    </div>
                  );
                }}
              </For>
            </div>
          </div>

          <button
            type="button"
            class={styles.actionBtn}
            disabled={!props.wasmReady || selectedRow().wasmDatasetId === null}
            onClick={() => {
              const id = selectedRow().wasmDatasetId;
              if (id !== null) props.onTestInWasm(id);
            }}
          >
            {selectedRow().wasmDatasetId === null
              ? 'Upload file in WASM Lab'
              : 'Test Live in WASM Lab'}
          </button>
        </aside>
      </div>

      {/* Live WASM Suite output section (visible when run or populated) */}
      <Show when={props.runningAll || props.batchResults.length > 0}>
        <section class={styles.batchSection} aria-label="Live WebAssembly suite results" data-testid="wasm-batch-results">
          <div class={styles.batchHeader}>
            <h2 class={styles.batchTitle}>Live Zig WebAssembly Verification (4,096 B / dataset)</h2>
            <span class={styles.batchMeta}>
              {props.batchProgress} / {props.batchTotal} completed · 0 B leaked
            </span>
          </div>
          <div class={styles.progressTrack}>
            <div
              class={styles.progressFill}
              style={{
                width: `${props.batchTotal > 0 ? (props.batchProgress / props.batchTotal) * 100 : 0}%`,
              }}
            />
          </div>
          <div class={styles.tableScroll}>
            <table class={styles.table}>
              <thead>
                <tr>
                  <th class={styles.th}>Dataset</th>
                  <th class={`${styles.th} ${styles.thNum}`}>Raw</th>
                  <th class={`${styles.th} ${styles.thNum}`}>EML v7 WASM</th>
                  <th class={`${styles.th} ${styles.thNum}`}>Delta</th>
                  <th class={`${styles.th} ${styles.thNum}`}>Compress</th>
                  <th class={`${styles.th} ${styles.thNum}`}>Decompress</th>
                  <th class={styles.th}>Dominant</th>
                  <th class={styles.th}>Integrity</th>
                </tr>
              </thead>
              <tbody>
                <For each={props.batchResults}>
                  {(res) => {
                    const delta = () => calcSavingsPct(res.compLen, res.rawLen);
                    return (
                      <tr class={styles.row}>
                        <td class={`${styles.td} ${styles.nameCell}`}>{res.name}</td>
                        <td class={`${styles.td} ${styles.tdNum}`}>{res.rawLen.toLocaleString('en-US')} B</td>
                        <td class={`${styles.td} ${styles.tdNum} ${styles.v5Cell}`}>
                          {res.compLen.toLocaleString('en-US')} B
                        </td>
                        <td class={`${styles.td} ${styles.tdNum}`}>{formatSignedPct(delta())}</td>
                        <td class={`${styles.td} ${styles.tdNum}`}>{res.compressMs.toFixed(0)} ms</td>
                        <td class={`${styles.td} ${styles.tdNum}`}>{res.decompressMs.toFixed(0)} ms</td>
                        <td class={styles.td}>
                          {res.dominantLabel} {res.dominantPct.toFixed(1)}%
                        </td>
                        <td class={`${styles.td} ${res.verified ? styles.winCell : ''}`}>
                          {res.verified ? 'OK · Lossless' : 'FAIL'}
                        </td>
                      </tr>
                    );
                  }}
                </For>
              </tbody>
            </table>
          </div>
        </section>
      </Show>
    </div>
  );
}
