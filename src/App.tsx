import { Match, Switch, createSignal, onSettled } from 'solid-js';
import { TopBar, type ActiveTab } from './components/TopBar.tsx';
import { BenchLab, type LiveSuiteEntry } from './components/BenchLab.tsx';
import { FileCodec } from './components/FileCodec.tsx';
import { LiveWasm } from './components/LiveWasm.tsx';
import { ArchitectureView } from './components/ArchitectureView.tsx';
import { EXPERTS, NATIVE_BENCHMARK_ROWS, NATIVE_ENV_SUMMARY } from './mods/nativeData.ts';
import { EntropyWasmEngine } from './mods/wasmBridge.ts';
import styles from './styles/App.module.css';

export default function App() {
  const [activeTab, setActiveTab] = createSignal<ActiveTab>('benchmarks');
  const [engine, setEngine] = createSignal<EntropyWasmEngine | null>(null);
  const [wasmError, setWasmError] = createSignal<string | null>(null);
  const [wasmDatasetId, setWasmDatasetId] = createSignal<number>(5);

  const [runningAll, setRunningAll] = createSignal(false);
  const [batchProgress, setBatchProgress] = createSignal(0);
  const [batchTotal, setBatchTotal] = createSignal(0);
  const [batchResults, setBatchResults] = createSignal<LiveSuiteEntry[]>([]);

  onSettled(() => {
    void (async () => {
      try {
        const eng = await EntropyWasmEngine.loadFromUrl('./entropy_ml.wasm');
        setEngine(eng);
      } catch (err) {
        setWasmError(err instanceof Error ? err.message : 'Failed to initialize entropy_ml.wasm.');
      }
    })();
  });

  const handleTestInWasm = (id: number) => {
    setWasmDatasetId(id);
    setActiveTab('wasm');
  };

  const handleRunAllWasm = async () => {
    const eng = engine();
    if (!eng || runningAll()) return;
    const targets = NATIVE_BENCHMARK_ROWS.filter((r) => r.wasmDatasetId !== null);
    setActiveTab('benchmarks');
    setRunningAll(true);
    setBatchProgress(0);
    setBatchTotal(targets.length);
    setBatchResults([]);

    const collected: LiveSuiteEntry[] = [];
    const sampleLen = 4096;

    for (let i = 0; i < targets.length; i += 1) {
      const row = targets[i];
      await new Promise((r) => setTimeout(r, 12));
      try {
        const raw = eng.generateDataset(row.wasmDatasetId!, sampleLen);
        const res = eng.runRoundTrip(raw, eng.defaultLr);
        let bestIdx = 0;
        for (let e = 1; e < res.avgWeights.length; e += 1) {
          if (res.avgWeights[e] > res.avgWeights[bestIdx]) bestIdx = e;
        }
        collected.push({
          id: row.id,
          name: row.name,
          rawLen: res.inputLen,
          compLen: res.compressedLen,
          compressMs: res.compressMs,
          decompressMs: res.decompressMs,
          verified: res.verified,
          dominantLabel: EXPERTS[bestIdx].shortLabel,
          dominantPct: res.avgWeights[bestIdx] * 100,
        });
        setBatchResults([...collected]);
      } catch (err) {
        setWasmError(err instanceof Error ? err.message : String(err));
        break;
      }
      setBatchProgress(i + 1);
    }
    setRunningAll(false);
  };

  return (
    <div class={styles.shell}>
      <TopBar
        activeTab={activeTab()}
        onSelectTab={setActiveTab}
        onRunAll={() => void handleRunAllWasm()}
        runningAll={runningAll()}
        wasmReady={engine() !== null}
      />

      <main class={styles.mainArea}>
        <div class={styles.scrollRegion}>
          <div class={styles.container}>
            <Switch>
              <Match when={activeTab() === 'benchmarks'}>
                <BenchLab
                  wasmReady={engine() !== null}
                  runningAll={runningAll()}
                  batchProgress={batchProgress()}
                  batchTotal={batchTotal()}
                  batchResults={batchResults()}
                  onTestInWasm={handleTestInWasm}
                />
              </Match>
              <Match when={activeTab() === 'files'}>
                <FileCodec engine={engine()} wasmError={wasmError()} />
              </Match>
              <Match when={activeTab() === 'wasm'}>
                <LiveWasm
                  engine={engine()}
                  wasmError={wasmError()}
                  initialDatasetId={wasmDatasetId()}
                />
              </Match>
              <Match when={activeTab() === 'architecture'}>
                <ArchitectureView />
              </Match>
            </Switch>
          </div>
        </div>
      </main>

      <footer class={styles.statusBar}>
        <div class={styles.statusGroup}>
          <span>Entropy ML v7</span>
          <span aria-hidden="true">·</span>
          <span class={styles.mono}>
            {engine() ? 'WASM ready (12 MB fixed arena)' : wasmError() ? 'WASM error' : 'Loading WASM…'}
          </span>
        </div>
        <div class={`${styles.statusGroup} ${styles.hideMobile}`}>
          <span>{NATIVE_ENV_SUMMARY.compiler}</span>
          <span aria-hidden="true">·</span>
          <span>Apache-2.0 · Edison Manrique Chocce</span>
        </div>
      </footer>
    </div>
  );
}
