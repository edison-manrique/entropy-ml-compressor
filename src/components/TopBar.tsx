import styles from '../styles/TopBar.module.css';

export type ActiveTab = 'benchmarks' | 'files' | 'wasm' | 'architecture';

export interface TopBarProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  onRunAll: () => void;
  runningAll: boolean;
  wasmReady: boolean;
}

export function TopBar(props: TopBarProps) {
  return (
    <header class={styles.header}>
      <button
        type="button"
        class={styles.brand}
        onClick={() => props.onSelectTab('benchmarks')}
        aria-label="Entropy ML Lab Home"
      >
        Entropy ML
      </button>

      <nav class={styles.nav} aria-label="Primary navigation">
        <button
          type="button"
          class={`${styles.navBtn} ${props.activeTab === 'benchmarks' ? styles.navBtnActive : ''}`}
          aria-current={props.activeTab === 'benchmarks' ? 'page' : undefined}
          onClick={() => props.onSelectTab('benchmarks')}
        >
          Benchmarks
        </button>
        <button
          type="button"
          class={`${styles.navBtn} ${props.activeTab === 'files' ? styles.navBtnActive : ''}`}
          aria-current={props.activeTab === 'files' ? 'page' : undefined}
          onClick={() => props.onSelectTab('files')}
        >
          Files
        </button>
        <button
          type="button"
          class={`${styles.navBtn} ${props.activeTab === 'wasm' ? styles.navBtnActive : ''}`}
          aria-current={props.activeTab === 'wasm' ? 'page' : undefined}
          onClick={() => props.onSelectTab('wasm')}
        >
          WASM Lab
        </button>
        <button
          type="button"
          class={`${styles.navBtn} ${props.activeTab === 'architecture' ? styles.navBtnActive : ''}`}
          aria-current={props.activeTab === 'architecture' ? 'page' : undefined}
          onClick={() => props.onSelectTab('architecture')}
        >
          Architecture
        </button>
      </nav>

      <div class={styles.actions}>
        <button
          type="button"
          class={styles.primaryBtn}
          disabled={!props.wasmReady || props.runningAll}
          onClick={props.onRunAll}
        >
          <span class={styles.btnLabelDesktop}>
            {props.runningAll ? 'Running WASM…' : 'Run WASM Suite'}
          </span>
          <span class={styles.btnLabelMobile}>
            {props.runningAll ? 'Running…' : 'Run Suite'}
          </span>
        </button>
      </div>
    </header>
  );
}
