import { For } from 'solid-js';
import { BOTTLENECK_AUDIT, EXPERTS } from '../mods/nativeData.ts';
import styles from '../styles/ArchitectureView.module.css';

export function ArchitectureView() {
  return (
    <div>
      <div class={styles.header}>
        <h1 class={styles.title}>Engine Architecture &amp; Bottleneck Log</h1>
        <p class={styles.subtitle}>
          Entropy ML v7 (modular Zig 0.17.1) combines five orthogonal online predictors under a Bayesian Hedge
          switching meta-gater with deterministic byte-level dormant gating, encoding every bit via a 32-bit exact
          binary arithmetic coder—zero model weight bytes on raw streams and CRC32 + chunked auto-store inside .eml6
          file archives.
        </p>
      </div>

      <section class={styles.section}>
        <h2 class={styles.sectionTitle}>Five Orthogonal Experts (E0–E4)</h2>
        <div class={styles.expertGrid}>
          <For each={EXPERTS}>
            {(exp) => (
              <article class={styles.expertCard}>
                <div class={styles.expertTop}>
                  <span>{exp.id}</span>
                  <span class={styles.expertSwatch} style={{ background: exp.color }} />
                </div>
                <h3 class={styles.expertName}>{exp.label}</h3>
                <p class={styles.expertRole}>{exp.role}</p>
                <div class={styles.expertCost}>{exp.complexity}</div>
              </article>
            )}
          </For>
        </div>
      </section>

      <section class={styles.section}>
        <h2 class={styles.sectionTitle}>Verified Optimization Iterations (v6 → v7)</h2>
        <div class={styles.tableWrap}>
          <table class={styles.table}>
            <thead>
              <tr>
                <th class={styles.th}>Component</th>
                <th class={styles.th}>Bottleneck / Error Found</th>
                <th class={styles.th}>Change Applied</th>
                <th class={styles.th}>Measured Impact</th>
              </tr>
            </thead>
            <tbody>
              <For each={BOTTLENECK_AUDIT}>
                {(entry, idx) => (
                  <tr class={idx() === BOTTLENECK_AUDIT.length - 1 ? styles.trLast : undefined}>
                    <td class={`${styles.td} ${styles.tdBold}`}>{entry.area}</td>
                    <td class={styles.td}>{entry.symptom}</td>
                    <td class={styles.td}>{entry.fix}</td>
                    <td class={`${styles.td} ${styles.tdWin}`}>{entry.impact}</td>
                  </tr>
                )}
              </For>
            </tbody>
          </table>
        </div>
      </section>

      <section class={styles.section}>
        <div class={styles.twoCol}>
          <div class={styles.infoCard}>
            <h3 class={styles.infoCardTitle}>Native Zig 0.17.1 Tests &amp; Benchmarks</h3>
            <pre class={styles.codeBlock}>{`# Fast modular unit tests (1.78 s in Debug!)
zig test zig/main.zig -O Debug

# Native ReleaseFast hostile benchmark suite (~2.6 s total)
cd zig && zig build bench -Doptimize=ReleaseFast

# Any-file compression / decompression (.eml6)
zig-out/bin/entropy_ml_v7 c input.bin out.eml6
zig-out/bin/entropy_ml_v7 d out.eml6 restored.bin`}</pre>
          </div>

          <div class={styles.infoCard}>
            <h3 class={styles.infoCardTitle}>Zero-GC WebAssembly Compilation</h3>
            <pre class={styles.codeBlock}>{`# Compile modular v7 engine from Zig 0.17.1 to WASM (904 KB)
zig build-exe zig/wasm_entry.zig \\
  -target wasm32-freestanding -O ReleaseFast \\
  -fno-entry -rdynamic --stack 2097152 \\
  -femit-bin=public/entropy_ml.wasm

# Fixed 12 MB linear-memory arena (peak 6.73 MB)
# Resets arena_offset = 0 after every call (0 B leaked)`}</pre>
          </div>
        </div>
      </section>

      <section class={styles.section}>
        <div class={styles.infoCard}>
          <h3 class={styles.infoCardTitle}>Next Research Hypotheses</h3>
          <p class={styles.prose}>
            Next experiments beyond v7: evaluate a discrete ±3/±2 quantized probability head in E4 to approach the
            exact log₂(7) = 2.807 bpb Shannon bound on bounded integer jitter, tune adaptive wake-up bursts to bring
            Rand→XOR3 below 21.5 KB while keeping RNG streams fast, and benchmark rANS coding vs binary arithmetic
            coding for higher throughput.
          </p>
        </div>
      </section>
    </div>
  );
}
