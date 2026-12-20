import { For, Show, createMemo, createSignal } from 'solid-js';
import { EXPERTS } from '../mods/nativeData.ts';
import styles from '../styles/Charts.module.css';

export interface ExpertTraceChartProps {
  trace: number[][];
  inputLen: number;
}

export function ExpertTraceChart(props: ExpertTraceChartProps) {
  const [hoverIdx, setHoverIdx] = createSignal<number | null>(null);

  const width = 760;
  const height = 230;
  const padL = 42;
  const padR = 16;
  const padT = 14;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const paths = createMemo(() => {
    const tr = props.trace;
    if (!tr || tr.length === 0) return [];
    const denom = Math.max(1, tr.length - 1);
    return EXPERTS.map((exp, eIdx) => {
      const d = tr
        .map((pt, i) => {
          const x = padL + (i / denom) * plotW;
          const v = Math.max(0, Math.min(1, pt[eIdx] ?? 0));
          const y = padT + (1 - v) * plotH;
          return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(' ');
      return { exp, d };
    });
  });

  const hoveredPoint = createMemo(() => {
    const idx = hoverIdx();
    if (idx === null || !props.trace[idx]) return null;
    const denom = Math.max(1, props.trace.length - 1);
    return {
      idx,
      x: padL + (idx / denom) * plotW,
      bytePos: Math.round(((idx + 1) / props.trace.length) * props.inputLen),
      values: props.trace[idx],
    };
  });

  const onPointerMove = (e: PointerEvent) => {
    const svg = e.currentTarget as SVGSVGElement;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || props.trace.length === 0) return;
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    const t = Math.max(0, Math.min(1, (relX - padL) / plotW));
    setHoverIdx(Math.round(t * (props.trace.length - 1)));
  };

  return (
    <div class={styles.chartWrap}>
      <svg
        class={styles.svg}
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Live Bayesian meta-gating expert weights over input stream"
        onPointerMove={onPointerMove}
        onPointerLeave={() => setHoverIdx(null)}
        data-testid="expert-trace-svg"
      >
        {/* Horizontal gridlines */}
        <For each={[0, 0.25, 0.5, 0.75, 1]}>
          {(tick) => {
            const y = padT + (1 - tick) * plotH;
            return (
              <g>
                <line
                  x1={padL}
                  y1={y}
                  x2={width - padR}
                  y2={y}
                  stroke={tick === 0 ? '#cbd5e1' : '#e2e8f0'}
                  stroke-width="1"
                />
                <text
                  x={padL - 8}
                  y={y + 4}
                  text-anchor="end"
                  font-size="10"
                  fill="#64748b"
                  font-family="JetBrains Mono, monospace"
                >
                  {Math.round(tick * 100)}%
                </text>
              </g>
            );
          }}
        </For>

        {/* X axis ticks */}
        <For each={[0, 0.25, 0.5, 0.75, 1]}>
          {(frac) => {
            const x = padL + frac * plotW;
            return (
              <text
                x={x}
                y={height - 8}
                text-anchor={frac === 0 ? 'start' : frac === 1 ? 'end' : 'middle'}
                font-size="10"
                fill="#64748b"
                font-family="JetBrains Mono, monospace"
              >
                {Math.round(frac * props.inputLen).toLocaleString('en-US')} B
              </text>
            );
          }}
        </For>

        {/* Expert weight lines */}
        <For each={paths()}>
          {(series) => (
            <path
              d={series.d}
              fill="none"
              stroke={series.exp.color}
              stroke-width="2"
              stroke-linejoin="round"
              stroke-linecap="round"
            />
          )}
        </For>

        {/* Interactive crosshair */}
        <Show when={hoveredPoint()}>
          {(hp) => (
            <g>
              <line
                x1={hp().x}
                y1={padT}
                x2={hp().x}
                y2={padT + plotH}
                stroke="#334155"
                stroke-width="1"
                stroke-dasharray="3 3"
              />
              <For each={EXPERTS}>
                {(exp, idx) => {
                  const v = () => Math.max(0, Math.min(1, hp().values[idx()] ?? 0));
                  return (
                    <circle
                      cx={hp().x}
                      cy={padT + (1 - v()) * plotH}
                      r="3.5"
                      fill={exp.color}
                      stroke="#ffffff"
                      stroke-width="1.5"
                    />
                  );
                }}
              </For>
            </g>
          )}
        </Show>
      </svg>

      <div class={styles.legend}>
        <For each={EXPERTS}>
          {(exp) => (
            <span class={styles.legendItem}>
              <span class={styles.swatch} style={{ background: exp.color }} />
              {exp.shortLabel}
            </span>
          )}
        </For>

        <Show
          when={hoveredPoint()}
          fallback={<span class={styles.readout}>Hover chart for exact weights</span>}
        >
          {(hp) => (
            <span class={styles.readout}>
              @{hp().bytePos.toLocaleString('en-US')} B · O0 {((hp().values[0] ?? 0) * 100).toFixed(0)}% · MLP{' '}
              {((hp().values[1] ?? 0) * 100).toFixed(0)}% · BP {((hp().values[2] ?? 0) * 100).toFixed(0)}% · CM{' '}
              {((hp().values[3] ?? 0) * 100).toFixed(0)}% · RLS {((hp().values[4] ?? 0) * 100).toFixed(0)}%
            </span>
          )}
        </Show>
      </div>
    </div>
  );
}
