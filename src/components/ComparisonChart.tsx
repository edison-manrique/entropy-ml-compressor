import { For, createMemo } from 'solid-js';
import type { BenchmarkRow } from '../mods/nativeData.ts';
import styles from '../styles/Charts.module.css';

export interface ComparisonChartProps {
  row: BenchmarkRow;
}

interface BarDatum {
  label: string;
  bytes: number;
  color: string;
}

export function ComparisonChart(props: ComparisonChartProps) {
  const bars = createMemo<BarDatum[]>(() => [
    { label: 'EML v7', bytes: props.row.v7Bytes, color: '#1d4ed8' },
    { label: 'EML v6', bytes: props.row.v6Bytes, color: '#64748b' },
    { label: 'lzma -9', bytes: props.row.lzma9Bytes, color: '#b45309' },
    { label: 'bz2 -9', bytes: props.row.bz2Bytes, color: '#0f766e' },
    { label: 'zlib -9', bytes: props.row.zlib9Bytes, color: '#94a3b8' },
  ]);

  const maxBytes = createMemo(() => {
    const r = props.row;
    return Math.max(r.rawBytes, r.zlib9Bytes, r.bz2Bytes, r.lzma9Bytes, r.v6Bytes, r.v7Bytes, 1);
  });

  const width = 350;
  const labelW = 58;
  const valueW = 64;
  const plotW = width - labelW - valueW;
  const rowH = 22;
  const barH = 12;
  const topPad = 6;
  const height = topPad + 5 * rowH + 14;

  const rawX = createMemo(() => labelW + (props.row.rawBytes / maxBytes()) * plotW);

  return (
    <div class={styles.chartWrap}>
      <svg
        class={styles.svg}
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`Compressed byte size comparison for ${props.row.name}`}
      >
        {/* Reference line at raw 32 KB size */}
        <line
          x1={rawX()}
          y1={4}
          x2={rawX()}
          y2={height - 14}
          stroke="#cbd5e1"
          stroke-dasharray="3 3"
          stroke-width="1"
        />
        <text
          x={rawX()}
          y={height - 2}
          text-anchor="end"
          font-size="9.5"
          fill="#64748b"
          font-family="JetBrains Mono, monospace"
        >
          raw {props.row.rawBytes.toLocaleString('en-US')}
        </text>

        <For each={bars()}>
          {(bar, idx) => {
            const y = () => topPad + idx() * rowH;
            const bw = () => Math.max(3, (bar.bytes / maxBytes()) * plotW);
            return (
              <g>
                <text
                  x={0}
                  y={y() + 11}
                  font-size="11"
                  fill={bar.label === 'EML v7' ? '#0f172a' : '#475569'}
                  font-weight={bar.label === 'EML v7' ? '600' : '400'}
                  font-family="JetBrains Mono, monospace"
                >
                  {bar.label}
                </text>
                <rect
                  x={labelW}
                  y={y() + 1}
                  width={plotW}
                  height={barH}
                  rx="3"
                  fill="#f1f5f9"
                />
                <rect
                  x={labelW}
                  y={y() + 1}
                  width={bw()}
                  height={barH}
                  rx="3"
                  fill={bar.color}
                />
                <text
                  x={width}
                  y={y() + 11}
                  text-anchor="end"
                  font-size="10.5"
                  fill={bar.label === 'EML v7' ? '#1d4ed8' : '#334155'}
                  font-weight={bar.label === 'EML v7' ? '600' : '400'}
                  font-family="JetBrains Mono, monospace"
                >
                  {bar.bytes.toLocaleString('en-US')} B
                </text>
              </g>
            );
          }}
        </For>
      </svg>
    </div>
  );
}
