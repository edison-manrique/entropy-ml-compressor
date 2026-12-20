// ============================================================================
// entropy_ml_v6.zig — Compresor Universal Sin Perdida (Mixture of Experts v6)
//
// Target: Zig 0.17.1 (nativo + wasm32-freestanding, sin dependencias externas)
//
// Mejoras reales sobre v5:
//   1. E3 ContextMatchModel: añade Orden-5 (1M entradas), tabla LZ de doble
//      ranura con seleccion de match mas largo (3B/4B), multiplicacion por
//      reciproco LUT (sin divTrunc por bit) y calibracion SSE 1D por bit_in_byte.
//   2. E4 RlsSciMLModel: CDF Hibrida Laplace/Gauss-Logistica (logisticCdf
//      determinista via fastExpNeg sin @exp() nativo) con forma adaptativa
//      para ruido acotado (Logistic, Henon2D, Sine+noise, MultiTone) y
//      covarianza 12D padded vectorizada con @Vector(4, f64).
//   3. E1 NeuralModel: actualizacion incremental de entradas SIMD, fastSigmoid
//      LUT y skip de neuronas muertas para acelerar nativo y WASM.
//   4. E2 BitPlaneModel: reciproco LUT para LaplaceCnt (elimina 15 divisiones
//      f64 por bit).
//   5. Contenedor .eml6 con CRC32 (ISO-HDLC), nombre original UTF-8, soporte
//      de bloques (chunked) y auto-store cuando un bloque es incompresible.
// ============================================================================

const std = @import("std");

pub const P_SCALE: usize = 4096;
const BIT_WIN: usize = 32;
const BYTE_WIN: usize = 4;
const N_IN_RAW: usize = BIT_WIN + BYTE_WIN + 8 + 1; // 45
const N_IN: usize = 48; // multiplo de 8 para SIMD
const N_HID: usize = 24; // multiplo de 8 para SIMD
pub const N_EXP: usize = 5;

const F32x8 = @Vector(8, f32);
const F64x4 = @Vector(4, f64);
const IN_CHUNKS: usize = N_IN / 8; // 6
const HID_CHUNKS: usize = N_HID / 8; // 3

const MAX_BP_LAG: usize = 16384;
const BP_MASK: usize = MAX_BP_LAG - 1;
const N_LAGS: usize = 15; // 2^0 .. 2^14

const CM_BITS: usize = 19;
const CM_SIZE: usize = @as(usize, 1) << CM_BITS;
const CM_MASK: usize = CM_SIZE - 1;
const CM_O4_BITS: usize = 20;
const CM_O4_SIZE: usize = @as(usize, 1) << CM_O4_BITS;
const CM_O4_MASK: usize = CM_O4_SIZE - 1;
const CM_O5_BITS: usize = 20;
const CM_O5_SIZE: usize = @as(usize, 1) << CM_O5_BITS;
const CM_O5_MASK: usize = CM_O5_SIZE - 1;
const MATCH_WIN: usize = 65536;
const MATCH_MASK: usize = MATCH_WIN - 1;
const MATCH_HT: usize = 65536;
const MATCH_HT_MASK: usize = MATCH_HT - 1;

const RLS_DIM: usize = 10; // [1, x1, x2, x3, x4, x5, x6, x1^2, x2^2, x1*x2]
const RLS_DIM_PAD: usize = 12; // 3 x F64x4
const RLS_VEC_CHUNKS: usize = RLS_DIM_PAD / 4; // 3

pub const MAGIC = "EML6";
pub const FLAG_STORED: u8 = 0x01;
pub const FLAG_HAS_CRC: u8 = 0x02;
pub const FLAG_CHUNKED: u8 = 0x04;
pub const DEFAULT_CHUNK_SIZE: u32 = 32768;
pub const DEFAULT_LR: f32 = 0.0085;
pub const TRACE_POINTS: usize = 64;

// ----------------------------------------------------------------------------
// Tablas deterministas (stretch/squash, reciprocos de contadores, fastExpNeg)
// ----------------------------------------------------------------------------
const SQUASH_LUT_SIZE: usize = 2048; // [-12.0, +12.0]
const INV_LAPLACE_MAX: usize = 2048;

const MathLut = struct {
    stretch_tbl: [P_SCALE]f32,
    squash_tbl: [SQUASH_LUT_SIZE + 1]f32,
    inv_cnt_q16: [260]u32, // round(65536 / (n + 2))
    inv_laplace: [INV_LAPLACE_MAX + 4]f64,

    fn init() MathLut {
        @setEvalBranchQuota(30000);
        var tbl: MathLut = undefined;
        for (0..P_SCALE) |i| {
            const p: f64 = (@as(f64, @floatFromInt(i)) + 0.5) / @as(f64, @floatFromInt(P_SCALE));
            tbl.stretch_tbl[i] = @floatCast(@log(p / (1.0 - p)));
        }
        for (0..SQUASH_LUT_SIZE + 1) |i| {
            const x: f64 = -12.0 + 24.0 * (@as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(SQUASH_LUT_SIZE)));
            tbl.squash_tbl[i] = @floatCast(1.0 / (1.0 + @exp(-x)));
        }
        for (0..260) |n| {
            tbl.inv_cnt_q16[n] = @intFromFloat(@round(65536.0 / @as(f64, @floatFromInt(n + 2))));
        }
        for (0..INV_LAPLACE_MAX + 4) |k| {
            tbl.inv_laplace[k] = if (k == 0) 1.0 else 1.0 / @as(f64, @floatFromInt(k));
        }
        return tbl;
    }
};

const LUT = MathLut.init();

inline fn stretch(p: f64) f32 {
    const idx_f = @round(p * @as(f64, @floatFromInt(P_SCALE - 1)));
    const idx: usize = @intFromFloat(std.math.clamp(idx_f, 0.0, @as(f64, @floatFromInt(P_SCALE - 1))));
    return LUT.stretch_tbl[idx];
}

inline fn squash(x: f32) f64 {
    const clamped = std.math.clamp(x, -12.0, 12.0);
    const pos = (clamped + 12.0) * (@as(f32, @floatFromInt(SQUASH_LUT_SIZE)) / 24.0);
    const i: usize = @intFromFloat(pos);
    const frac = pos - @as(f32, @floatFromInt(i));
    if (i >= SQUASH_LUT_SIZE) return @floatCast(LUT.squash_tbl[SQUASH_LUT_SIZE]);
    const a = LUT.squash_tbl[i];
    const b = LUT.squash_tbl[i + 1];
    return @floatCast(a + (b - a) * frac);
}

// Exponencial rapida y determinista para x <= 0 (x86_64 == wasm32)
// Usa (1 + x/256)^256 por 8 elevaciones al cuadrado -> error < 0.004,
// mas rapido que libm @exp en freestanding WASM y sin ramas no deterministas.
inline fn fastExpNeg(x_in: f64) f64 {
    if (x_in <= -24.0) return 0.0;
    if (x_in >= 0.0) return 1.0;
    var y = 1.0 + x_in * (1.0 / 256.0);
    if (y <= 0.0) return 0.0;
    y *= y; // 2
    y *= y; // 4
    y *= y; // 8
    y *= y; // 16
    y *= y; // 32
    y *= y; // 64
    y *= y; // 128
    y *= y; // 256
    return y;
}

inline fn fastTanhVec(v: F32x8) F32x8 {
    const lo: F32x8 = @splat(-3.5);
    const hi: F32x8 = @splat(3.5);
    const c27: F32x8 = @splat(27.0);
    const c9: F32x8 = @splat(9.0);
    const xc = @max(lo, @min(hi, v));
    const x2 = xc * xc;
    return @max(@as(F32x8, @splat(-1.0)), @min(@as(F32x8, @splat(1.0)), (xc * (c27 + x2)) / (c27 + c9 * x2)));
}

inline fn fastSigmoid(x: f32) f32 {
    return @floatCast(squash(x));
}

// ----------------------------------------------------------------------------
// Utilidades deterministas
// ----------------------------------------------------------------------------
pub inline fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9E3779B97F4A7C15;
    var z: u64 = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

inline fn detUniform(state: *u64, lo: f32, hi: f32) f32 {
    const u: f64 = @as(f64, @floatFromInt(splitmix64(state) >> 11)) * (1.0 / 9007199254740992.0);
    return @floatCast(@as(f64, lo) + (@as(f64, hi) - @as(f64, lo)) * u);
}

inline fn mix32(x: u32) u32 {
    var h = x;
    h ^= h >> 16;
    h *%= 0x7feb352d;
    h ^= h >> 15;
    h *%= 0x846ca68b;
    h ^= h >> 16;
    return h;
}

inline fn clampP12(p: f64) u16 {
    const scaled = @round(p * @as(f64, @floatFromInt(P_SCALE)));
    const clamped = std.math.clamp(scaled, 1.0, @as(f64, @floatFromInt(P_SCALE - 1)));
    return @intFromFloat(clamped);
}

pub fn crc32(data: []const u8) u32 {
    return std.hash.Crc32.hash(data);
}

// ----------------------------------------------------------------------------
// Contadores adaptativos sin divisiones en ruta caliente
// ----------------------------------------------------------------------------
const LaplaceCnt = struct {
    c0: u32 = 0,
    c1: u32 = 0,

    inline fn prob(self: *const LaplaceCnt) f64 {
        const den = self.c0 + self.c1 + 2;
        if (den < LUT.inv_laplace.len) {
            return @as(f64, @floatFromInt(self.c1 + 1)) * LUT.inv_laplace[den];
        }
        return @as(f64, @floatFromInt(self.c1 + 1)) / @as(f64, @floatFromInt(den));
    }

    inline fn update(self: *LaplaceCnt, bit: u1) void {
        if (bit == 1) self.c1 += 1 else self.c0 += 1;
        if (self.c0 + self.c1 > 2000) {
            self.c0 >>= 1;
            self.c1 >>= 1;
        }
    }
};

const CompactCnt = struct {
    p: u16 = 32768,
    n: u16 = 0,

    inline fn prob(self: *const CompactCnt) f64 {
        const raw: f64 = @as(f64, @floatFromInt(self.p)) * (1.0 / 65536.0);
        const eps: f64 = 1.0 / @as(f64, @floatFromInt(P_SCALE));
        return std.math.clamp(raw, eps, 1.0 - eps);
    }

    inline fn update(self: *CompactCnt, bit: u1) void {
        if (self.n < 256) self.n += 1;
        const target: i32 = if (bit == 1) 65535 else 0;
        const cur: i32 = @intCast(self.p);
        const diff: i32 = target - cur;
        const inv: i64 = @intCast(LUT.inv_cnt_q16[self.n]);
        const step: i32 = @intCast((@as(i64, diff) * inv) >> 16);
        self.p = @intCast(std.math.clamp(cur + step, 0, 65535));
    }
};

// ----------------------------------------------------------------------------
// E1: MLP Online Vectorizado SIMD (48 -> 24 -> 1, fastTanh + Adam SIMD)
// ----------------------------------------------------------------------------
const NeuralModel = struct {
    w1: [N_HID][IN_CHUNKS]F32x8,
    mw1: [N_HID][IN_CHUNKS]F32x8,
    vw1: [N_HID][IN_CHUNKS]F32x8,

    b1: [HID_CHUNKS]F32x8,
    mb1: [HID_CHUNKS]F32x8,
    vb1: [HID_CHUNKS]F32x8,

    w2: [HID_CHUNKS]F32x8,
    mw2: [HID_CHUNKS]F32x8,
    vw2: [HID_CHUNKS]F32x8,

    b2: f32,
    mb2: f32,
    vb2: f32,

    beta1_pow: f32,
    beta2_pow: f32,

    x: [IN_CHUNKS]F32x8,
    h: [HID_CHUNKS]F32x8,
    p_prob: f32,

    bit_hist: u64,
    byte_hist: [8]u8,
    byte_pos: u32,
    bit_in_byte: u4,
    cur_byte: u8,

    fn init(self: *NeuralModel) void {
        self.* = std.mem.zeroes(NeuralModel);
        var seed: u64 = 0xC0FFEE1234567890;
        const s1: f32 = @sqrt(1.0 / @as(f32, @floatFromInt(N_IN_RAW)));
        const s2: f32 = @sqrt(1.0 / @as(f32, @floatFromInt(N_HID)));
        for (0..N_HID) |j| {
            var idx: usize = 0;
            for (0..IN_CHUNKS) |c| {
                var arr: [8]f32 = @splat(0.0);
                for (0..8) |lane| {
                    const v = detUniform(&seed, -s1, s1);
                    arr[lane] = if (idx < N_IN_RAW) v else 0.0;
                    idx += 1;
                }
                self.w1[j][c] = arr;
            }
        }
        for (0..HID_CHUNKS) |c| {
            var arr: [8]f32 = undefined;
            for (0..8) |lane| arr[lane] = detUniform(&seed, -s2, s2);
            self.w2[c] = arr;
        }
        self.x[0] = @splat(-1.0);
        self.x[1] = @splat(-1.0);
        self.x[2] = @splat(-1.0);
        self.x[3] = @splat(-1.0);
        self.x[4] = .{ -1.0, -1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0 };
        self.x[5] = .{ 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0 };
        self.beta1_pow = 1.0;
        self.beta2_pow = 1.0;
    }

    inline fn prevByte(self: *const NeuralModel, dist: u32) u8 {
        return self.byte_hist[(self.byte_pos -% dist) & 7];
    }

    fn predict(self: *NeuralModel) f64 {
        var logit_v: F32x8 = @splat(0.0);
        const x0 = self.x[0];
        const x1 = self.x[1];
        const x2 = self.x[2];
        const x3 = self.x[3];
        const x4 = self.x[4];
        const x5 = self.x[5];

        inline for (0..HID_CHUNKS) |hc| {
            var acc_arr: [8]f32 = self.b1[hc];
            inline for (0..8) |lane| {
                const j = hc * 8 + lane;
                const dot = self.w1[j][0] * x0 +
                    self.w1[j][1] * x1 +
                    self.w1[j][2] * x2 +
                    self.w1[j][3] * x3 +
                    self.w1[j][4] * x4 +
                    self.w1[j][5] * x5;
                acc_arr[lane] += @reduce(.Add, dot);
            }
            const hv = fastTanhVec(acc_arr);
            self.h[hc] = hv;
            logit_v += self.w2[hc] * hv;
        }
        const logit = std.math.clamp(self.b2 + @reduce(.Add, logit_v), -10.0, 10.0);
        const eps: f32 = 1.0 / @as(f32, @floatFromInt(P_SCALE));
        const p = std.math.clamp(fastSigmoid(logit), eps, 1.0 - eps);
        self.p_prob = p;
        return @floatCast(p);
    }

    inline fn adamStepScalar(w: *f32, m: *f32, v: *f32, g: f32, lr: f32, ib1: f32, ib2: f32, wd: f32) void {
        const b1: f32 = 0.9;
        const b2: f32 = 0.999;
        const gw = g + wd * w.*;
        m.* = b1 * m.* + (1.0 - b1) * gw;
        v.* = b2 * v.* + (1.0 - b2) * gw * gw;
        w.* -= lr * (m.* * ib1) / (@sqrt(v.* * ib2) + 1e-6);
    }

    inline fn adamStepVec(w: *F32x8, m: *F32x8, v: *F32x8, g: F32x8, lr_v: F32x8, ib1_v: F32x8, ib2_v: F32x8, wd_v: F32x8) void {
        const b1: F32x8 = @splat(0.9);
        const one_b1: F32x8 = @splat(0.1);
        const b2: F32x8 = @splat(0.999);
        const one_b2: F32x8 = @splat(0.001);
        const eps_v: F32x8 = @splat(1e-6);

        const gw = g + wd_v * w.*;
        const mn = b1 * m.* + one_b1 * gw;
        const vn = b2 * v.* + one_b2 * (gw * gw);
        m.* = mn;
        v.* = vn;
        w.* -= lr_v * (mn * ib1_v) / (@sqrt(vn * ib2_v) + eps_v);
    }

    fn update(self: *NeuralModel, bit: u1, lr: f32) void {
        const dz: f32 = self.p_prob - @as(f32, @floatFromInt(bit));
        const wd: f32 = 1e-4;
        self.beta1_pow *= 0.9;
        self.beta2_pow *= 0.999;
        const ib1: f32 = 1.0 / (1.0 - self.beta1_pow);
        const ib2: f32 = 1.0 / (1.0 - self.beta2_pow);

        const dz_v: F32x8 = @splat(dz);
        const lr_v: F32x8 = @splat(lr);
        const ib1_v: F32x8 = @splat(ib1);
        const ib2_v: F32x8 = @splat(ib2);
        const wd_v: F32x8 = @splat(wd);
        const zero_v: F32x8 = @splat(0.0);
        const one_v: F32x8 = @splat(1.0);

        const w2_old: [HID_CHUNKS]F32x8 = self.w2;

        inline for (0..HID_CHUNKS) |hc| {
            adamStepVec(&self.w2[hc], &self.mw2[hc], &self.vw2[hc], dz_v * self.h[hc], lr_v, ib1_v, ib2_v, wd_v);
        }
        adamStepScalar(&self.b2, &self.mb2, &self.vb2, dz, lr, ib1, ib2, 0.0);

        inline for (0..HID_CHUNKS) |hc| {
            const hv = self.h[hc];
            const dh_v = dz_v * w2_old[hc] * (one_v - hv * hv);
            adamStepVec(&self.b1[hc], &self.mb1[hc], &self.vb1[hc], dh_v, lr_v, ib1_v, ib2_v, zero_v);

            const dh_arr: [8]f32 = dh_v;
            inline for (0..8) |lane| {
                const dh = dh_arr[lane];
                if (@abs(dh) > 1e-7) {
                    const j = hc * 8 + lane;
                    const dh_splat: F32x8 = @splat(dh);
                    inline for (0..IN_CHUNKS) |ic| {
                        adamStepVec(&self.w1[j][ic], &self.mw1[j][ic], &self.vw1[j][ic], dh_splat * self.x[ic], lr_v, ib1_v, ib2_v, wd_v);
                    }
                }
            }
        }

        // Actualizacion incremental de historial y vector SIMD self.x
        const b_f: f32 = if (bit == 1) 1.0 else -1.0;
        self.bit_hist = (self.bit_hist << 1) | @as(u64, bit);
        self.cur_byte = (self.cur_byte << 1) | @as(u8, bit);
        self.bit_in_byte += 1;
        if (self.bit_in_byte == 8) {
            self.byte_hist[self.byte_pos & 7] = self.cur_byte;
            self.byte_pos +%= 1;
            self.cur_byte = 0;
            self.bit_in_byte = 0;
        }

        // Shift incremental de los 32 bits en x[0..4] (evita 32 shifts por bit)
        const s0: [8]f32 = self.x[0];
        const s1: [8]f32 = self.x[1];
        const s2: [8]f32 = self.x[2];
        const s3: [8]f32 = self.x[3];
        self.x[3] = .{ s2[7], s3[0], s3[1], s3[2], s3[3], s3[4], s3[5], s3[6] };
        self.x[2] = .{ s1[7], s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6] };
        self.x[1] = .{ s0[7], s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6] };
        self.x[0] = .{ b_f, s0[0], s0[1], s0[2], s0[3], s0[4], s0[5], s0[6] };

        const inv127: f32 = 1.0 / 127.5;
        const bib: usize = self.bit_in_byte;
        if (bib == 0) {
            self.x[4] = .{
                @as(f32, @floatFromInt(self.prevByte(1))) * inv127 - 1.0,
                @as(f32, @floatFromInt(self.prevByte(2))) * inv127 - 1.0,
                @as(f32, @floatFromInt(self.prevByte(3))) * inv127 - 1.0,
                @as(f32, @floatFromInt(self.prevByte(4))) * inv127 - 1.0,
                1.0,
                0.0,
                0.0,
                0.0,
            };
            self.x[5] = .{ 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0 };
        } else {
            const shifted: u32 = @as(u32, self.cur_byte) << @as(u5, @intCast(8 - self.bit_in_byte));
            self.x[4][4] = if (bib == 0) 1.0 else 0.0;
            self.x[4][5] = if (bib == 1) 1.0 else 0.0;
            self.x[4][6] = if (bib == 2) 1.0 else 0.0;
            self.x[4][7] = if (bib == 3) 1.0 else 0.0;
            self.x[5] = .{
                if (bib == 4) 1.0 else 0.0,
                if (bib == 5) 1.0 else 0.0,
                if (bib == 6) 1.0 else 0.0,
                if (bib == 7) 1.0 else 0.0,
                @as(f32, @floatFromInt(shifted)) * inv127 - 1.0,
                0.0,
                0.0,
                0.0,
            };
        }
    }
};

// ----------------------------------------------------------------------------
// E2: Predictor multiescala por plano de bits (lags diadicos 2^0 .. 2^14)
// ----------------------------------------------------------------------------
const BitPlaneModel = struct {
    ring: [MAX_BP_LAG]u8,
    pos: usize,
    bit_in_byte: u4,
    cur_byte: u8,
    cnt: [8][N_LAGS][2]LaplaceCnt,
    w: [8][N_LAGS]f64,
    last_p: [N_LAGS]f64,
    last_ref: [N_LAGS]u1,
    last_avail: [N_LAGS]bool,

    fn init(self: *BitPlaneModel) void {
        self.* = std.mem.zeroes(BitPlaneModel);
        const init_w: f64 = 1.0 / @as(f64, @floatFromInt(N_LAGS));
        for (0..8) |b| {
            for (0..N_LAGS) |k| self.w[b][k] = init_w;
        }
    }

    fn predict(self: *BitPlaneModel) f64 {
        const bpos: usize = self.bit_in_byte;
        const shift: u3 = @intCast(7 - bpos);
        var mix: f64 = 0.0;
        var wsum: f64 = 0.0;
        for (0..N_LAGS) |k| {
            const lag: usize = @as(usize, 1) << @as(u5, @intCast(k));
            if (self.pos >= lag) {
                const ref: u1 = @truncate((self.ring[(self.pos - lag) & BP_MASK] >> shift) & 1);
                self.last_ref[k] = ref;
                self.last_p[k] = self.cnt[bpos][k][ref].prob();
                self.last_avail[k] = true;
            } else {
                self.last_p[k] = 0.5;
                self.last_avail[k] = false;
            }
            mix += self.w[bpos][k] * self.last_p[k];
            wsum += self.w[bpos][k];
        }
        return if (wsum > 0.0) mix / wsum else 0.5;
    }

    fn update(self: *BitPlaneModel, bit: u1) void {
        const bpos: usize = self.bit_in_byte;
        const sw: f64 = 0.0005;
        const inv_lags: f64 = 1.0 / @as(f64, @floatFromInt(N_LAGS));
        var wsum: f64 = 0.0;
        for (0..N_LAGS) |k| {
            const lk = if (bit == 1) self.last_p[k] else (1.0 - self.last_p[k]);
            self.w[bpos][k] *= if (lk > 1e-9) lk else 1e-9;
            wsum += self.w[bpos][k];
            if (self.last_avail[k]) {
                self.cnt[bpos][k][self.last_ref[k]].update(bit);
            }
        }
        if (wsum > 0.0) {
            const inv_ws = 1.0 / wsum;
            for (0..N_LAGS) |k| {
                self.w[bpos][k] = (1.0 - sw) * (self.w[bpos][k] * inv_ws) + sw * inv_lags;
            }
        }
        self.cur_byte = (self.cur_byte << 1) | @as(u8, bit);
        self.bit_in_byte += 1;
        if (self.bit_in_byte == 8) {
            self.ring[self.pos & BP_MASK] = self.cur_byte;
            self.pos += 1;
            self.cur_byte = 0;
            self.bit_in_byte = 0;
        }
    }
};

// ----------------------------------------------------------------------------
// E3: Context/Match PAQ-LogOdds v6 (O0..O5 + LZ 2-slot + SSE 1D)
// ----------------------------------------------------------------------------
const N_CM_SUB: usize = 7; // O0, O1, O2, O3, O4, O5, Match
const SSE_BINS: usize = 33; // [-8..+8] paso 0.5

const ContextMatchModel = struct {
    allocator: std.mem.Allocator,
    t0: [2048]CompactCnt,
    t: [5][]CompactCnt, // O1, O2, O3, O4, O5
    match_ht1: [MATCH_HT]usize, // hash 3B
    match_ht2: [MATCH_HT][2]usize, // hash 4B (2 ranuras para evitar colisiones)
    buf: [MATCH_WIN]u8,
    pos: usize,
    match_ptr: usize,
    match_len: usize,
    bit_in_byte: u4,
    cur_byte: u8,
    last_idx: [6]usize,
    last_s: [N_CM_SUB]f32,
    last_mix_p: f64,
    last_sse_bin: usize,
    last_sse_p: f64,
    mw: [8][N_CM_SUB]f32,
    sse: [8][SSE_BINS]CompactCnt,

    fn init(self: *ContextMatchModel, allocator: std.mem.Allocator) !void {
        self.allocator = allocator;
        for (&self.t0) |*c| c.* = .{};
        @memset(&self.match_ht1, 0);
        for (&self.match_ht2) |*pair| pair.* = .{ 0, 0 };
        @memset(&self.buf, 0);
        self.pos = 0;
        self.match_ptr = 0;
        self.match_len = 0;
        self.bit_in_byte = 0;
        self.cur_byte = 0;
        @memset(&self.last_idx, 0);
        @memset(&self.last_s, 0.0);
        self.last_mix_p = 0.5;
        self.last_sse_bin = SSE_BINS / 2;
        self.last_sse_p = 0.5;

        for (0..8) |b| {
            self.mw[b] = .{ 0.10, 0.14, 0.16, 0.16, 0.14, 0.10, 0.22 };
            for (0..SSE_BINS) |s| {
                // Inicializacion neutra de calibracion SSE a lo largo de [-8..+8]
                const x: f32 = -8.0 + @as(f32, @floatFromInt(s)) * 0.5;
                const p0: u16 = @intFromFloat(std.math.clamp(squash(x) * 65535.0, 1.0, 65534.0));
                self.sse[b][s] = .{ .p = p0, .n = 6 };
            }
        }

        const sizes = [_]usize{ CM_SIZE, CM_SIZE, CM_SIZE, CM_O4_SIZE, CM_O5_SIZE };
        var built: usize = 0;
        errdefer {
            for (0..built) |k| allocator.free(self.t[k]);
        }
        for (0..5) |m| {
            self.t[m] = try allocator.alloc(CompactCnt, sizes[m]);
            for (self.t[m]) |*c| c.* = .{};
            built += 1;
        }
    }

    fn deinit(self: *ContextMatchModel) void {
        for (0..5) |m| self.allocator.free(self.t[m]);
    }

    inline fn prev(self: *const ContextMatchModel, dist: usize) u32 {
        return if (self.pos >= dist) @as(u32, self.buf[(self.pos - dist) & MATCH_MASK]) else 0;
    }

    inline fn matchLenAt(self: *const ContextMatchModel, cand: usize) usize {
        if (cand < 4 or self.pos <= cand or (self.pos - cand) >= MATCH_WIN) return 0;
        var len: usize = 0;
        while (len < 16 and cand >= len + 1 and self.pos >= len + 1) : (len += 1) {
            if (self.buf[(cand - 1 - len) & MATCH_MASK] != self.buf[(self.pos - 1 - len) & MATCH_MASK]) break;
        }
        return len;
    }

    fn predict(self: *ContextMatchModel) f64 {
        const bpos: usize = self.bit_in_byte;
        const partial: u32 = (@as(u32, self.cur_byte) << 3) | @as(u32, @intCast(bpos));
        const b1 = self.prev(1);
        const b2 = self.prev(2);
        const b3 = self.prev(3);
        const b4 = self.prev(4);
        const b5 = self.prev(5);

        const h12 = partial ^ (b1 << 11) ^ (b2 << 19);
        const idx0: usize = partial & 2047;
        const idx1: usize = (partial ^ (b1 << 11)) & CM_MASK;
        const idx2: usize = mix32(h12) & CM_MASK;
        const idx3: usize = mix32(h12 ^ (b3 << 25)) & CM_MASK;
        const h1234 = mix32(h12) ^ (b3 << 13) ^ (b4 << 21);
        const idx4: usize = mix32(h1234) & CM_O4_MASK;
        const idx5: usize = mix32(mix32(h1234) ^ (b5 *% 0x9e3779b1)) & CM_O5_MASK;

        self.last_idx = .{ idx0, idx1, idx2, idx3, idx4, idx5 };

        self.last_s[0] = stretch(self.t0[idx0].prob());
        self.last_s[1] = stretch(self.t[0][idx1].prob());
        self.last_s[2] = stretch(self.t[1][idx2].prob());
        self.last_s[3] = stretch(self.t[2][idx3].prob());
        self.last_s[4] = stretch(self.t[3][idx4].prob());
        self.last_s[5] = stretch(self.t[4][idx5].prob());

        if (self.match_len > 0) {
            const pred_byte = self.buf[self.match_ptr & MATCH_MASK];
            const prefix_ok = (bpos == 0) or
                ((pred_byte >> @as(u3, @intCast(8 - bpos))) == self.cur_byte);
            if (prefix_ok) {
                const shift: u3 = @intCast(7 - bpos);
                const pred_bit = (pred_byte >> shift) & 1;
                const lf: f64 = @floatFromInt(self.match_len);
                const conf: f64 = 0.5 + 0.4994 * (lf / (lf + 1.55));
                self.last_s[6] = stretch(if (pred_bit == 1) conf else (1.0 - conf));
            } else {
                self.match_len = 0;
                self.last_s[6] = 0.0;
            }
        } else {
            self.last_s[6] = 0.0;
        }

        var logit: f32 = 0.0;
        inline for (0..N_CM_SUB) |m| {
            logit += self.mw[bpos][m] * self.last_s[m];
        }
        const eps: f64 = 1.0 / @as(f64, @floatFromInt(P_SCALE));
        const mix_p = std.math.clamp(squash(logit), eps, 1.0 - eps);
        self.last_mix_p = mix_p;

        // Calibracion SSE 1D suave sobre logit acotado [-8, +8]
        const bin_f = @round((std.math.clamp(logit, -8.0, 8.0) + 8.0) * 2.0);
        const bin: usize = @intFromFloat(std.math.clamp(bin_f, 0.0, @as(f32, @floatFromInt(SSE_BINS - 1))));
        self.last_sse_bin = bin;
        const sse_p = self.sse[bpos][bin].prob();
        self.last_sse_p = sse_p;

        return std.math.clamp(0.72 * mix_p + 0.28 * sse_p, eps, 1.0 - eps);
    }

    fn update(self: *ContextMatchModel, bit: u1) void {
        const bpos: usize = self.bit_in_byte;
        const err: f32 = @as(f32, @floatFromInt(bit)) - @as(f32, @floatCast(self.last_mix_p));
        const eta: f32 = 0.011;
        inline for (0..N_CM_SUB) |m| {
            const nw = self.mw[bpos][m] + eta * err * self.last_s[m];
            self.mw[bpos][m] = std.math.clamp(nw, -0.5, 4.5);
        }

        self.sse[bpos][self.last_sse_bin].update(bit);
        self.t0[self.last_idx[0]].update(bit);
        inline for (0..5) |m| {
            self.t[m][self.last_idx[m + 1]].update(bit);
        }

        self.cur_byte = (self.cur_byte << 1) | @as(u8, bit);
        self.bit_in_byte += 1;
        if (self.bit_in_byte == 8) {
            const cur = self.cur_byte;
            if (self.match_len > 0) {
                if (self.buf[self.match_ptr & MATCH_MASK] == cur) {
                    self.match_ptr += 1;
                    if (self.match_len < 1024) self.match_len += 1;
                } else {
                    self.match_len = 0;
                }
            }
            self.buf[self.pos & MATCH_MASK] = cur;
            self.pos += 1;

            if (self.pos >= 5) {
                const p1 = self.prev(1);
                const p2 = self.prev(2);
                const p3 = self.prev(3);
                const p4 = self.prev(4);
                const h4: usize = mix32((p1 << 24) | (p2 << 16) | (p3 << 8) | p4) & MATCH_HT_MASK;
                const h3: usize = mix32((p1 << 16) | (p2 << 8) | p3) & MATCH_HT_MASK;

                if (self.match_len == 0) {
                    const c4a = self.match_ht2[h4][0];
                    const c4b = self.match_ht2[h4][1];
                    const l4a = self.matchLenAt(c4a);
                    const l4b = self.matchLenAt(c4b);

                    var best_ptr: usize = 0;
                    var best_len: usize = 0;
                    if (l4a >= 4 and l4a >= best_len) {
                        best_len = l4a;
                        best_ptr = c4a;
                    }
                    if (l4b >= 4 and l4b > best_len) {
                        best_len = l4b;
                        best_ptr = c4b;
                    }
                    if (best_len >= 4) {
                        self.match_ptr = best_ptr;
                        self.match_len = best_len;
                    } else {
                        const cand3 = self.match_ht1[h3];
                        const l3 = self.matchLenAt(cand3);
                        if (l3 >= 3) {
                            self.match_ptr = cand3;
                            self.match_len = l3;
                        }
                    }
                }
                self.match_ht2[h4][1] = self.match_ht2[h4][0];
                self.match_ht2[h4][0] = self.pos;
                self.match_ht1[h3] = self.pos;
            }
            self.cur_byte = 0;
            self.bit_in_byte = 0;
        }
    }
};

// ----------------------------------------------------------------------------
// E4: SciML-AR / SINDy RLS Cuadratico 10D (padded 12D SIMD F64x4)
//     + CDF adaptativa (mezcla Laplace / Logistica segun curtosis observada)
// ----------------------------------------------------------------------------
const RlsSciMLModel = struct {
    w: [RLS_DIM_PAD]f64,
    p_mat: [RLS_DIM][RLS_VEC_CHUNKS]F64x4,
    phi: [RLS_DIM_PAD]f64,
    ring: [8]f64,
    bytes_seen: usize,
    var_ema: f64,
    abs_ema: f64, // E[|err|] para estimar curtosis: gaussiana/uniforme -> ratio bajo
    var_base: f64,
    var_slope: f64,
    last_df2: f64,
    mu: f64,
    b_scale: f64,
    gauss_mix: f64, // 0 = Laplace puro, 1 = Logistica/Gaussiana (mejor para ruido +-3/+-2)
    bit_in_byte: u4,
    lo: f64,
    hi: f64,
    c_lo: f64,
    c_hi: f64,
    c_mid: f64,
    cur_byte: u8,

    fn init(self: *RlsSciMLModel) void {
        self.* = std.mem.zeroes(RlsSciMLModel);
        self.resetCov();
        self.var_ema = 0.06 * 0.06;
        self.abs_ema = 0.048;
        self.var_base = 0.02 * 0.02;
        self.var_slope = 0.0;
        self.last_df2 = 0.0;
        self.mu = 0.5;
        self.b_scale = 0.04;
        self.gauss_mix = 0.5;
        self.lo = 0.0;
        self.hi = 256.0;
        self.c_lo = 0.0;
        self.c_hi = 1.0;
        self.c_mid = 0.5;
    }

    fn resetCov(self: *RlsSciMLModel) void {
        for (0..RLS_DIM) |i| {
            var row: [RLS_DIM_PAD]f64 = @splat(0.0);
            row[i] = 10.0;
            self.p_mat[i][0] = row[0..4].*;
            self.p_mat[i][1] = row[4..8].*;
            self.p_mat[i][2] = row[8..12].*;
        }
    }

    inline fn prev(self: *const RlsSciMLModel, dist: usize) f64 {
        return if (self.bytes_seen >= dist) self.ring[(self.bytes_seen - dist) & 7] else 0.5;
    }

    inline fn hybridCdf(self: *const RlsSciMLModel, v: f64) f64 {
        const diff = v - self.mu;
        const z = diff / self.b_scale;
        // Laplace CDF
        const c_lap = if (z < 0.0)
            0.5 * fastExpNeg(z)
        else
            1.0 - 0.5 * fastExpNeg(-z);
        // Logistica (sigma = s * pi / sqrt(3)) + blend uniforme acotada cuando shape_r alto
        const zl = z * 1.282549830161864;
        const c_log = if (zl < 0.0) blk: {
            const e = fastExpNeg(zl);
            break :blk e / (1.0 + e);
        } else blk: {
            const e = fastExpNeg(-zl);
            break :blk 1.0 / (1.0 + e);
        };
        // Uniforme suave en [-sqrt(3)*sigma, +sqrt(3)*sigma] => |z| <= sqrt(6) = 2.4495
        const u_raw = 0.5 + diff / (self.b_scale * 4.898979485566356);
        const c_uni = std.math.clamp(u_raw, 0.0, 1.0);
        const c_platy = 0.55 * c_log + 0.45 * c_uni;
        return (1.0 - self.gauss_mix) * c_lap + self.gauss_mix * c_platy;
    }

    fn beginByte(self: *RlsSciMLModel) void {
        const x1 = self.prev(1);
        const x2 = self.prev(2);
        const x3 = self.prev(3);
        const x4 = self.prev(4);
        const x5 = self.prev(5);
        const x6 = self.prev(6);
        self.phi = .{ 1.0, x1, x2, x3, x4, x5, x6, x1 * x1, x2 * x2, x1 * x2, 0.0, 0.0 };

        const w0: F64x4 = self.w[0..4].*;
        const w1: F64x4 = self.w[4..8].*;
        const w2: F64x4 = self.w[8..12].*;
        const p0: F64x4 = self.phi[0..4].*;
        const p1: F64x4 = self.phi[4..8].*;
        const p2: F64x4 = self.phi[8..12].*;
        var pred: f64 = @reduce(.Add, w0 * p0 + w1 * p1 + w2 * p2);
        if (!std.math.isFinite(pred)) pred = 0.5;
        self.mu = std.math.clamp(pred, 0.0, 1.0);

        const df_dx1 = self.w[1] + 2.0 * self.w[7] * x1 + self.w[9] * x2;
        const df2 = std.math.clamp(df_dx1 * df_dx1, 0.0, 36.0);
        self.last_df2 = df2;

        const v_est = if (self.bytes_seen >= 96)
            @min(self.var_ema * 2.5, @max(self.var_base + self.var_slope * df2, 0.000004))
        else
            self.var_ema;
        const sigma: f64 = @max(@sqrt(@max(v_est, 1e-6)), 0.0035);
        self.b_scale = sigma * 0.7071067811865476;

        // Estimacion de forma: ratio E[|e|]/sigma
        // Laplace = 0.707, Gaussiana = 0.798, Uniforme = 0.866
        const shape_r = self.abs_ema / sigma;
        self.gauss_mix = std.math.clamp((shape_r - 0.68) / 0.14, 0.0, 1.0);

        self.lo = 0.0;
        self.hi = 256.0;
        self.c_lo = self.hybridCdf(-0.5 / 255.0);
        self.c_hi = self.hybridCdf(255.5 / 255.0);
    }

    fn predict(self: *RlsSciMLModel) f64 {
        if (self.bit_in_byte == 0) self.beginByte();
        const mid = 0.5 * (self.lo + self.hi);
        const c_mid = self.hybridCdf((mid - 0.5) / 255.0);
        self.c_mid = c_mid;
        const denom = self.c_hi - self.c_lo;
        const eps: f64 = 1.0 / @as(f64, @floatFromInt(P_SCALE));
        const p1 = if (denom > 1e-12) (self.c_hi - c_mid) / denom else 0.5;
        return std.math.clamp(p1, eps, 1.0 - eps);
    }

    fn update(self: *RlsSciMLModel, bit: u1) void {
        const mid = 0.5 * (self.lo + self.hi);
        if (bit == 1) {
            self.lo = mid;
            self.c_lo = self.c_mid;
        } else {
            self.hi = mid;
            self.c_hi = self.c_mid;
        }

        self.cur_byte = (self.cur_byte << 1) | @as(u8, bit);
        self.bit_in_byte += 1;
        if (self.bit_in_byte == 8) {
            const y: f64 = @as(f64, @floatFromInt(self.cur_byte)) / 255.0;
            const err: f64 = y - self.mu;
            const err2: f64 = err * err;

            if (self.bytes_seen >= 6) {
                const lam: f64 = if (self.bytes_seen < 128) 0.992 else 0.999;
                const inv_lam: f64 = 1.0 / lam;

                const ph0: F64x4 = self.phi[0..4].*;
                const ph1: F64x4 = self.phi[4..8].*;
                const ph2: F64x4 = self.phi[8..12].*;

                var p_phi: [RLS_DIM_PAD]f64 = @splat(0.0);
                var denom: f64 = lam;
                for (0..RLS_DIM) |i| {
                    const dot = self.p_mat[i][0] * ph0 + self.p_mat[i][1] * ph1 + self.p_mat[i][2] * ph2;
                    const acc = @reduce(.Add, dot);
                    p_phi[i] = acc;
                    denom += self.phi[i] * acc;
                }

                if (std.math.isFinite(denom) and denom > 1e-9) {
                    const inv_d = 1.0 / denom;
                    var k: [RLS_DIM]f64 = undefined;
                    for (0..RLS_DIM) |i| {
                        k[i] = p_phi[i] * inv_d;
                        self.w[i] += k[i] * err;
                    }

                    const pf0: F64x4 = p_phi[0..4].*;
                    const pf1: F64x4 = p_phi[4..8].*;
                    const pf2: F64x4 = p_phi[8..12].*;
                    const il_v: F64x4 = @splat(inv_lam);

                    var unstable = false;
                    inline for (0..RLS_DIM) |i| {
                        const ki_v: F64x4 = @splat(k[i]);
                        self.p_mat[i][0] = (self.p_mat[i][0] - ki_v * pf0) * il_v;
                        self.p_mat[i][1] = (self.p_mat[i][1] - ki_v * pf1) * il_v;
                        self.p_mat[i][2] = (self.p_mat[i][2] - ki_v * pf2) * il_v;
                        const diag = self.p_mat[i][i / 4][i % 4];
                        if (!std.math.isFinite(diag) or diag > 25.0 or diag < 1e-6) {
                            unstable = true;
                        }
                    }
                    if (unstable) self.resetCov();
                } else {
                    self.resetCov();
                }

                const alpha: f64 = if (self.bytes_seen < 128) 0.06 else 0.008;
                self.var_ema = (1.0 - alpha) * self.var_ema + alpha * err2;
                self.abs_ema = (1.0 - alpha) * self.abs_ema + alpha * @abs(err);

                if (self.bytes_seen >= 64) {
                    const pred_v = self.var_base + self.var_slope * self.last_df2;
                    const v_err = err2 - pred_v;
                    const lr_v = 0.004;
                    const norm = 1.0 + self.last_df2 * self.last_df2;
                    self.var_base = std.math.clamp(self.var_base + lr_v * v_err / norm, 0.00001, 0.15);
                    self.var_slope = std.math.clamp(self.var_slope + lr_v * v_err * self.last_df2 / norm, 0.0, 0.05);
                } else {
                    self.var_base = self.var_ema;
                }
            }

            self.ring[self.bytes_seen & 7] = y;
            self.bytes_seen += 1;
            self.cur_byte = 0;
            self.bit_in_byte = 0;
        }
    }
};

// ----------------------------------------------------------------------------
// Meta-Mezclador Bayesiano Universal v6 (5 expertos ortogonales)
// ----------------------------------------------------------------------------
pub const UniversalMLv6 = struct {
    e0: LaplaceCnt,
    e1: NeuralModel,
    e2: BitPlaneModel,
    e3: ContextMatchModel,
    e4: RlsSciMLModel,
    w: [N_EXP]f64,
    last_p: [N_EXP]f64,
    avg_w: [N_EXP]f64,
    bits_seen: u64,

    pub fn create(allocator: std.mem.Allocator) !*UniversalMLv6 {
        const u = try allocator.create(UniversalMLv6);
        errdefer allocator.destroy(u);
        u.e0 = .{};
        u.e1.init();
        u.e2.init();
        try u.e3.init(allocator);
        u.e4.init();
        u.w = .{ 0.44, 0.14, 0.14, 0.14, 0.14 };
        u.last_p = .{ 0.5, 0.5, 0.5, 0.5, 0.5 };
        u.avg_w = .{ 0.0, 0.0, 0.0, 0.0, 0.0 };
        u.bits_seen = 0;
        return u;
    }

    pub fn destroy(self: *UniversalMLv6, allocator: std.mem.Allocator) void {
        self.e3.deinit();
        allocator.destroy(self);
    }

    pub fn predict(self: *UniversalMLv6) u16 {
        self.last_p[0] = self.e0.prob();
        self.last_p[1] = self.e1.predict();
        self.last_p[2] = self.e2.predict();
        self.last_p[3] = self.e3.predict();
        self.last_p[4] = self.e4.predict();

        var mix: f64 = 0.0;
        var wsum: f64 = 0.0;
        inline for (0..N_EXP) |i| {
            mix += self.w[i] * self.last_p[i];
            wsum += self.w[i];
        }
        return clampP12(if (wsum > 0.0) mix / wsum else 0.5);
    }

    pub fn update(self: *UniversalMLv6, bit: u1, lr: f32) void {
        const sw: f64 = 0.00032;
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(N_EXP));
        var wsum: f64 = 0.0;
        inline for (0..N_EXP) |i| {
            const lk = if (bit == 1) self.last_p[i] else (1.0 - self.last_p[i]);
            self.w[i] *= if (lk > 1e-9) lk else 1e-9;
            wsum += self.w[i];
        }
        if (wsum > 0.0) {
            const inv_ws = 1.0 / wsum;
            inline for (0..N_EXP) |i| {
                self.w[i] = (1.0 - sw) * (self.w[i] * inv_ws) + sw * inv_n;
                self.avg_w[i] += self.w[i];
            }
        }
        self.bits_seen += 1;

        self.e0.update(bit);
        self.e1.update(bit, lr);
        self.e2.update(bit);
        self.e3.update(bit);
        self.e4.update(bit);
    }
};

// ----------------------------------------------------------------------------
// Codificador aritmetico binario exacto (32 bits, Witten-Neal-Cleary E1/E2/E3)
// ----------------------------------------------------------------------------
const AC_TOP: u32 = 0xFFFFFFFF;
const AC_HALF: u32 = 0x80000000;
const AC_Q1: u32 = 0x40000000;
const AC_Q3: u32 = 0xC0000000;

const ArithEncoder = struct {
    low: u32 = 0,
    high: u32 = AC_TOP,
    pending: u64 = 0,
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    cur_out: u8 = 0,
    bit_pos: u4 = 0,

    fn putBit(self: *ArithEncoder, bit: u1) !void {
        self.cur_out = (self.cur_out << 1) | @as(u8, bit);
        self.bit_pos += 1;
        if (self.bit_pos == 8) {
            try self.out.append(self.allocator, self.cur_out);
            self.cur_out = 0;
            self.bit_pos = 0;
        }
    }

    fn emit(self: *ArithEncoder, bit: u1) !void {
        try self.putBit(bit);
        const inv: u1 = 1 - bit;
        while (self.pending > 0) {
            try self.putBit(inv);
            self.pending -= 1;
        }
    }

    fn encodeBit(self: *ArithEncoder, bit: u1, p12: u16) !void {
        const range: u64 = @as(u64, self.high - self.low) + 1;
        const split_off: u64 = (range * @as(u64, p12)) >> 12;
        const split: u32 = self.low + @as(u32, @intCast(split_off - 1));
        if (bit == 1) self.high = split else self.low = split + 1;

        while (true) {
            if (self.high < AC_HALF) {
                try self.emit(0);
            } else if (self.low >= AC_HALF) {
                try self.emit(1);
                self.low -= AC_HALF;
                self.high -= AC_HALF;
            } else if (self.low >= AC_Q1 and self.high < AC_Q3) {
                self.pending += 1;
                self.low -= AC_Q1;
                self.high -= AC_Q1;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
        }
    }

    fn finish(self: *ArithEncoder) !void {
        self.pending += 1;
        if (self.low < AC_Q1) try self.emit(0) else try self.emit(1);
        if (self.bit_pos > 0) {
            const shifted = self.cur_out << @as(u3, @intCast(8 - self.bit_pos));
            try self.out.append(self.allocator, shifted);
        }
    }
};

const ArithDecoder = struct {
    low: u32 = 0,
    high: u32 = AC_TOP,
    value: u32 = 0,
    data: []const u8,
    byte_pos: usize = 0,
    bit_pos: u4 = 0,

    fn init(data: []const u8) ArithDecoder {
        var dec = ArithDecoder{ .data = data };
        for (0..32) |_| dec.value = (dec.value << 1) | @as(u32, dec.getBit());
        return dec;
    }

    inline fn getBit(self: *ArithDecoder) u1 {
        if (self.byte_pos >= self.data.len) return 0;
        const shift: u3 = @intCast(7 - self.bit_pos);
        const bit: u1 = @truncate((self.data[self.byte_pos] >> shift) & 1);
        self.bit_pos += 1;
        if (self.bit_pos == 8) {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        return bit;
    }

    fn decodeBit(self: *ArithDecoder, p12: u16) u1 {
        const range: u64 = @as(u64, self.high - self.low) + 1;
        const split_off: u64 = (range * @as(u64, p12)) >> 12;
        const split: u32 = self.low + @as(u32, @intCast(split_off - 1));
        var bit: u1 = 0;
        if (self.value <= split) {
            bit = 1;
            self.high = split;
        } else {
            bit = 0;
            self.low = split + 1;
        }

        while (true) {
            if (self.high < AC_HALF) {
                // nada
            } else if (self.low >= AC_HALF) {
                self.value -= AC_HALF;
                self.low -= AC_HALF;
                self.high -= AC_HALF;
            } else if (self.low >= AC_Q1 and self.high < AC_Q3) {
                self.value -= AC_Q1;
                self.low -= AC_Q1;
                self.high -= AC_Q1;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.value = (self.value << 1) | @as(u32, self.getBit());
        }
        return bit;
    }
};

// ----------------------------------------------------------------------------
// API publica de compresion / descompresion (sin I/O, apta para WASM y nativo)
// ----------------------------------------------------------------------------
pub const CompressResult = struct {
    data: []u8,
    avg_w: [N_EXP]f64,
};

pub fn compressRawWithTrace(
    allocator: std.mem.Allocator,
    input: []const u8,
    lr: f32,
    trace_out: ?*[TRACE_POINTS][N_EXP]f32,
) !CompressResult {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var avg_w: [N_EXP]f64 = .{ 0.0, 0.0, 0.0, 0.0, 0.0 };
    if (trace_out) |tr| {
        for (0..TRACE_POINTS) |t| tr[t] = .{ 0.2, 0.2, 0.2, 0.2, 0.2 };
    }
    if (input.len == 0) {
        return .{ .data = try out.toOwnedSlice(allocator), .avg_w = avg_w };
    }

    const u = try UniversalMLv6.create(allocator);
    defer u.destroy(allocator);

    const step_bytes: usize = @max(1, (input.len + TRACE_POINTS - 1) / TRACE_POINTS);
    var trace_idx: usize = 0;

    var enc = ArithEncoder{ .out = &out, .allocator = allocator };
    for (input, 0..) |byte, bi| {
        var b: i32 = 7;
        while (b >= 0) : (b -= 1) {
            const bit: u1 = @truncate((byte >> @as(u3, @intCast(b))) & 1);
            try enc.encodeBit(bit, u.predict());
            u.update(bit, lr);
        }
        if (trace_out) |tr| {
            if (((bi + 1) % step_bytes == 0 or bi + 1 == input.len) and trace_idx < TRACE_POINTS) {
                for (0..N_EXP) |e| tr[trace_idx][e] = @floatCast(u.w[e]);
                trace_idx += 1;
            }
        }
    }
    try enc.finish();

    if (trace_out) |tr| {
        const last_t = if (trace_idx > 0) trace_idx - 1 else 0;
        while (trace_idx < TRACE_POINTS) : (trace_idx += 1) {
            tr[trace_idx] = tr[last_t];
        }
    }

    if (u.bits_seen > 0) {
        const denom: f64 = @floatFromInt(u.bits_seen);
        for (0..N_EXP) |i| avg_w[i] = u.avg_w[i] / denom;
    }
    return .{ .data = try out.toOwnedSlice(allocator), .avg_w = avg_w };
}

pub fn compressRaw(allocator: std.mem.Allocator, input: []const u8, lr: f32) !CompressResult {
    return compressRawWithTrace(allocator, input, lr, null);
}

pub fn decompressRaw(allocator: std.mem.Allocator, comp: []const u8, orig_len: usize, lr: f32) ![]u8 {
    const out = try allocator.alloc(u8, orig_len);
    errdefer allocator.free(out);
    if (orig_len == 0) return out;

    const u = try UniversalMLv6.create(allocator);
    defer u.destroy(allocator);

    var dec = ArithDecoder.init(comp);
    for (0..orig_len) |i| {
        var byte: u8 = 0;
        for (0..8) |_| {
            const bit = dec.decodeBit(u.predict());
            u.update(bit, lr);
            byte = (byte << 1) | @as(u8, bit);
        }
        out[i] = byte;
    }
    return out;
}

// ----------------------------------------------------------------------------
// Contenedor .eml6 (chunked + CRC32 + nombre original + auto-store fallback)
// Cabecera (23 B + name_len):
//   [0..4]  magic = "EML6"
//   [4]     flags (FLAG_STORED | FLAG_HAS_CRC | FLAG_CHUNKED)
//   [5..9]  chunk_size (u32 LE)
//   [9..17] orig_len (u64 LE)
//   [17..21] crc32 (u32 LE)
//   [21..23] name_len (u16 LE)
//   [23..]  filename UTF-8 bytes
// Por cada bloque:
//   [0]     block_flags (0 = compressed, 1 = stored raw)
//   [1..5]  payload_len (u32 LE)
//   [5..]   payload bytes
// ----------------------------------------------------------------------------
pub const EML6_HEADER_BASE: usize = 23;

pub fn packEml6(
    allocator: std.mem.Allocator,
    input: []const u8,
    filename: []const u8,
    chunk_size: u32,
    auto_store: bool,
    lr: f32,
) ![]u8 {
    const cs: usize = if (chunk_size == 0) DEFAULT_CHUNK_SIZE else chunk_size;
    const safe_name = if (filename.len > 1024) filename[0..1024] else filename;
    const file_crc = crc32(input);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var hdr: [EML6_HEADER_BASE]u8 = undefined;
    @memcpy(hdr[0..4], MAGIC);
    hdr[4] = FLAG_HAS_CRC | FLAG_CHUNKED;
    std.mem.writeInt(u32, hdr[5..9], @intCast(cs), .little);
    std.mem.writeInt(u64, hdr[9..17], @intCast(input.len), .little);
    std.mem.writeInt(u32, hdr[17..21], file_crc, .little);
    std.mem.writeInt(u16, hdr[21..23], @intCast(safe_name.len), .little);

    try out.appendSlice(allocator, &hdr);
    try out.appendSlice(allocator, safe_name);

    var off: usize = 0;
    while (off < input.len) {
        const end = @min(off + cs, input.len);
        const block = input[off..end];
        const res = try compressRaw(allocator, block, lr);
        defer allocator.free(res.data);

        const use_raw = auto_store and res.data.len >= block.len;
        const payload = if (use_raw) block else res.data;
        var bh: [5]u8 = undefined;
        bh[0] = if (use_raw) FLAG_STORED else 0;
        std.mem.writeInt(u32, bh[1..5], @intCast(payload.len), .little);
        try out.appendSlice(allocator, &bh);
        try out.appendSlice(allocator, payload);
        off = end;
    }

    return out.toOwnedSlice(allocator);
}

pub const UnpackedEml6 = struct {
    data: []u8,
    filename: []u8,
    crc_ok: bool,
};

pub fn unpackEml6(allocator: std.mem.Allocator, packed_data: []const u8, lr: f32) !UnpackedEml6 {
    if (packed_data.len < EML6_HEADER_BASE or !std.mem.eql(u8, packed_data[0..4], MAGIC)) {
        return error.InvalidHeader;
    }
    const flags = packed_data[4];
    const chunk_size: usize = std.mem.readInt(u32, packed_data[5..9], .little);
    const orig_len: usize = @intCast(std.mem.readInt(u64, packed_data[9..17], .little));
    const expected_crc = std.mem.readInt(u32, packed_data[17..21], .little);
    const name_len: usize = std.mem.readInt(u16, packed_data[21..23], .little);

    if (packed_data.len < EML6_HEADER_BASE + name_len) return error.TruncatedHeader;
    const filename = try allocator.dupe(u8, packed_data[EML6_HEADER_BASE .. EML6_HEADER_BASE + name_len]);
    errdefer allocator.free(filename);

    var out = try allocator.alloc(u8, orig_len);
    errdefer allocator.free(out);

    var cursor: usize = EML6_HEADER_BASE + name_len;
    if ((flags & FLAG_CHUNKED) == 0) {
        if (packed_data.len < cursor + 4) return error.TruncatedBlock;
        const payload_len: usize = std.mem.readInt(u32, packed_data[cursor..][0..4], .little);
        cursor += 4;
        if (packed_data.len < cursor + payload_len) return error.TruncatedBlock;
        const payload = packed_data[cursor .. cursor + payload_len];
        if ((flags & FLAG_STORED) != 0) {
            if (payload.len != orig_len) return error.CorruptedSize;
            @memcpy(out, payload);
        } else {
            const dec = try decompressRaw(allocator, payload, orig_len, lr);
            defer allocator.free(dec);
            @memcpy(out, dec);
        }
    } else {
        var written: usize = 0;
        const cs: usize = if (chunk_size == 0) DEFAULT_CHUNK_SIZE else chunk_size;
        while (written < orig_len) {
            if (packed_data.len < cursor + 5) return error.TruncatedBlock;
            const bflags = packed_data[cursor];
            const payload_len: usize = std.mem.readInt(u32, packed_data[cursor + 1 ..][0..4], .little);
            cursor += 5;
            if (packed_data.len < cursor + payload_len) return error.TruncatedBlock;
            const payload = packed_data[cursor .. cursor + payload_len];
            cursor += payload_len;

            const block_orig_len = @min(cs, orig_len - written);
            if ((bflags & FLAG_STORED) != 0) {
                if (payload.len != block_orig_len) return error.CorruptedSize;
                @memcpy(out[written .. written + block_orig_len], payload);
            } else {
                const dec = try decompressRaw(allocator, payload, block_orig_len, lr);
                defer allocator.free(dec);
                @memcpy(out[written .. written + block_orig_len], dec);
            }
            written += block_orig_len;
        }
    }

    const crc_ok = if ((flags & FLAG_HAS_CRC) != 0) (crc32(out) == expected_crc) else true;
    return .{ .data = out, .filename = filename, .crc_ok = crc_ok };
}

// ----------------------------------------------------------------------------
// Generadores de bateria hostil (100% reproducibles, compartidos nativo/WASM)
// ----------------------------------------------------------------------------
pub fn fillRandom(buf: []u8, seed_in: u64) void {
    var s = seed_in;
    for (buf) |*b| b.* = @truncate(splitmix64(&s) >> 56);
}

pub fn fillLcg32(buf: []u8) void {
    var s: u64 = 123456789;
    for (buf) |*b| {
        s = (1103515245 *% s +% 12345) & 0x7FFFFFFF;
        b.* = @truncate((s >> 23) & 0xFF);
    }
}

pub fn fillXorshift32(buf: []u8) void {
    var xs: u32 = 0xDEADBEEF;
    for (buf) |*b| {
        xs ^= xs << 13;
        xs ^= xs >> 17;
        xs ^= xs << 5;
        b.* = @truncate(xs >> 24);
    }
}

pub fn fillLcg16Noisy(buf: []u8) void {
    var lcg: u32 = 12345;
    var rs: u64 = 888;
    for (buf) |*b| {
        lcg = (lcg *% 25173 +% 13849) & 0xFFFF;
        var v: u8 = @truncate(lcg >> 8);
        for (0..8) |k| {
            const u: f64 = @as(f64, @floatFromInt(splitmix64(&rs) >> 11)) * (1.0 / 9007199254740992.0);
            if (u < 0.05) v ^= (@as(u8, 1) << @as(u3, @intCast(k)));
        }
        b.* = v;
    }
}

pub fn fillLfsr15(buf: []u8) void {
    var lfsr: u16 = 0x5A5A;
    for (buf) |*b| {
        var by: u8 = 0;
        for (0..8) |_| {
            const fb: u16 = ((lfsr >> 0) ^ (lfsr >> 1)) & 1;
            lfsr = ((lfsr >> 1) | (fb << 14)) & 0x7FFF;
            by = (by << 1) | @as(u8, @truncate(fb));
        }
        b.* = by;
    }
}

pub fn fillXor3Noisy(allocator: std.mem.Allocator, buf: []u8) !void {
    const tb = buf.len * 8;
    const bits = try allocator.alloc(u1, tb);
    defer allocator.free(bits);
    var s: u64 = 2025;
    for (0..tb) |i| {
        if (i < 23) {
            bits[i] = @truncate(splitmix64(&s) & 1);
        } else {
            const u: f64 = @as(f64, @floatFromInt(splitmix64(&s) >> 11)) * (1.0 / 9007199254740992.0);
            const noise: u1 = if (u < 0.05) 1 else 0;
            bits[i] = bits[i - 5] ^ bits[i - 12] ^ bits[i - 23] ^ noise;
        }
    }
    for (0..buf.len) |i| {
        var by: u8 = 0;
        for (0..8) |k| by = (by << 1) | @as(u8, bits[i * 8 + k]);
        buf[i] = by;
    }
}

pub fn fillSineNoisy(buf: []u8) void {
    var rs: u64 = 444;
    for (buf, 0..) |*b, i| {
        const j: i32 = @as(i32, @intCast(splitmix64(&rs) % 7)) - 3;
        const v: i32 = @as(i32, @intFromFloat(128.0 + 100.0 * @sin(@as(f64, @floatFromInt(i)) * 0.17))) + j;
        b.* = @intCast(std.math.clamp(v, 0, 255));
    }
}

pub fn fillMultiToneNoisy(buf: []u8) void {
    var rs: u64 = 555;
    for (buf, 0..) |*b, i| {
        const fi: f64 = @floatFromInt(i);
        const j: i32 = @as(i32, @intCast(splitmix64(&rs) % 7)) - 3;
        const sig = 128.0 + 65.0 * @sin(fi * 0.17) + 45.0 * @cos(fi * 0.41) + 20.0 * @sin(fi * 0.031);
        const v: i32 = @as(i32, @intFromFloat(sig)) + j;
        b.* = @intCast(std.math.clamp(v, 0, 255));
    }
}

pub fn fillLogisticNoisy(buf: []u8) void {
    var x: f64 = 0.31415926535;
    var rs: u64 = 123;
    for (buf) |*b| {
        x = 3.99 * x * (1.0 - x);
        const j: i32 = @as(i32, @intCast(splitmix64(&rs) % 7)) - 3;
        const v: i32 = @as(i32, @intFromFloat(x * 256.0)) + j;
        b.* = @intCast(std.math.clamp(v, 0, 255));
    }
}

pub fn fillHenonNoisy(buf: []u8) void {
    var hx: f64 = 0.1;
    var hy: f64 = 0.1;
    var rs: u64 = 321;
    for (buf) |*b| {
        const nx = 1.0 - 1.4 * hx * hx + hy;
        const ny = 0.3 * hx;
        hx = nx;
        hy = ny;
        const j: i32 = @as(i32, @intCast(splitmix64(&rs) % 5)) - 2;
        const v: i32 = @as(i32, @intFromFloat((hx + 1.5) / 3.0 * 255.0)) + j;
        b.* = @intCast(std.math.clamp(v, 0, 255));
    }
}

pub fn fillTextXor13(buf: []u8) void {
    const sample = "static inline int clamp(int x,int lo,int hi){return x<lo?lo:(x>hi?hi:x);}\n";
    const key = "K9#xQ!7mZp2@L";
    for (buf, 0..) |*b, i| {
        b.* = sample[i % sample.len] ^ key[i % key.len];
    }
}

// ----------------------------------------------------------------------------
// CLI principal (Zig 0.17.1 std.process.Init + std.Io)
// ----------------------------------------------------------------------------
fn runBenchmarkCase(io: std.Io, allocator: std.mem.Allocator, writer: *std.Io.Writer, name: []const u8, data: []const u8) !void {
    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    const res = try compressRaw(allocator, data, DEFAULT_LR);
    const t1 = std.Io.Clock.Timestamp.now(io, .awake);
    defer allocator.free(res.data);

    const t2 = std.Io.Clock.Timestamp.now(io, .awake);
    const dec = try decompressRaw(allocator, res.data, data.len, DEFAULT_LR);
    const t3 = std.Io.Clock.Timestamp.now(io, .awake);
    defer allocator.free(dec);
    const ok = std.mem.eql(u8, data, dec);

    const ns_c = t0.durationTo(t1).raw.nanoseconds;
    const ns_d = t2.durationTo(t3).raw.nanoseconds;

    const pct: f64 = if (data.len > 0)
        100.0 * (@as(f64, @floatFromInt(res.data.len)) - @as(f64, @floatFromInt(data.len))) /
            @as(f64, @floatFromInt(data.len))
    else
        0.0;
    const ms_c: f64 = @as(f64, @floatFromInt(ns_c)) / 1_000_000.0;
    const ms_d: f64 = @as(f64, @floatFromInt(ns_d)) / 1_000_000.0;
    const sign: []const u8 = if (pct >= 0.0) "+" else "-";

    try writer.print(
        "{s: <18} | {d: >6} B ({s}{d: >5.1}%) | {s} | c={d: >5.0}ms d={d: >5.0}ms | O0={d: >4.1} MLP={d: >4.1} BP={d: >4.1} CM={d: >4.1} RLS={d: >4.1}\n",
        .{
            name,
            res.data.len,
            sign,
            @abs(pct),
            if (ok) "OK  " else "FAIL",
            ms_c,
            ms_d,
            res.avg_w[0] * 100.0,
            res.avg_w[1] * 100.0,
            res.avg_w[2] * 100.0,
            res.avg_w[3] * 100.0,
            res.avg_w[4] * 100.0,
        },
    );
    try writer.flush();
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const allocator = std.heap.page_allocator;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var out_buf: [8192]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(io, &out_buf);
    const stdout = &stdout_w.interface;
    const cwd = std.Io.Dir.cwd();

    if (args.len >= 4 and std.mem.eql(u8, args[1], "c")) {
        const raw = try cwd.readFileAlloc(io, args[2], allocator, .limited(64 * 1024 * 1024));
        defer allocator.free(raw);
        const base_name = std.Io.Dir.path.basename(args[2]);
        const packed_out = try packEml6(allocator, raw, base_name, DEFAULT_CHUNK_SIZE, true, DEFAULT_LR);
        defer allocator.free(packed_out);
        try cwd.writeFile(io, .{ .sub_path = args[3], .data = packed_out });
        try stdout.print("EML6 comprimido: {d} B -> {d} B (CRC32={x:0>8})\n", .{ raw.len, packed_out.len, crc32(raw) });
        try stdout.flush();
        return;
    }

    if (args.len >= 4 and std.mem.eql(u8, args[1], "d")) {
        const packed_data = try cwd.readFileAlloc(io, args[2], allocator, .limited(128 * 1024 * 1024));
        defer allocator.free(packed_data);
        const unpacked = try unpackEml6(allocator, packed_data, DEFAULT_LR);
        defer allocator.free(unpacked.data);
        defer allocator.free(unpacked.filename);
        if (!unpacked.crc_ok) return error.CrcMismatch;
        try cwd.writeFile(io, .{ .sub_path = args[3], .data = unpacked.data });
        try stdout.print("EML6 restaurado: {d} B (origen={s}, CRC32 OK)\n", .{ unpacked.data.len, unpacked.filename });
        try stdout.flush();
        return;
    }

    if (args.len >= 3 and std.mem.eql(u8, args[1], "bench")) {
        const raw = try cwd.readFileAlloc(io, args[2], allocator, .limited(64 * 1024 * 1024));
        defer allocator.free(raw);
        try runBenchmarkCase(io, allocator, stdout, args[2], raw);
        return;
    }

    const N: usize = 32768;
    const buf = try allocator.alloc(u8, N);
    defer allocator.free(buf);

    try stdout.print("=======================================================================================================\n", .{});
    try stdout.print("  ENTROPY ML v6 (Zig 0.17.1 | SIMD + PAQ O5+SSE + Hybrid-CDF SciML-RLS) | N={d} B\n", .{N});
    try stdout.print("=======================================================================================================\n", .{});
    try stdout.flush();

    fillRandom(buf, 0xA5A5A5A5A5A5A5A5);
    try runBenchmarkCase(io, allocator, stdout, "urandom (det)", buf);

    fillLcg32(buf);
    try runBenchmarkCase(io, allocator, stdout, "LCG-32 (ANSI)", buf);

    fillXorshift32(buf);
    try runBenchmarkCase(io, allocator, stdout, "xorshift32", buf);

    fillSineNoisy(buf);
    try runBenchmarkCase(io, allocator, stdout, "Sine+noise (+-3)", buf);

    fillMultiToneNoisy(buf);
    try runBenchmarkCase(io, allocator, stdout, "MultiTone (+-3)", buf);

    fillLogisticNoisy(buf);
    try runBenchmarkCase(io, allocator, stdout, "Logistic (+-3)", buf);

    fillHenonNoisy(buf);
    try runBenchmarkCase(io, allocator, stdout, "Henon2D (+-2)", buf);

    try fillXor3Noisy(allocator, buf);
    try runBenchmarkCase(io, allocator, stdout, "XOR3 + 5% noise", buf);

    fillLcg16Noisy(buf);
    try runBenchmarkCase(io, allocator, stdout, "LCG16 + 5% noise", buf);

    fillLfsr15(buf);
    try runBenchmarkCase(io, allocator, stdout, "LFSR-15 pure", buf);

    const half = try allocator.alloc(u8, N / 2);
    defer allocator.free(half);
    try fillXor3Noisy(allocator, half);
    fillRandom(buf[0 .. N / 2], 777);
    @memcpy(buf[N / 2 ..], half);
    try runBenchmarkCase(io, allocator, stdout, "Rand->XOR3", buf);

    fillTextXor13(buf);
    try runBenchmarkCase(io, allocator, stdout, "Text^key(13B)", buf);

    if (cwd.readFileAlloc(io, "zig/entropy_ml_v4.zig", allocator, .limited(2 * 1024 * 1024))) |zdata| {
        defer allocator.free(zdata);
        if (zdata.len >= N) {
            try runBenchmarkCase(io, allocator, stdout, "Zig Source (32K)", zdata[0..N]);
        }
    } else |_| {}
}

// ----------------------------------------------------------------------------
// Tests unitarios automaticos (zig test zig/entropy_ml_v6.zig -O ReleaseSafe)
// ----------------------------------------------------------------------------
fn assertRoundTrip(allocator: std.mem.Allocator, data: []const u8) !void {
    const c = try compressRaw(allocator, data, DEFAULT_LR);
    defer allocator.free(c.data);
    const d = try decompressRaw(allocator, c.data, data.len, DEFAULT_LR);
    defer allocator.free(d);
    try std.testing.expectEqualSlices(u8, data, d);
}

test "v6 round-trip bordes" {
    const allocator = std.testing.allocator;
    try assertRoundTrip(allocator, &[_]u8{});
    try assertRoundTrip(allocator, &[_]u8{0x42});
    try assertRoundTrip(allocator, &[_]u8{ 0x00, 0xFF, 0xAA, 0x55, 0x13 });

    const zeros: [1024]u8 = @splat(0x00);
    try assertRoundTrip(allocator, &zeros);

    const ones: [1024]u8 = @splat(0xFF);
    try assertRoundTrip(allocator, &ones);
}

test "v6 sin expansion excesiva en ruido y ganancia en caos/paridad" {
    const allocator = std.testing.allocator;
    var buf: [2048]u8 = undefined;

    fillRandom(&buf, 99);
    const cr = try compressRaw(allocator, &buf, DEFAULT_LR);
    defer allocator.free(cr.data);
    const dr = try decompressRaw(allocator, cr.data, buf.len, DEFAULT_LR);
    defer allocator.free(dr);
    try std.testing.expectEqualSlices(u8, &buf, dr);
    try std.testing.expect(cr.data.len <= buf.len + 16);

    fillSineNoisy(&buf);
    const cs = try compressRaw(allocator, &buf, DEFAULT_LR);
    defer allocator.free(cs.data);
    const ds = try decompressRaw(allocator, cs.data, buf.len, DEFAULT_LR);
    defer allocator.free(ds);
    try std.testing.expectEqualSlices(u8, &buf, ds);
    try std.testing.expect(cs.data.len < buf.len * 3 / 4);

    fillLogisticNoisy(&buf);
    const cl = try compressRaw(allocator, &buf, DEFAULT_LR);
    defer allocator.free(cl.data);
    const dl = try decompressRaw(allocator, cl.data, buf.len, DEFAULT_LR);
    defer allocator.free(dl);
    try std.testing.expectEqualSlices(u8, &buf, dl);
    try std.testing.expect(cl.data.len < buf.len * 3 / 4);

    try fillXor3Noisy(allocator, &buf);
    const cx = try compressRaw(allocator, &buf, DEFAULT_LR);
    defer allocator.free(cx.data);
    const dx = try decompressRaw(allocator, cx.data, buf.len, DEFAULT_LR);
    defer allocator.free(dx);
    try std.testing.expectEqualSlices(u8, &buf, dx);
    try std.testing.expect(cx.data.len < buf.len / 2);

    var buf4k: [4096]u8 = undefined;
    fillTextXor13(&buf4k);
    const ct4 = try compressRaw(allocator, &buf4k, DEFAULT_LR);
    defer allocator.free(ct4.data);
    const dt4 = try decompressRaw(allocator, ct4.data, buf4k.len, DEFAULT_LR);
    defer allocator.free(dt4);
    try std.testing.expectEqualSlices(u8, &buf4k, dt4);
    try std.testing.expect(ct4.data.len < buf4k.len / 5);
}

test "v6 contenedor EML6 chunked, auto-store y deteccion CRC32" {
    const allocator = std.testing.allocator;
    // Mezcla de ruido incompresible (bloque 1 -> stored) y datos estructurados (bloque 2 -> compressed)
    var mixed: [2048]u8 = undefined;
    fillRandom(mixed[0..1024], 1234);
    fillSineNoisy(mixed[1024..2048]);

    const packed_ok = try packEml6(allocator, &mixed, "prueba_señal.bin", 1024, true, DEFAULT_LR);
    defer allocator.free(packed_ok);

    const unpacked = try unpackEml6(allocator, packed_ok, DEFAULT_LR);
    defer allocator.free(unpacked.data);
    defer allocator.free(unpacked.filename);

    try std.testing.expect(unpacked.crc_ok);
    try std.testing.expectEqualStrings("prueba_señal.bin", unpacked.filename);
    try std.testing.expectEqualSlices(u8, &mixed, unpacked.data);
    // El bloque 1 no se expande y el bloque 2 se comprime fuertemente
    try std.testing.expect(packed_ok.len < mixed.len);

    // Corromper un byte en la cabecera CRC debe marcar crc_ok = false
    var corrupted = try allocator.dupe(u8, packed_ok);
    defer allocator.free(corrupted);
    corrupted[17] ^= 0xFF;
    const bad = try unpackEml6(allocator, corrupted, DEFAULT_LR);
    defer allocator.free(bad.data);
    defer allocator.free(bad.filename);
    try std.testing.expect(!bad.crc_ok);
}
