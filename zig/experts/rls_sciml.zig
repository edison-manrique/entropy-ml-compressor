// ============================================================================
// experts/rls_sciml.zig — E4: SciML-AR / SINDy RLS Cuadratico 10D (F64x4 SIMD)
//   + CDF Hibrida Laplace / Logistica / Uniforme impulsada por curtosis
//
// Optimizaciones frente a v6:
//   - Precalcula inv_b_scale y inv_uni_span en beginByte() (cero divisiones/bit).
//   - Rama rapida en hybridCdf(): omite c_lap cuando gauss_mix >= 0.999 y
//     omite c_log/c_uni cuando gauss_mix <= 0.001 (~2x menos fastExpNeg/bit).
//   - Totalmente determinista x86_64 <-> wasm32 via common.fastExpNeg.
// ============================================================================

const std = @import("std");
const common = @import("../common.zig");
const F64x4 = common.F64x4;

const RLS_DIM: usize = 10; // [1, x1, x2, x3, x4, x5, x6, x1^2, x2^2, x1*x2]
const RLS_DIM_PAD: usize = 12; // 3 x F64x4
const RLS_VEC_CHUNKS: usize = RLS_DIM_PAD / 4; // 3

const INV_SQRT2: f64 = 0.7071067811865476;
const LOGISTIC_SCALE: f64 = 1.282549830161864;
const UNI_SPAN_FACTOR: f64 = 4.898979485566356; // 2 * sqrt(6)
const INV_255: f64 = 1.0 / 255.0;

pub const RlsSciMLModel = struct {
    w: [RLS_DIM_PAD]f64,
    p_mat: [RLS_DIM][RLS_VEC_CHUNKS]F64x4,
    phi: [RLS_DIM_PAD]f64,
    ring: [8]f64,
    bytes_seen: usize,
    var_ema: f64,
    abs_ema: f64,
    var_base: f64,
    var_slope: f64,
    last_df2: f64,
    mu: f64,
    inv_b_scale: f64,
    inv_uni_span: f64,
    gauss_mix: f64, // 0 = Laplace puro, 1 = Platicurtica (Logistica/Uniforme)
    bit_in_byte: u4,
    lo: f64,
    hi: f64,
    c_lo: f64,
    c_hi: f64,
    c_mid: f64,
    cur_byte: u8,

    pub fn init(self: *RlsSciMLModel) void {
        self.* = std.mem.zeroes(RlsSciMLModel);
        self.resetCov();
        self.var_ema = 0.06 * 0.06;
        self.abs_ema = 0.048;
        self.var_base = 0.02 * 0.02;
        self.var_slope = 0.0;
        self.last_df2 = 0.0;
        self.mu = 0.5;
        const b0: f64 = 0.04;
        self.inv_b_scale = 1.0 / b0;
        self.inv_uni_span = 1.0 / (b0 * UNI_SPAN_FACTOR);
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

    inline fn laplaceCdf(z: f64) f64 {
        return if (z < 0.0)
            0.5 * common.fastExpNeg(z)
        else
            1.0 - 0.5 * common.fastExpNeg(-z);
    }

    inline fn platyCdf(self: *const RlsSciMLModel, diff: f64, z: f64) f64 {
        const zl = z * LOGISTIC_SCALE;
        const c_log = if (zl < 0.0) blk: {
            const e = common.fastExpNeg(zl);
            break :blk e / (1.0 + e);
        } else blk: {
            const e = common.fastExpNeg(-zl);
            break :blk 1.0 / (1.0 + e);
        };
        const c_uni = std.math.clamp(0.5 + diff * self.inv_uni_span, 0.0, 1.0);
        return 0.55 * c_log + 0.45 * c_uni;
    }

    inline fn hybridCdf(self: *const RlsSciMLModel, v: f64) f64 {
        const diff = v - self.mu;
        const z = diff * self.inv_b_scale;
        const gm = self.gauss_mix;
        if (gm >= 0.999) return self.platyCdf(diff, z);
        if (gm <= 0.001) return laplaceCdf(z);
        return (1.0 - gm) * laplaceCdf(z) + gm * self.platyCdf(diff, z);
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
        const b_scale = sigma * INV_SQRT2;
        self.inv_b_scale = 1.0 / b_scale;
        self.inv_uni_span = 1.0 / (b_scale * UNI_SPAN_FACTOR);

        // Ratio E[|e|]/sigma: Laplace=0.707, Gauss=0.798, Uniforme=0.866
        const shape_r = self.abs_ema / sigma;
        self.gauss_mix = std.math.clamp((shape_r - 0.68) / 0.14, 0.0, 1.0);

        self.lo = 0.0;
        self.hi = 256.0;
        self.c_lo = self.hybridCdf(-0.5 * INV_255);
        self.c_hi = self.hybridCdf(255.5 * INV_255);
    }

    pub fn predict(self: *RlsSciMLModel) f64 {
        if (self.bit_in_byte == 0) self.beginByte();
        const mid = 0.5 * (self.lo + self.hi);
        const c_mid = self.hybridCdf((mid - 0.5) * INV_255);
        self.c_mid = c_mid;
        const denom = self.c_hi - self.c_lo;
        const eps: f64 = 1.0 / @as(f64, @floatFromInt(common.P_SCALE));
        const p1 = if (denom > 1e-12) (self.c_hi - c_mid) / denom else 0.5;
        return std.math.clamp(p1, eps, 1.0 - eps);
    }

    pub fn update(self: *RlsSciMLModel, bit: u1) void {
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
            const y: f64 = @as(f64, @floatFromInt(self.cur_byte)) * INV_255;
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
                    for (0..RLS_DIM) |i| {
                        const ki_v: F64x4 = @splat(k[i]);
                        self.p_mat[i][0] = (self.p_mat[i][0] - ki_v * pf0) * il_v;
                        self.p_mat[i][1] = (self.p_mat[i][1] - ki_v * pf1) * il_v;
                        self.p_mat[i][2] = (self.p_mat[i][2] - ki_v * pf2) * il_v;
                        const row_arr: [4]f64 = self.p_mat[i][i / 4];
                        const diag = row_arr[i % 4];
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

    /// Mantiene sincronizado el anillo de retardos cuando E4 esta dormido en un byte.
    pub inline fn skipByte(self: *RlsSciMLModel, byte: u8) void {
        self.ring[self.bytes_seen & 7] = @as(f64, @floatFromInt(byte)) * INV_255;
        self.bytes_seen += 1;
        self.cur_byte = 0;
        self.bit_in_byte = 0;
    }
};
