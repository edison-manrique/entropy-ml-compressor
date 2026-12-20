// ============================================================================
// common.zig — Constantes, tablas LUT deterministas y utilidades de Entropy ML
// Target: Zig 0.17.1 (nativo x86_64 + wasm32-freestanding)
// ============================================================================

const std = @import("std");

pub const P_SCALE: usize = 4096;
pub const N_EXP: usize = 5;
pub const TRACE_POINTS: usize = 64;
pub const DEFAULT_LR: f32 = 0.011;

pub const F32x8 = @Vector(8, f32);
pub const F64x4 = @Vector(4, f64);

const SQUASH_LUT_SIZE: usize = 2048; // cubre [-12.0, +12.0]
const INV_LAPLACE_MAX: usize = 2048;

const MathLut = struct {
    stretch_tbl: [P_SCALE]f32,
    squash_tbl: [SQUASH_LUT_SIZE + 1]f32,
    inv_cnt_q16: [260]u32, // round(65536 / (n + 2))
    inv_laplace_f32: [INV_LAPLACE_MAX + 4]f32,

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
            tbl.inv_laplace_f32[k] = if (k == 0) 1.0 else @floatCast(1.0 / @as(f64, @floatFromInt(k)));
        }
        return tbl;
    }
};

pub const LUT = MathLut.init();

/// Acceso directo O(1) sin conversiones flotantes ni redondeo desde u16 (0..65535).
pub inline fn stretchU16(p16: u16) f32 {
    return LUT.stretch_tbl[p16 >> 4];
}

pub inline fn stretchF64(p: f64) f32 {
    const idx_f = @round(p * @as(f64, @floatFromInt(P_SCALE - 1)));
    const idx: usize = @intFromFloat(std.math.clamp(idx_f, 0.0, @as(f64, @floatFromInt(P_SCALE - 1))));
    return LUT.stretch_tbl[idx];
}

pub inline fn squash(x: f32) f64 {
    const clamped = std.math.clamp(x, -12.0, 12.0);
    const pos = (clamped + 12.0) * (@as(f32, @floatFromInt(SQUASH_LUT_SIZE)) / 24.0);
    const i: usize = @intFromFloat(pos);
    const frac = pos - @as(f32, @floatFromInt(i));
    if (i >= SQUASH_LUT_SIZE) return @floatCast(LUT.squash_tbl[SQUASH_LUT_SIZE]);
    const a = LUT.squash_tbl[i];
    const b = LUT.squash_tbl[i + 1];
    return @floatCast(a + (b - a) * frac);
}

pub inline fn fastSigmoid(x: f32) f32 {
    const clamped = std.math.clamp(x, -12.0, 12.0);
    const pos = (clamped + 12.0) * (@as(f32, @floatFromInt(SQUASH_LUT_SIZE)) / 24.0);
    const i: usize = @intFromFloat(pos);
    return LUT.squash_tbl[if (i >= SQUASH_LUT_SIZE) SQUASH_LUT_SIZE else i];
}

/// Exponencial determinista para x <= 0 (paridad exacta x86_64 <-> wasm32).
pub inline fn fastExpNeg(x_in: f64) f64 {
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

pub inline fn fastTanhVec(v: F32x8) F32x8 {
    const lo: F32x8 = @splat(-3.5);
    const hi: F32x8 = @splat(3.5);
    const c27: F32x8 = @splat(27.0);
    const c9: F32x8 = @splat(9.0);
    const xc = @max(lo, @min(hi, v));
    const x2 = xc * xc;
    return @max(@as(F32x8, @splat(-1.0)), @min(@as(F32x8, @splat(1.0)), (xc * (c27 + x2)) / (c27 + c9 * x2)));
}

pub inline fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9E3779B97F4A7C15;
    var z: u64 = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

pub inline fn detUniform(state: *u64, lo: f32, hi: f32) f32 {
    const u: f64 = @as(f64, @floatFromInt(splitmix64(state) >> 11)) * (1.0 / 9007199254740992.0);
    return @floatCast(@as(f64, lo) + (@as(f64, hi) - @as(f64, lo)) * u);
}

pub inline fn mix32(x: u32) u32 {
    var h = x;
    h ^= h >> 16;
    h *%= 0x7feb352d;
    h ^= h >> 15;
    h *%= 0x846ca68b;
    h ^= h >> 16;
    return h;
}

pub inline fn clampP12(p: f64) u16 {
    const scaled = @round(p * @as(f64, @floatFromInt(P_SCALE)));
    const clamped = std.math.clamp(scaled, 1.0, @as(f64, @floatFromInt(P_SCALE - 1)));
    return @intFromFloat(clamped);
}

pub fn crc32(data: []const u8) u32 {
    return std.hash.Crc32.hash(data);
}

// ----------------------------------------------------------------------------
// Contadores adaptativos (sin divisiones en ruta caliente)
// ----------------------------------------------------------------------------
pub const LaplaceCnt = struct {
    c0: u32 = 0,
    c1: u32 = 0,

    pub inline fn probF32(self: *const LaplaceCnt) f32 {
        const den = self.c0 + self.c1 + 2;
        if (den < LUT.inv_laplace_f32.len) {
            return @as(f32, @floatFromInt(self.c1 + 1)) * LUT.inv_laplace_f32[den];
        }
        return @as(f32, @floatFromInt(self.c1 + 1)) / @as(f32, @floatFromInt(den));
    }

    pub inline fn prob(self: *const LaplaceCnt) f64 {
        return @floatCast(self.probF32());
    }

    pub inline fn update(self: *LaplaceCnt, bit: u1) void {
        if (bit == 1) self.c1 += 1 else self.c0 += 1;
        if (self.c0 + self.c1 > 2000) {
            self.c0 >>= 1;
            self.c1 >>= 1;
        }
    }
};

pub const CompactCnt = struct {
    p: u16 = 32768,
    n: u16 = 0,

    pub inline fn prob(self: *const CompactCnt) f64 {
        const raw: f64 = @as(f64, @floatFromInt(self.p)) * (1.0 / 65536.0);
        const eps: f64 = 1.0 / @as(f64, @floatFromInt(P_SCALE));
        return std.math.clamp(raw, eps, 1.0 - eps);
    }

    pub inline fn update(self: *CompactCnt, bit: u1) void {
        if (self.n < 256) self.n += 1;
        const target: i32 = if (bit == 1) 65535 else 0;
        const cur: i32 = @intCast(self.p);
        const diff: i32 = target - cur;
        const inv: i64 = @intCast(LUT.inv_cnt_q16[self.n]);
        const step: i32 = @intCast((@as(i64, diff) * inv) >> 16);
        self.p = @intCast(std.math.clamp(cur + step, 0, 65535));
    }
};
