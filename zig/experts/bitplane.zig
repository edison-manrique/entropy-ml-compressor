// ============================================================================
// experts/bitplane.zig — E2: Predictor multiescala por plano de bits (f32 fast)
// Lags diadicos 2^0 .. 2^14 con pesos Hedge y cache de puntero al contador.
// ============================================================================

const std = @import("std");
const common = @import("../common.zig");
const LaplaceCnt = common.LaplaceCnt;

const MAX_BP_LAG: usize = 16384;
const BP_MASK: usize = MAX_BP_LAG - 1;
const N_LAGS: usize = 15; // 2^0 .. 2^14

pub const BitPlaneModel = struct {
    ring: [MAX_BP_LAG]u8,
    pos: usize,
    bit_in_byte: u4,
    cur_byte: u8,
    cnt: [8][N_LAGS][2]LaplaceCnt,
    w: [8][N_LAGS]f32,
    last_p: [N_LAGS]f32,
    last_cnt: [N_LAGS]?*LaplaceCnt,

    pub fn init(self: *BitPlaneModel) void {
        self.* = std.mem.zeroes(BitPlaneModel);
        const init_w: f32 = 1.0 / @as(f32, @floatFromInt(N_LAGS));
        for (0..8) |b| {
            for (0..N_LAGS) |k| self.w[b][k] = init_w;
        }
    }

    pub fn predict(self: *BitPlaneModel) f64 {
        const bpos: usize = self.bit_in_byte;
        const shift: u3 = @intCast(7 - bpos);
        const pos = self.pos;
        const weights = &self.w[bpos];
        var mix: f32 = 0.0;
        var wsum: f32 = 0.0;

        for (0..N_LAGS) |k| {
            const lag: usize = @as(usize, 1) << @as(u5, @intCast(k));
            if (pos >= lag) {
                const ref: u1 = @truncate((self.ring[(pos - lag) & BP_MASK] >> shift) & 1);
                const c = &self.cnt[bpos][k][ref];
                const p = c.probF32();
                self.last_p[k] = p;
                self.last_cnt[k] = c;
                mix += weights[k] * p;
            } else {
                self.last_p[k] = 0.5;
                self.last_cnt[k] = null;
                mix += weights[k] * 0.5;
            }
            wsum += weights[k];
        }
        return if (wsum > 0.0) @floatCast(mix / wsum) else 0.5;
    }

    pub fn update(self: *BitPlaneModel, bit: u1) void {
        const bpos: usize = self.bit_in_byte;
        const sw: f32 = 0.0005;
        const inv_lags: f32 = 1.0 / @as(f32, @floatFromInt(N_LAGS));
        const weights = &self.w[bpos];
        var wsum: f32 = 0.0;

        for (0..N_LAGS) |k| {
            const lk = if (bit == 1) self.last_p[k] else (1.0 - self.last_p[k]);
            const nw = weights[k] * (if (lk > 1e-7) lk else 1e-7);
            weights[k] = nw;
            wsum += nw;
            if (self.last_cnt[k]) |c| c.update(bit);
        }
        if (wsum > 0.0) {
            const inv_ws = (1.0 - sw) / wsum;
            const sw_term = sw * inv_lags;
            for (0..N_LAGS) |k| {
                weights[k] = weights[k] * inv_ws + sw_term;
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

    /// Mantiene sincronizado el buffer circular cuando E2 esta dormido en un byte.
    pub inline fn skipByte(self: *BitPlaneModel, byte: u8) void {
        self.ring[self.pos & BP_MASK] = byte;
        self.pos += 1;
        self.cur_byte = 0;
        self.bit_in_byte = 0;
    }
};
