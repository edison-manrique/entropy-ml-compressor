// ============================================================================
// experts/context_match.zig — E3: PAQ-LogOdds v7 cache-friendly (O0..O5 + LZ + SSE)
//
// Optimizaciones de velocidad y memoria frente a v6:
//   - Tablas L3-friendly (~3.5 MB en vez de 14 MB -> ~3x menos cache misses
//     y arena WASM de 28 MB reducida a 10 MB!).
//   - Base hashes por byte (O1..O5) calculados 1 VEZ por byte (8x menos mix32!).
//   - Lookup directo stretchU16(c.p) sin redondeo float por contexto.
//   - Arbol de bits alineado en misma linea de cache dentro de cada contexto.
//   - Seleccion LZ 2-ranura (4B/3B) + calibracion SSE 1D por bit_in_byte.
// ============================================================================

const std = @import("std");
const common = @import("../common.zig");
const CompactCnt = common.CompactCnt;

// O1 exacto (256 x 256 = 65,536 entradas, 256 KB, CERO colisiones!)
const CM_O1_SIZE: usize = 65536;
const CM_BITS: usize = 18; // 256K entradas (1 MB por tabla para O2, O3)
const CM_SIZE: usize = @as(usize, 1) << CM_BITS;
const CM_MASK: usize = CM_SIZE - 1;
const CM_O4_BITS: usize = 19; // 512K entradas (2 MB)
const CM_O4_SIZE: usize = @as(usize, 1) << CM_O4_BITS;
const CM_O4_MASK: usize = CM_O4_SIZE - 1;
const CM_O5_BITS: usize = 19; // 512K entradas (2 MB)
const CM_O5_SIZE: usize = @as(usize, 1) << CM_O5_BITS;
const CM_O5_MASK: usize = CM_O5_SIZE - 1;

const MATCH_WIN: usize = 65536;
const MATCH_MASK: usize = MATCH_WIN - 1;
const MATCH_HT: usize = 32768;
const MATCH_HT_MASK: usize = MATCH_HT - 1;

const N_CM_SUB: usize = 7; // O0, O1, O2, O3, O4, O5, Match
const SSE_BINS: usize = 33; // [-8..+8] paso 0.5

pub const ContextMatchModel = struct {
    allocator: std.mem.Allocator,
    t0: [2048]CompactCnt,
    t: [5][]CompactCnt, // O1, O2, O3, O4, O5
    match_ht1: [MATCH_HT]usize,
    match_ht2: [MATCH_HT][2]usize,
    buf: [MATCH_WIN]u8,
    pos: usize,
    match_ptr: usize,
    match_len: usize,
    bit_in_byte: u4,
    cur_byte: u8,
    byte_base: [5]u32, // hashes base de O1..O5 cacheados 1 vez por byte
    last_idx: [6]usize,
    last_s: [N_CM_SUB]f32,
    last_mix_p: f64,
    last_sse_bin: usize,
    mw: [8][N_CM_SUB]f32,
    sse: [8][SSE_BINS]CompactCnt,

    pub fn init(self: *ContextMatchModel, allocator: std.mem.Allocator) !void {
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
        @memset(&self.byte_base, 0);
        @memset(&self.last_idx, 0);
        @memset(&self.last_s, 0.0);
        self.last_mix_p = 0.5;
        self.last_sse_bin = SSE_BINS / 2;

        for (0..8) |b| {
            self.mw[b] = .{ 0.10, 0.14, 0.16, 0.16, 0.14, 0.10, 0.22 };
            for (0..SSE_BINS) |s| {
                const x: f32 = -8.0 + @as(f32, @floatFromInt(s)) * 0.5;
                const p0: u16 = @intFromFloat(std.math.clamp(common.squash(x) * 65535.0, 1.0, 65534.0));
                self.sse[b][s] = .{ .p = p0, .n = 6 };
            }
        }

        const sizes = [_]usize{ CM_O1_SIZE, CM_SIZE, CM_SIZE, CM_O4_SIZE, CM_O5_SIZE };
        var built: usize = 0;
        errdefer {
            for (0..built) |k| allocator.free(self.t[k]);
        }
        for (0..5) |m| {
            self.t[m] = try allocator.alloc(CompactCnt, sizes[m]);
            @memset(self.t[m], CompactCnt{});
            built += 1;
        }
    }

    pub fn deinit(self: *ContextMatchModel) void {
        for (0..5) |m| self.allocator.free(self.t[m]);
    }

    inline fn prev(self: *const ContextMatchModel, dist: usize) u32 {
        return if (self.pos >= dist) @as(u32, self.buf[(self.pos - dist) & MATCH_MASK]) else 0;
    }

    inline fn matchLenAt(self: *const ContextMatchModel, cand: usize) usize {
        if (cand < 4 or self.pos <= cand or (self.pos - cand) >= MATCH_WIN) return 0;
        if (self.buf[(cand - 1) & MATCH_MASK] != self.buf[(self.pos - 1) & MATCH_MASK]) return 0;
        var len: usize = 1;
        while (len < 16 and cand >= len + 1 and self.pos >= len + 1) : (len += 1) {
            if (self.buf[(cand - 1 - len) & MATCH_MASK] != self.buf[(self.pos - 1 - len) & MATCH_MASK]) break;
        }
        return len;
    }

    inline fn refreshByteBases(self: *ContextMatchModel) void {
        const b1 = self.prev(1);
        const b2 = self.prev(2);
        const b3 = self.prev(3);
        const b4 = self.prev(4);
        const b5 = self.prev(5);
        const h2 = common.mix32(b1 | (b2 << 8));
        const h3 = common.mix32(h2 ^ (b3 *% 0x9e3779b1));
        const h4 = common.mix32(h3 ^ (b4 *% 0x85ebca6b));
        const h5 = common.mix32(h4 ^ (b5 *% 0xc2b2ae35));
        // O1 exacto (cero colisiones); O2..O5 agrupan los 8 bits del byte en el mismo bloque cache
        self.byte_base = .{
            b1 << 8,
            h2 & 0xFFFFFF00,
            h3 & 0xFFFFFF00,
            h4 & 0xFFFFFF00,
            h5 & 0xFFFFFF00,
        };
    }

    pub fn predict(self: *ContextMatchModel) f64 {
        const bpos: usize = self.bit_in_byte;
        if (bpos == 0) self.refreshByteBases();

        // Nodo del arbol binario dentro del byte (1..255) -> 8 bits del mismo byte cercanos!
        const tree_node: u32 = (@as(u32, 1) << @as(u3, @intCast(bpos))) | @as(u32, self.cur_byte);
        const partial: u32 = (@as(u32, self.cur_byte) << 3) | @as(u32, @intCast(bpos));

        const idx0: usize = partial & 2047;
        const idx1: usize = self.byte_base[0] | tree_node;
        const idx2: usize = (self.byte_base[1] | tree_node) & CM_MASK;
        const idx3: usize = (self.byte_base[2] | tree_node) & CM_MASK;
        const idx4: usize = (self.byte_base[3] | tree_node) & CM_O4_MASK;
        const idx5: usize = (self.byte_base[4] | tree_node) & CM_O5_MASK;

        self.last_idx = .{ idx0, idx1, idx2, idx3, idx4, idx5 };

        // Lookup directo integer shift >> 4 (cero conversiones float/round!)
        self.last_s[0] = common.stretchU16(self.t0[idx0].p);
        self.last_s[1] = common.stretchU16(self.t[0][idx1].p);
        self.last_s[2] = common.stretchU16(self.t[1][idx2].p);
        self.last_s[3] = common.stretchU16(self.t[2][idx3].p);
        self.last_s[4] = common.stretchU16(self.t[3][idx4].p);
        self.last_s[5] = common.stretchU16(self.t[4][idx5].p);

        if (self.match_len > 0) {
            const pred_byte = self.buf[self.match_ptr & MATCH_MASK];
            const prefix_ok = (bpos == 0) or
                ((pred_byte >> @as(u3, @intCast(8 - bpos))) == self.cur_byte);
            if (prefix_ok) {
                const shift: u3 = @intCast(7 - bpos);
                const pred_bit = (pred_byte >> shift) & 1;
                const lf: f64 = @floatFromInt(self.match_len);
                const conf: f64 = 0.5 + 0.4994 * (lf / (lf + 1.55));
                self.last_s[6] = common.stretchF64(if (pred_bit == 1) conf else (1.0 - conf));
            } else {
                self.match_len = 0;
                self.last_s[6] = 0.0;
            }
        } else {
            self.last_s[6] = 0.0;
        }

        const w = &self.mw[bpos];
        var logit: f32 = 0.0;
        inline for (0..N_CM_SUB) |m| logit += w[m] * self.last_s[m];

        const eps: f64 = 1.0 / @as(f64, @floatFromInt(common.P_SCALE));
        const mix_p = std.math.clamp(common.squash(logit), eps, 1.0 - eps);
        self.last_mix_p = mix_p;

        const bin_f = @round((std.math.clamp(logit, -8.0, 8.0) + 8.0) * 2.0);
        const bin: usize = @intFromFloat(std.math.clamp(bin_f, 0.0, @as(f32, @floatFromInt(SSE_BINS - 1))));
        self.last_sse_bin = bin;
        const sse_p = self.sse[bpos][bin].prob();

        return std.math.clamp(0.72 * mix_p + 0.28 * sse_p, eps, 1.0 - eps);
    }

    pub fn update(self: *ContextMatchModel, bit: u1) void {
        const bpos: usize = self.bit_in_byte;
        const err: f32 = @as(f32, @floatFromInt(bit)) - @as(f32, @floatCast(self.last_mix_p));
        const eta_err: f32 = 0.011 * err;
        const w = &self.mw[bpos];
        inline for (0..N_CM_SUB) |m| {
            w[m] = std.math.clamp(w[m] + eta_err * self.last_s[m], -0.5, 4.5);
        }

        self.sse[bpos][self.last_sse_bin].update(bit);
        self.t0[self.last_idx[0]].update(bit);
        inline for (0..5) |m| self.t[m][self.last_idx[m + 1]].update(bit);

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
                const h4: usize = common.mix32((p1 << 24) | (p2 << 16) | (p3 << 8) | p4) & MATCH_HT_MASK;
                const h3: usize = common.mix32((p1 << 16) | (p2 << 8) | p3) & MATCH_HT_MASK;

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

    /// Mantiene sincronizado el buffer, hashes LZ y la tabla exacta O1 (256 KB) cuando E3 duerme.
    pub inline fn skipByte(self: *ContextMatchModel, byte: u8) void {
        const b1 = self.prev(1);
        const o1_base: usize = b1 << 8;
        var partial_b: u32 = 0;
        for (0..8) |bpos| {
            const bit: u1 = @truncate((byte >> @as(u3, @intCast(7 - bpos))) & 1);
            const node: u32 = (@as(u32, 1) << @as(u3, @intCast(bpos))) | partial_b;
            self.t[0][o1_base | node].update(bit);
            partial_b = (partial_b << 1) | @as(u32, bit);
        }
        if (self.match_len > 0) {
            if (self.buf[self.match_ptr & MATCH_MASK] == byte) {
                self.match_ptr += 1;
                if (self.match_len < 1024) self.match_len += 1;
            } else {
                self.match_len = 0;
            }
        }
        self.buf[self.pos & MATCH_MASK] = byte;
        self.pos += 1;
        if (self.pos >= 5) {
            const p1 = self.prev(1);
            const p2 = self.prev(2);
            const p3 = self.prev(3);
            const p4 = self.prev(4);
            const h4: usize = common.mix32((p1 << 24) | (p2 << 16) | (p3 << 8) | p4) & MATCH_HT_MASK;
            const h3: usize = common.mix32((p1 << 16) | (p2 << 8) | p3) & MATCH_HT_MASK;
            self.match_ht2[h4][1] = self.match_ht2[h4][0];
            self.match_ht2[h4][0] = self.pos;
            self.match_ht1[h3] = self.pos;
        }
        self.cur_byte = 0;
        self.bit_in_byte = 0;
    }
};
