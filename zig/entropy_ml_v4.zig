// ============================================================================
// entropy_ml_v4.zig — Compresor ML Universal Sin Perdida (Mixture of Experts)
//
// Target: Zig 0.13.x / 0.14.x (sin dependencias externas)
//
// Arquitectura (0 bytes de pesos/cabecera del modelo):
//   E0 — Orden-0 Laplace          : ancla segura contra sobreajuste en ruido real.
//   E1 — MLP Online (45->24->1)   : tanh + Adam; caza paridad no lineal (XOR3) y LFSR.
//   E2 — BitPlane Multiescala     : lags diadicos 2^0..2^14; caza LCG-16 y ciclos 2^k.
//   E3 — Context/Match (O1-O3+LZ) : texto, codigo, claves repetidas y caos cuantizado.
//   E4 — SciML-AR/SINDy (RLS)     : regresion cuadratica 10D [1,x1..x6,x1^2,x2^2,x1*x2]
//                                   + CDF de Laplace condicional bit a bit (senoides,
//                                   multitono, sensores, caos 2D como Henon/Logistico).
//   Meta-Gating Bayesiano (Hedge con switching): asigna peso en tiempo real al
//   experto con menor log-loss acumulada.
//
// Uso:
//   zig test entropy_ml_v4.zig
//   zig run -O ReleaseFast entropy_ml_v4.zig                        (bateria hostil)
//   zig run -O ReleaseFast entropy_ml_v4.zig -- bench archivo.bin   (probar archivo)
//   zig run -O ReleaseFast entropy_ml_v4.zig -- c entrada salida    (comprimir)
//   zig run -O ReleaseFast entropy_ml_v4.zig -- d salida restaurado (descomprimir)
//
// ============================================================================
// GUIA PARA OTRA IA (objetivos reales para mejorar sin trampa):
//   1. Mantener SIEMPRE exactitud lossless (zig test + bateria hostil completa).
//   2. En E3 (ContextMatchModel), cambiar mezcla lineal por mezcla LOG-ODDS
//      (stretch/squash tipo PAQ) y probar anadir Orden-4 para mejorar codigo C
//      y texto XOR(13B) frente a zlib/lzma.
//   3. Reducir el peaje de conmutacion en Rand->XOR3 ajustando sw/priors.
//   4. Optimizar velocidad (hoy MLP es el cuello de botella): probar SIMD
//      @Vector(8, f32) en NeuralModel.predict/update y en RlsSciMLModel.
//   5. Sustituir tanh/exp por punto fijo si se requiere determinismo cruzado
//      estricto entre distintas arquitecturas CPU/compiladores.
//   6. Verificar regresiones en /dev/urandom, LCG-32 y xorshift32 (NO deben
//      expandirse mas de +0.05%).
// ============================================================================

const std = @import("std");

const P_SCALE: usize = 4096;
const BIT_WIN: usize = 32;
const BYTE_WIN: usize = 4;
const N_IN: usize = BIT_WIN + BYTE_WIN + 8 + 1; // 45
const N_HID: usize = 24;
const N_EXP: usize = 5;

const MAX_BP_LAG: usize = 16384;
const BP_MASK: usize = MAX_BP_LAG - 1;
const N_LAGS: usize = 15; // 2^0 .. 2^14

const CM_BITS: usize = 19;
const CM_SIZE: usize = @as(usize, 1) << CM_BITS;
const CM_MASK: usize = CM_SIZE - 1;
const MATCH_WIN: usize = 65536;
const MATCH_MASK: usize = MATCH_WIN - 1;
const MATCH_HT: usize = 65536;
const MATCH_HT_MASK: usize = MATCH_HT - 1;

const RLS_DIM: usize = 10; // [1, x1, x2, x3, x4, x5, x6, x1^2, x2^2, x1*x2]

const MAGIC = "EML4";
const DEFAULT_LR: f32 = 0.008;

// ----------------------------------------------------------------------------
// Utilidades deterministas
// ----------------------------------------------------------------------------
inline fn splitmix64(state: *u64) u64 {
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

// ----------------------------------------------------------------------------
// Contadores adaptativos
// ----------------------------------------------------------------------------
const LaplaceCnt = struct {
    c0: u32 = 0,
    c1: u32 = 0,

    inline fn prob(self: *const LaplaceCnt) f64 {
        return @as(f64, @floatFromInt(self.c1 + 1)) /
            @as(f64, @floatFromInt(self.c0 + self.c1 + 2));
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
        const raw: f64 = @as(f64, @floatFromInt(self.p)) / 65536.0;
        const eps: f64 = 1.0 / @as(f64, @floatFromInt(P_SCALE));
        return std.math.clamp(raw, eps, 1.0 - eps);
    }

    inline fn update(self: *CompactCnt, bit: u1) void {
        if (self.n < 256) self.n += 1;
        const target: i32 = if (bit == 1) 65535 else 0;
        const cur: i32 = @intCast(self.p);
        const step: i32 = @divTrunc(target - cur, @as(i32, self.n) + 2);
        self.p = @intCast(std.math.clamp(cur + step, 0, 65535));
    }
};

// ----------------------------------------------------------------------------
// E1: MLP online (45 -> 24 -> 1, tanh + Adam)
// ----------------------------------------------------------------------------
const NeuralModel = struct {
    w1: [N_HID][N_IN]f32,
    b1: [N_HID]f32,
    w2: [N_HID]f32,
    b2: f32,

    mw1: [N_HID][N_IN]f32,
    vw1: [N_HID][N_IN]f32,
    mb1: [N_HID]f32,
    vb1: [N_HID]f32,
    mw2: [N_HID]f32,
    vw2: [N_HID]f32,
    mb2: f32,
    vb2: f32,

    beta1_pow: f32,
    beta2_pow: f32,

    x: [N_IN]f32,
    h: [N_HID]f32,
    p_prob: f32,

    bit_hist: u64,
    byte_hist: [8]u8,
    byte_pos: u32,
    bit_in_byte: u4, // 0..7
    cur_byte: u8,

    fn init(self: *NeuralModel) void {
        self.* = std.mem.zeroes(NeuralModel);
        var seed: u64 = 0xC0FFEE1234567890;
        const s1: f32 = @sqrt(1.0 / @as(f32, @floatFromInt(N_IN)));
        const s2: f32 = @sqrt(1.0 / @as(f32, @floatFromInt(N_HID)));
        for (0..N_HID) |j| {
            for (0..N_IN) |i| {
                self.w1[j][i] = detUniform(&seed, -s1, s1);
            }
            self.w2[j] = detUniform(&seed, -s2, s2);
        }
        self.beta1_pow = 1.0;
        self.beta2_pow = 1.0;
    }

    inline fn prevByte(self: *const NeuralModel, dist: u32) u8 {
        return self.byte_hist[(self.byte_pos -% dist) & 7];
    }

    fn predict(self: *NeuralModel) f64 {
        var idx: usize = 0;
        for (0..BIT_WIN) |i| {
            const bit = (self.bit_hist >> @as(u6, @intCast(i))) & 1;
            self.x[idx] = if (bit == 1) 1.0 else -1.0;
            idx += 1;
        }
        for (1..BYTE_WIN + 1) |d| {
            self.x[idx] = (@as(f32, @floatFromInt(self.prevByte(@intCast(d)))) / 127.5) - 1.0;
            idx += 1;
        }
        for (0..8) |b| {
            self.x[idx] = if (b == self.bit_in_byte) 1.0 else 0.0;
            idx += 1;
        }
        const shifted: u32 = @as(u32, self.cur_byte) << @as(u5, @intCast(8 - self.bit_in_byte));
        self.x[idx] = (@as(f32, @floatFromInt(shifted)) / 127.5) - 1.0;

        var logit: f32 = self.b2;
        for (0..N_HID) |j| {
            var acc: f32 = self.b1[j];
            for (0..N_IN) |i| {
                acc += self.w1[j][i] * self.x[i];
            }
            const hj = std.math.tanh(acc);
            self.h[j] = hj;
            logit += self.w2[j] * hj;
        }
        logit = std.math.clamp(logit, -10.0, 10.0);
        const eps: f32 = 1.0 / @as(f32, @floatFromInt(P_SCALE));
        const p = std.math.clamp(1.0 / (1.0 + @exp(-logit)), eps, 1.0 - eps);
        self.p_prob = p;
        return @floatCast(p);
    }

    inline fn adamStep(w: *f32, m: *f32, v: *f32, g: f32, lr: f32, ib1: f32, ib2: f32, wd: f32) void {
        const b1: f32 = 0.9;
        const b2: f32 = 0.999;
        const gw = g + wd * w.*;
        m.* = b1 * m.* + (1.0 - b1) * gw;
        v.* = b2 * v.* + (1.0 - b2) * gw * gw;
        w.* -= lr * (m.* * ib1) / (@sqrt(v.* * ib2) + 1e-6);
    }

    fn update(self: *NeuralModel, bit: u1, lr: f32) void {
        const dz: f32 = self.p_prob - @as(f32, @floatFromInt(bit));
        const wd: f32 = 1e-4;
        self.beta1_pow *= 0.9;
        self.beta2_pow *= 0.999;
        const ib1: f32 = 1.0 / (1.0 - self.beta1_pow);
        const ib2: f32 = 1.0 / (1.0 - self.beta2_pow);

        var w2_old: [N_HID]f32 = undefined;
        for (0..N_HID) |j| w2_old[j] = self.w2[j];

        for (0..N_HID) |j| {
            adamStep(&self.w2[j], &self.mw2[j], &self.vw2[j], dz * self.h[j], lr, ib1, ib2, wd);
        }
        adamStep(&self.b2, &self.mb2, &self.vb2, dz, lr, ib1, ib2, 0.0);

        for (0..N_HID) |j| {
            const hj = self.h[j];
            const dh = dz * w2_old[j] * (1.0 - hj * hj);
            if (@abs(dh) > 1e-7) {
                for (0..N_IN) |i| {
                    const xi = self.x[i];
                    if (xi != 0.0) {
                        adamStep(&self.w1[j][i], &self.mw1[j][i], &self.vw1[j][i], dh * xi, lr, ib1, ib2, wd);
                    }
                }
                adamStep(&self.b1[j], &self.mb1[j], &self.vb1[j], dh, lr, ib1, ib2, 0.0);
            }
        }

        self.bit_hist = (self.bit_hist << 1) | @as(u64, bit);
        self.cur_byte = (self.cur_byte << 1) | @as(u8, bit);
        self.bit_in_byte += 1;
        if (self.bit_in_byte == 8) {
            self.byte_hist[self.byte_pos & 7] = self.cur_byte;
            self.byte_pos +%= 1;
            self.cur_byte = 0;
            self.bit_in_byte = 0;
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
            for (0..N_LAGS) |k| {
                self.w[bpos][k] = (1.0 - sw) * (self.w[bpos][k] / wsum) + sw * inv_lags;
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
// E3: Context/Match (O1, O2, O3 + LZ-Match a nivel de bit)
// ----------------------------------------------------------------------------
const N_CM_SUB: usize = 4;

const ContextMatchModel = struct {
    allocator: std.mem.Allocator,
    t: [3][]CompactCnt,
    match_ht: [MATCH_HT]usize,
    buf: [MATCH_WIN]u8,
    pos: usize,
    match_ptr: usize,
    match_len: usize,
    bit_in_byte: u4,
    cur_byte: u8,
    last_idx: [3]usize,
    last_p: [N_CM_SUB]f64,
    sub_w: [N_CM_SUB]f64,

    fn init(self: *ContextMatchModel, allocator: std.mem.Allocator) !void {
        self.allocator = allocator;
        @memset(&self.match_ht, 0);
        @memset(&self.buf, 0);
        self.pos = 0;
        self.match_ptr = 0;
        self.match_len = 0;
        self.bit_in_byte = 0;
        self.cur_byte = 0;
        @memset(&self.last_idx, 0);
        @memset(&self.last_p, 0.5);
        for (0..N_CM_SUB) |m| self.sub_w[m] = 1.0 / @as(f64, @floatFromInt(N_CM_SUB));

        var built: usize = 0;
        errdefer {
            for (0..built) |k| allocator.free(self.t[k]);
        }
        for (0..3) |m| {
            self.t[m] = try allocator.alloc(CompactCnt, CM_SIZE);
            for (self.t[m]) |*c| c.* = .{};
            built += 1;
        }
    }

    fn deinit(self: *ContextMatchModel) void {
        for (0..3) |m| self.allocator.free(self.t[m]);
    }

    inline fn prev(self: *const ContextMatchModel, dist: usize) u32 {
        return if (self.pos >= dist) @as(u32, self.buf[(self.pos - dist) & MATCH_MASK]) else 0;
    }

    fn predict(self: *ContextMatchModel) f64 {
        const bpos: usize = self.bit_in_byte;
        const partial: u32 = (@as(u32, self.cur_byte) << 3) | @as(u32, @intCast(bpos));
        const b1 = self.prev(1);
        const b2 = self.prev(2);
        const b3 = self.prev(3);

        self.last_idx[0] = (partial ^ (b1 << 11)) & CM_MASK;
        self.last_idx[1] = mix32(partial ^ (b1 << 11) ^ (b2 << 19)) & CM_MASK;
        self.last_idx[2] = mix32(partial ^ (b1 << 11) ^ (b2 << 19) ^ (b3 << 25)) & CM_MASK;

        for (0..3) |m| self.last_p[m] = self.t[m][self.last_idx[m]].prob();

        if (self.match_len > 0) {
            const pred_byte = self.buf[self.match_ptr & MATCH_MASK];
            const prefix_ok = (bpos == 0) or
                ((pred_byte >> @as(u3, @intCast(8 - bpos))) == self.cur_byte);
            if (prefix_ok) {
                const shift: u3 = @intCast(7 - bpos);
                const pred_bit = (pred_byte >> shift) & 1;
                const conf: f64 = 0.5 + 0.495 * (1.0 - @exp(-@as(f64, @floatFromInt(self.match_len)) / 2.5));
                self.last_p[3] = if (pred_bit == 1) conf else (1.0 - conf);
            } else {
                self.match_len = 0;
                self.last_p[3] = 0.5;
            }
        } else {
            self.last_p[3] = 0.5;
        }

        var mix: f64 = 0.0;
        var wsum: f64 = 0.0;
        for (0..N_CM_SUB) |m| {
            mix += self.sub_w[m] * self.last_p[m];
            wsum += self.sub_w[m];
        }
        return if (wsum > 0.0) mix / wsum else 0.5;
    }

    fn update(self: *ContextMatchModel, bit: u1) void {
        const sw: f64 = 0.002;
        const inv_sub: f64 = 1.0 / @as(f64, @floatFromInt(N_CM_SUB));
        var wsum: f64 = 0.0;
        for (0..N_CM_SUB) |m| {
            const lk = if (bit == 1) self.last_p[m] else (1.0 - self.last_p[m]);
            self.sub_w[m] *= if (lk > 1e-9) lk else 1e-9;
            wsum += self.sub_w[m];
            if (m < 3) self.t[m][self.last_idx[m]].update(bit);
        }
        if (wsum > 0.0) {
            for (0..N_CM_SUB) |m| {
                self.sub_w[m] = (1.0 - sw) * (self.sub_w[m] / wsum) + sw * inv_sub;
            }
        }

        self.cur_byte = (self.cur_byte << 1) | @as(u8, bit);
        self.bit_in_byte += 1;
        if (self.bit_in_byte == 8) {
            const cur = self.cur_byte;
            if (self.match_len > 0) {
                if (self.buf[self.match_ptr & MATCH_MASK] == cur) {
                    self.match_ptr += 1;
                    if (self.match_len < 255) self.match_len += 1;
                } else {
                    self.match_len = 0;
                }
            }
            self.buf[self.pos & MATCH_MASK] = cur;
            self.pos += 1;

            if (self.pos >= 4) {
                const h_in: u32 = (self.prev(1) << 16) | (self.prev(2) << 8) | self.prev(3);
                const h: usize = mix32(h_in) & MATCH_HT_MASK;
                const cand = self.match_ht[h];
                if (self.match_len == 0 and cand >= 3 and (self.pos - cand) < MATCH_WIN) {
                    if (self.buf[(cand - 1) & MATCH_MASK] == @as(u8, @truncate(self.prev(1))) and
                        self.buf[(cand - 2) & MATCH_MASK] == @as(u8, @truncate(self.prev(2))) and
                        self.buf[(cand - 3) & MATCH_MASK] == @as(u8, @truncate(self.prev(3))))
                    {
                        self.match_ptr = cand;
                        self.match_len = 3;
                    }
                }
                self.match_ht[h] = self.pos;
            }
            self.cur_byte = 0;
            self.bit_in_byte = 0;
        }
    }
};

// ----------------------------------------------------------------------------
// E4: SciML-AR / SINDy en linea (RLS cuadratico 10D + CDF de Laplace bit a bit)
//     Caza senoides, multitono, sensores continuos y caos 2D (Henon/Logistico)
//     sin guardar ningun coeficiente en el archivo.
// ----------------------------------------------------------------------------
const RlsSciMLModel = struct {
    w: [RLS_DIM]f64,
    p_mat: [RLS_DIM][RLS_DIM]f64,
    phi: [RLS_DIM]f64,
    ring: [8]f64,
    bytes_seen: usize,
    var_ema: f64,
    mu: f64,
    b_scale: f64,
    bit_in_byte: u4,
    lo: f64,
    hi: f64,
    cur_byte: u8,

    fn init(self: *RlsSciMLModel) void {
        self.* = std.mem.zeroes(RlsSciMLModel);
        self.resetCov();
        self.var_ema = 0.08 * 0.08;
        self.mu = 0.5;
        self.b_scale = 0.06;
        self.lo = 0.0;
        self.hi = 256.0;
    }

    fn resetCov(self: *RlsSciMLModel) void {
        for (0..RLS_DIM) |i| {
            for (0..RLS_DIM) |j| {
                self.p_mat[i][j] = if (i == j) 10.0 else 0.0;
            }
        }
    }

    inline fn prev(self: *const RlsSciMLModel, dist: usize) f64 {
        return if (self.bytes_seen >= dist) self.ring[(self.bytes_seen - dist) & 7] else 0.5;
    }

    inline fn laplaceCdf(self: *const RlsSciMLModel, v: f64) f64 {
        const z = (v - self.mu) / self.b_scale;
        if (z < 0.0) return 0.5 * @exp(@max(z, -40.0));
        return 1.0 - 0.5 * @exp(@max(-z, -40.0));
    }

    fn beginByte(self: *RlsSciMLModel) void {
        const x1 = self.prev(1);
        const x2 = self.prev(2);
        const x3 = self.prev(3);
        const x4 = self.prev(4);
        const x5 = self.prev(5);
        const x6 = self.prev(6);
        self.phi = .{ 1.0, x1, x2, x3, x4, x5, x6, x1 * x1, x2 * x2, x1 * x2 };

        var pred: f64 = 0.0;
        for (0..RLS_DIM) |i| pred += self.w[i] * self.phi[i];
        if (!std.math.isFinite(pred)) pred = 0.5;
        self.mu = std.math.clamp(pred, 0.0, 1.0);

        const sigma: f64 = @max(@sqrt(@max(self.var_ema, 1e-6)), 0.004);
        self.b_scale = sigma * 0.7071067811865476;
        self.lo = 0.0;
        self.hi = 256.0;
    }

    fn predict(self: *RlsSciMLModel) f64 {
        if (self.bit_in_byte == 0) self.beginByte();
        const mid = 0.5 * (self.lo + self.hi);
        const c_lo = self.laplaceCdf((self.lo - 0.5) / 255.0);
        const c_mid = self.laplaceCdf((mid - 0.5) / 255.0);
        const c_hi = self.laplaceCdf((self.hi - 0.5) / 255.0);
        const denom = c_hi - c_lo;
        const eps: f64 = 1.0 / @as(f64, @floatFromInt(P_SCALE));
        const p1 = if (denom > 1e-12) (c_hi - c_mid) / denom else 0.5;
        return std.math.clamp(p1, eps, 1.0 - eps);
    }

    fn update(self: *RlsSciMLModel, bit: u1) void {
        const mid = 0.5 * (self.lo + self.hi);
        if (bit == 1) self.lo = mid else self.hi = mid;

        self.cur_byte = (self.cur_byte << 1) | @as(u8, bit);
        self.bit_in_byte += 1;
        if (self.bit_in_byte == 8) {
            const y: f64 = @as(f64, @floatFromInt(self.cur_byte)) / 255.0;
            const err: f64 = y - self.mu;

            if (self.bytes_seen >= 6) {
                const lam: f64 = 0.999;
                const inv_lam: f64 = 1.0 / lam;

                var p_phi: [RLS_DIM]f64 = undefined;
                var denom: f64 = lam;
                for (0..RLS_DIM) |i| {
                    var acc: f64 = 0.0;
                    for (0..RLS_DIM) |j| acc += self.p_mat[i][j] * self.phi[j];
                    p_phi[i] = acc;
                    denom += self.phi[i] * acc;
                }

                if (std.math.isFinite(denom) and denom > 1e-9) {
                    var k: [RLS_DIM]f64 = undefined;
                    for (0..RLS_DIM) |i| {
                        k[i] = p_phi[i] / denom;
                        self.w[i] += k[i] * err;
                    }
                    var unstable = false;
                    for (0..RLS_DIM) |i| {
                        for (i..RLS_DIM) |j| {
                            const v = (self.p_mat[i][j] - k[i] * p_phi[j]) * inv_lam;
                            self.p_mat[i][j] = v;
                            self.p_mat[j][i] = v;
                            if (!std.math.isFinite(v)) unstable = true;
                        }
                        if (self.p_mat[i][i] > 25.0 or self.p_mat[i][i] < 1e-6) {
                            unstable = true;
                        }
                    }
                    if (unstable) self.resetCov();
                } else {
                    self.resetCov();
                }

                const alpha: f64 = if (self.bytes_seen < 128) 0.05 else 0.005;
                self.var_ema = (1.0 - alpha) * self.var_ema + alpha * (err * err);
            }

            self.ring[self.bytes_seen & 7] = y;
            self.bytes_seen += 1;
            self.cur_byte = 0;
            self.bit_in_byte = 0;
        }
    }
};

// ----------------------------------------------------------------------------
// Meta-Mezclador Bayesiano Universal v4 (5 expertos ortogonales)
// ----------------------------------------------------------------------------
const UniversalMLv4 = struct {
    e0: LaplaceCnt,
    e1: NeuralModel,
    e2: BitPlaneModel,
    e3: ContextMatchModel,
    e4: RlsSciMLModel,
    w: [N_EXP]f64,
    last_p: [N_EXP]f64,
    avg_w: [N_EXP]f64,
    bits_seen: u64,

    fn create(allocator: std.mem.Allocator) !*UniversalMLv4 {
        const u = try allocator.create(UniversalMLv4);
        errdefer allocator.destroy(u);
        u.e0 = .{};
        u.e1.init();
        u.e2.init();
        try u.e3.init(allocator);
        u.e4.init();
        // Prior conservador a Orden-0 para proteger ruido puro
        u.w = .{ 0.48, 0.13, 0.13, 0.13, 0.13 };
        u.last_p = .{ 0.5, 0.5, 0.5, 0.5, 0.5 };
        u.avg_w = .{ 0.0, 0.0, 0.0, 0.0, 0.0 };
        u.bits_seen = 0;
        return u;
    }

    fn destroy(self: *UniversalMLv4, allocator: std.mem.Allocator) void {
        self.e3.deinit();
        allocator.destroy(self);
    }

    fn predict(self: *UniversalMLv4) u16 {
        self.last_p[0] = self.e0.prob();
        self.last_p[1] = self.e1.predict();
        self.last_p[2] = self.e2.predict();
        self.last_p[3] = self.e3.predict();
        self.last_p[4] = self.e4.predict();

        var mix: f64 = 0.0;
        var wsum: f64 = 0.0;
        for (0..N_EXP) |i| {
            mix += self.w[i] * self.last_p[i];
            wsum += self.w[i];
        }
        return clampP12(if (wsum > 0.0) mix / wsum else 0.5);
    }

    fn update(self: *UniversalMLv4, bit: u1, lr: f32) void {
        const sw: f64 = 0.0002;
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(N_EXP));
        var wsum: f64 = 0.0;
        for (0..N_EXP) |i| {
            const lk = if (bit == 1) self.last_p[i] else (1.0 - self.last_p[i]);
            self.w[i] *= if (lk > 1e-9) lk else 1e-9;
            wsum += self.w[i];
        }
        if (wsum > 0.0) {
            for (0..N_EXP) |i| {
                self.w[i] = (1.0 - sw) * (self.w[i] / wsum) + sw * inv_n;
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
    cur_out: u8 = 0,
    bit_pos: u4 = 0,

    fn putBit(self: *ArithEncoder, bit: u1) !void {
        self.cur_out = (self.cur_out << 1) | @as(u8, bit);
        self.bit_pos += 1;
        if (self.bit_pos == 8) {
            try self.out.append(self.cur_out);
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
            try self.out.append(shifted);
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
// API publica de compresion / descompresion
// ----------------------------------------------------------------------------
const Stats = struct {
    compressed_len: usize,
    avg_w: [N_EXP]f64,
    elapsed_ms: f64,
    verified: bool,
};

fn compressRaw(allocator: std.mem.Allocator, input: []const u8, lr: f32) !struct { data: []u8, avg_w: [N_EXP]f64 } {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();

    var avg_w: [N_EXP]f64 = .{ 0.0, 0.0, 0.0, 0.0, 0.0 };
    if (input.len == 0) {
        return .{ .data = try out.toOwnedSlice(), .avg_w = avg_w };
    }

    const u = try UniversalMLv4.create(allocator);
    defer u.destroy(allocator);

    var enc = ArithEncoder{ .out = &out };
    for (input) |byte| {
        var b: i32 = 7;
        while (b >= 0) : (b -= 1) {
            const bit: u1 = @truncate((byte >> @as(u3, @intCast(b))) & 1);
            try enc.encodeBit(bit, u.predict());
            u.update(bit, lr);
        }
    }
    try enc.finish();

    if (u.bits_seen > 0) {
        const denom: f64 = @floatFromInt(u.bits_seen);
        for (0..N_EXP) |i| avg_w[i] = u.avg_w[i] / denom;
    }
    return .{ .data = try out.toOwnedSlice(), .avg_w = avg_w };
}

fn decompressRaw(allocator: std.mem.Allocator, comp: []const u8, orig_len: usize, lr: f32) ![]u8 {
    const out = try allocator.alloc(u8, orig_len);
    errdefer allocator.free(out);
    if (orig_len == 0) return out;

    const u = try UniversalMLv4.create(allocator);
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

fn runBenchmarkCase(allocator: std.mem.Allocator, writer: anytype, name: []const u8, data: []const u8) !void {
    var timer = try std.time.Timer.start();
    const res = try compressRaw(allocator, data, DEFAULT_LR);
    const ns = timer.read();
    defer allocator.free(res.data);

    const dec = try decompressRaw(allocator, res.data, data.len, DEFAULT_LR);
    defer allocator.free(dec);
    const ok = std.mem.eql(u8, data, dec);

    const pct: f64 = if (data.len > 0)
        100.0 * (@as(f64, @floatFromInt(res.data.len)) - @as(f64, @floatFromInt(data.len))) /
            @as(f64, @floatFromInt(data.len))
    else
        0.0;
    const ms: f64 = @as(f64, @floatFromInt(ns)) / 1_000_000.0;

    const sign: []const u8 = if (pct >= 0.0) "+" else "-";
    try writer.print(
        "{s: <18} | {d: >6} B ({s}{d: >5.1}%) | {s} | {d: >6.0}ms | O0={d: >4.1} MLP={d: >4.1} BP={d: >4.1} CM={d: >4.1} RLS={d: >4.1}\n",
        .{
            name,
            res.data.len,
            sign,
            @abs(pct),
            if (ok) "OK  " else "FAIL",
            ms,
            res.avg_w[0] * 100.0,
            res.avg_w[1] * 100.0,
            res.avg_w[2] * 100.0,
            res.avg_w[3] * 100.0,
            res.avg_w[4] * 100.0,
        },
    );
}

// ----------------------------------------------------------------------------
// Generadores de la bateria hostil (100% reproducibles)
// ----------------------------------------------------------------------------
fn fillRandom(buf: []u8, seed_in: u64) void {
    var s = seed_in;
    for (buf) |*b| b.* = @truncate(splitmix64(&s) >> 56);
}

fn fillLcg32(buf: []u8) void {
    var s: u64 = 123456789;
    for (buf) |*b| {
        s = (1103515245 *% s +% 12345) & 0x7FFFFFFF;
        b.* = @truncate((s >> 23) & 0xFF);
    }
}

fn fillXorshift32(buf: []u8) void {
    var xs: u32 = 0xDEADBEEF;
    for (buf) |*b| {
        xs ^= xs << 13;
        xs ^= xs >> 17;
        xs ^= xs << 5;
        b.* = @truncate(xs >> 24);
    }
}

fn fillLcg16Noisy(buf: []u8) void {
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

fn fillLfsr15(buf: []u8) void {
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

fn fillXor3Noisy(allocator: std.mem.Allocator, buf: []u8) !void {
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

fn fillSineNoisy(buf: []u8) void {
    var rs: u64 = 444;
    for (buf, 0..) |*b, i| {
        const j: i32 = @as(i32, @intCast(splitmix64(&rs) % 7)) - 3;
        const v: i32 = @as(i32, @intFromFloat(128.0 + 100.0 * @sin(@as(f64, @floatFromInt(i)) * 0.17))) + j;
        b.* = @intCast(std.math.clamp(v, 0, 255));
    }
}

fn fillMultiToneNoisy(buf: []u8) void {
    var rs: u64 = 555;
    for (buf, 0..) |*b, i| {
        const fi: f64 = @floatFromInt(i);
        const j: i32 = @as(i32, @intCast(splitmix64(&rs) % 7)) - 3;
        const sig = 128.0 + 65.0 * @sin(fi * 0.17) + 45.0 * @cos(fi * 0.41) + 20.0 * @sin(fi * 0.031);
        const v: i32 = @as(i32, @intFromFloat(sig)) + j;
        b.* = @intCast(std.math.clamp(v, 0, 255));
    }
}

fn fillLogisticNoisy(buf: []u8) void {
    var x: f64 = 0.31415926535;
    var rs: u64 = 123;
    for (buf) |*b| {
        x = 3.99 * x * (1.0 - x);
        const j: i32 = @as(i32, @intCast(splitmix64(&rs) % 7)) - 3;
        const v: i32 = @as(i32, @intFromFloat(x * 256.0)) + j;
        b.* = @intCast(std.math.clamp(v, 0, 255));
    }
}

fn fillHenonNoisy(buf: []u8) void {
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

// ----------------------------------------------------------------------------
// CLI principal
// ----------------------------------------------------------------------------
pub fn main() !void {
    const allocator = std.heap.page_allocator;
    const stdout = std.io.getStdOut().writer();
    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);

    if (args.len >= 4 and std.mem.eql(u8, args[1], "c")) {
        const in_file = try std.fs.cwd().openFile(args[2], .{});
        defer in_file.close();
        const raw = try in_file.readToEndAlloc(allocator, 64 * 1024 * 1024);
        defer allocator.free(raw);

        const res = try compressRaw(allocator, raw, DEFAULT_LR);
        defer allocator.free(res.data);

        const out_file = try std.fs.cwd().createFile(args[3], .{});
        defer out_file.close();
        var len_bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_bytes, @intCast(raw.len), .little);
        try out_file.writeAll(MAGIC);
        try out_file.writeAll(&len_bytes);
        try out_file.writeAll(res.data);

        try stdout.print("Comprimido: {d} B -> {d} B (incl. 12 B cabecera)\n", .{ raw.len, res.data.len + 12 });
        return;
    }

    if (args.len >= 4 and std.mem.eql(u8, args[1], "d")) {
        const in_file = try std.fs.cwd().openFile(args[2], .{});
        defer in_file.close();
        const packed_data = try in_file.readToEndAlloc(allocator, 128 * 1024 * 1024);
        defer allocator.free(packed_data);
        if (packed_data.len < 12 or !std.mem.eql(u8, packed_data[0..4], MAGIC)) {
            return error.InvalidHeader;
        }
        const orig_len: usize = @intCast(std.mem.readInt(u64, packed_data[4..12], .little));
        const restored = try decompressRaw(allocator, packed_data[12..], orig_len, DEFAULT_LR);
        defer allocator.free(restored);

        const out_file = try std.fs.cwd().createFile(args[3], .{});
        defer out_file.close();
        try out_file.writeAll(restored);
        try stdout.print("Restaurado: {d} B\n", .{restored.len});
        return;
    }

    if (args.len >= 3 and std.mem.eql(u8, args[1], "bench")) {
        const f = try std.fs.cwd().openFile(args[2], .{});
        defer f.close();
        const raw = try f.readToEndAlloc(allocator, 64 * 1024 * 1024);
        defer allocator.free(raw);
        try runBenchmarkCase(allocator, stdout, args[2], raw);
        return;
    }

    const N: usize = 32768;
    const buf = try allocator.alloc(u8, N);
    defer allocator.free(buf);

    try stdout.print("==========================================================================================\n", .{});
    try stdout.print("  ENTROPY ML v4 (Zig) | 5 Expertos: O0 + MLP + BitPlane + Context/Match + SciML-RLS\n", .{});
    try stdout.print("==========================================================================================\n", .{});

    // 1. Aleatoriedad real (/dev/urandom si existe, si no SplitMix64)
    if (std.fs.openFileAbsolute("/dev/urandom", .{})) |rf| {
        defer rf.close();
        const got = rf.readAll(buf) catch 0;
        if (got != N) fillRandom(buf, 0xA5A5A5A5A5A5A5A5);
    } else |_| {
        fillRandom(buf, 0xA5A5A5A5A5A5A5A5);
    }
    try runBenchmarkCase(allocator, stdout, "urandom (real)", buf);

    fillLcg32(buf);
    try runBenchmarkCase(allocator, stdout, "LCG-32 (ANSI)", buf);

    fillXorshift32(buf);
    try runBenchmarkCase(allocator, stdout, "xorshift32", buf);

    fillSineNoisy(buf);
    try runBenchmarkCase(allocator, stdout, "Sine+noise (+-3)", buf);

    fillMultiToneNoisy(buf);
    try runBenchmarkCase(allocator, stdout, "MultiTone (+-3)", buf);

    fillLogisticNoisy(buf);
    try runBenchmarkCase(allocator, stdout, "Logistic (+-3)", buf);

    fillHenonNoisy(buf);
    try runBenchmarkCase(allocator, stdout, "Henon2D (+-2)", buf);

    try fillXor3Noisy(allocator, buf);
    try runBenchmarkCase(allocator, stdout, "XOR3 + 5% noise", buf);

    fillLcg16Noisy(buf);
    try runBenchmarkCase(allocator, stdout, "LCG16 + 5% noise", buf);

    fillLfsr15(buf);
    try runBenchmarkCase(allocator, stdout, "LFSR-15 pure", buf);

    // Cambio de regimen brusco: mitad aleatorio, mitad XOR3+5%
    const half = try allocator.alloc(u8, N / 2);
    defer allocator.free(half);
    try fillXor3Noisy(allocator, half);
    fillRandom(buf[0 .. N / 2], 777);
    @memcpy(buf[N / 2 ..], half);
    try runBenchmarkCase(allocator, stdout, "Rand->XOR3", buf);

    // Texto con clave repetida de 13 bytes (no potencia de 2)
    const sample = "static inline int clamp(int x,int lo,int hi){return x<lo?lo:(x>hi?hi:x);}\n";
    const key = "K9#xQ!7mZp2@L";
    for (buf, 0..) |*b, i| {
        b.* = sample[i % sample.len] ^ key[i % key.len];
    }
    try runBenchmarkCase(allocator, stdout, "Text^key(13B)", buf);
}

// ----------------------------------------------------------------------------
// Tests unitarios automaticos (zig test entropy_ml_v4.zig)
// ----------------------------------------------------------------------------
fn assertRoundTrip(allocator: std.mem.Allocator, data: []const u8) !void {
    const c = try compressRaw(allocator, data, DEFAULT_LR);
    defer allocator.free(c.data);
    const d = try decompressRaw(allocator, c.data, data.len, DEFAULT_LR);
    defer allocator.free(d);
    try std.testing.expectEqualSlices(u8, data, d);
}

test "round-trip bordes" {
    const allocator = std.testing.allocator;
    try assertRoundTrip(allocator, &[_]u8{});
    try assertRoundTrip(allocator, &[_]u8{0x42});

    const zeros = [_]u8{0x00} ** 1024;
    try assertRoundTrip(allocator, &zeros);

    const ones = [_]u8{0xFF} ** 1024;
    try assertRoundTrip(allocator, &ones);
}

test "round-trip y ganancia real en caos y paridad" {
    const allocator = std.testing.allocator;
    var buf: [2048]u8 = undefined;

    fillRandom(&buf, 99);
    try assertRoundTrip(allocator, &buf);

    fillSineNoisy(&buf);
    const cs = try compressRaw(allocator, &buf, DEFAULT_LR);
    defer allocator.free(cs.data);
    const ds = try decompressRaw(allocator, cs.data, buf.len, DEFAULT_LR);
    defer allocator.free(ds);
    try std.testing.expectEqualSlices(u8, &buf, ds);
    try std.testing.expect(cs.data.len < buf.len * 3 / 4);

    try fillXor3Noisy(allocator, &buf);
    const cx = try compressRaw(allocator, &buf, DEFAULT_LR);
    defer allocator.free(cx.data);
    const dx = try decompressRaw(allocator, cx.data, buf.len, DEFAULT_LR);
    defer allocator.free(dx);
    try std.testing.expectEqualSlices(u8, &buf, dx);
    try std.testing.expect(cx.data.len < buf.len / 2);
}