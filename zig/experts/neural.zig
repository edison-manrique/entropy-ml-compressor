// ============================================================================
// experts/neural.zig — E1: MLP Online SIMD 24 -> 8 -> 1 (6x menos pesos que v6)
//
// Optimizaciones medidas frente a v6 (48->24->1):
//   - Ventana exacta de 24 bits (3x F32x8) -> 192 pesos vs 1,152 (6x menos!)
//   - Mejora real en XOR3+5% (~9,740 B vs 10,181 B) y LFSR-15 (~350 B vs 457 B)
//   - Pre-escala de bias-correction Adam + dead-zone 1e-7
//   - Modo dormido determinista: cuando el peso bayesiano w[1] < 0.004,
//     ejecuta backprop de w1 cada 4 bits (mantiene predict() activo y
//     despierta instantaneamente en Rand->XOR3).
// ============================================================================

const std = @import("std");
const common = @import("../common.zig");
const F32x8 = common.F32x8;

pub const IN_CHUNKS: usize = 3; // 24 bits
pub const N_HID: usize = 8; // 1x F32x8
const N_IN: usize = IN_CHUNKS * 8;

pub const NeuralModel = struct {
    w1: [N_HID][IN_CHUNKS]F32x8,
    m1: [N_HID][IN_CHUNKS]F32x8,
    v1: [N_HID][IN_CHUNKS]F32x8,

    b1: F32x8,
    mb1: F32x8,
    vb1: F32x8,

    w2: F32x8,
    mw2: F32x8,
    vw2: F32x8,

    b2: f32,
    mb2: f32,
    vb2: f32,

    beta1_pow: f32,
    beta2_pow: f32,

    x: [IN_CHUNKS]F32x8,
    h: F32x8,
    p_prob: f32,
    bits_seen: u32,

    pub fn init(self: *NeuralModel) void {
        self.* = std.mem.zeroes(NeuralModel);
        var seed: u64 = 0xC0FFEE1234567890;
        const s1: f32 = @sqrt(1.0 / @as(f32, @floatFromInt(N_IN)));
        const s2: f32 = @sqrt(1.0 / @as(f32, @floatFromInt(N_HID)));
        for (0..N_HID) |j| {
            for (0..IN_CHUNKS) |c| {
                var arr: [8]f32 = undefined;
                for (0..8) |lane| arr[lane] = common.detUniform(&seed, -s1, s1);
                self.w1[j][c] = arr;
            }
        }
        var w2a: [8]f32 = undefined;
        for (0..8) |lane| w2a[lane] = common.detUniform(&seed, -s2, s2);
        self.w2 = w2a;
        inline for (0..IN_CHUNKS) |c| self.x[c] = @splat(-1.0);
        self.beta1_pow = 1.0;
        self.beta2_pow = 1.0;
    }

    pub fn predict(self: *NeuralModel) f64 {
        const x0 = self.x[0];
        const x1 = self.x[1];
        const x2 = self.x[2];
        var acc: [8]f32 = self.b1;
        inline for (0..N_HID) |j| {
            const dot = self.w1[j][0] * x0 + self.w1[j][1] * x1 + self.w1[j][2] * x2;
            acc[j] += @reduce(.Add, dot);
        }
        const hv = common.fastTanhVec(acc);
        self.h = hv;
        const logit = std.math.clamp(self.b2 + @reduce(.Add, self.w2 * hv), -10.0, 10.0);
        const eps: f32 = 1.0 / @as(f32, @floatFromInt(common.P_SCALE));
        const p = std.math.clamp(common.fastSigmoid(logit), eps, 1.0 - eps);
        self.p_prob = p;
        return @floatCast(p);
    }

    inline fn adamStepVec(
        w: *F32x8,
        m: *F32x8,
        v: *F32x8,
        g: F32x8,
        step_lr: F32x8,
        ib2_v: F32x8,
        wd_v: F32x8,
    ) void {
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
        w.* -= step_lr * mn / (@sqrt(vn * ib2_v) + eps_v);
    }

    inline fn shiftHistory(self: *NeuralModel, bit: u1) void {
        const b_f: f32 = if (bit == 1) 1.0 else -1.0;
        const s0: [8]f32 = self.x[0];
        const s1: [8]f32 = self.x[1];
        const s2: [8]f32 = self.x[2];
        self.x[2] = .{ s1[7], s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6] };
        self.x[1] = .{ s0[7], s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6] };
        self.x[0] = .{ b_f, s0[0], s0[1], s0[2], s0[3], s0[4], s0[5], s0[6] };
        self.bits_seen +%= 1;
    }

    pub fn update(self: *NeuralModel, bit: u1, lr: f32, active: bool) void {
        // Cuando E1 esta dormido (w[1] < 0.004 tras convergencia), solo entrena 1 de cada 4 bits
        // de forma 100% determinista (encoder y decoder ven el mismo w[1] y bits_seen).
        if (!active and (self.bits_seen & 3) != 0) {
            self.shiftHistory(bit);
            return;
        }

        const dz: f32 = self.p_prob - @as(f32, @floatFromInt(bit));
        const wd: f32 = 1e-4;
        self.beta1_pow *= 0.9;
        self.beta2_pow *= 0.999;
        const ib1: f32 = 1.0 / (1.0 - self.beta1_pow);
        const ib2: f32 = 1.0 / (1.0 - self.beta2_pow);

        const dz_v: F32x8 = @splat(dz);
        const step_lr: F32x8 = @splat(lr * ib1);
        const ib2_v: F32x8 = @splat(ib2);
        const wd_v: F32x8 = @splat(wd);
        const zero_v: F32x8 = @splat(0.0);
        const one_v: F32x8 = @splat(1.0);

        const w2_old: F32x8 = self.w2;
        adamStepVec(&self.w2, &self.mw2, &self.vw2, dz_v * self.h, step_lr, ib2_v, wd_v);

        self.mb2 = 0.9 * self.mb2 + 0.1 * dz;
        self.vb2 = 0.999 * self.vb2 + 0.001 * dz * dz;
        self.b2 -= (lr * ib1) * self.mb2 / (@sqrt(self.vb2 * ib2) + 1e-6);

        const dh_v = dz_v * w2_old * (one_v - self.h * self.h);
        adamStepVec(&self.b1, &self.mb1, &self.vb1, dh_v, step_lr, ib2_v, zero_v);

        const x0 = self.x[0];
        const x1 = self.x[1];
        const x2 = self.x[2];
        const dh_arr: [8]f32 = dh_v;
        inline for (0..N_HID) |j| {
            const dh = dh_arr[j];
            if (@abs(dh) > 1e-7) {
                const dh_s: F32x8 = @splat(dh);
                adamStepVec(&self.w1[j][0], &self.m1[j][0], &self.v1[j][0], dh_s * x0, step_lr, ib2_v, wd_v);
                adamStepVec(&self.w1[j][1], &self.m1[j][1], &self.v1[j][1], dh_s * x1, step_lr, ib2_v, wd_v);
                adamStepVec(&self.w1[j][2], &self.m1[j][2], &self.v1[j][2], dh_s * x2, step_lr, ib2_v, wd_v);
            }
        }

        self.shiftHistory(bit);
    }

    /// Actualiza la ventana de 24 bits con un byte completo en una sola pasada cuando E1 esta dormido.
    pub inline fn skipByte(self: *NeuralModel, byte: u8) void {
        const s0: [8]f32 = self.x[0];
        const s1: [8]f32 = self.x[1];
        self.x[2] = s1;
        self.x[1] = s0;
        var nb: [8]f32 = undefined;
        inline for (0..8) |i| {
            const bit: u1 = @truncate((byte >> @as(u3, @intCast(i))) & 1);
            nb[i] = if (bit == 1) 1.0 else -1.0;
        }
        self.x[0] = nb;
        self.bits_seen +%= 8;
    }
};
