// ============================================================================
// engine.zig — Meta-Mezclador Bayesiano Universal v7 (5 expertos ortogonales)
//
// Arquitectura modular:
//   - common.zig                : constantes, LUTs deterministas, CRC32, contadores
//   - experts/neural.zig        : E1 MLP SIMD 24->8->1 + modo dormido determinista
//   - experts/bitplane.zig      : E2 Predictor multiescala f32 (15 lags diadicos)
//   - experts/context_match.zig : E3 PAQ O0..O5 cache-friendly + LZ 2-slot + SSE
//   - experts/rls_sciml.zig     : E4 SciML-AR RLS 10D SIMD + CDF hibrida rapida
//   - coder.zig                 : Codificador aritmetico 32-bit + contenedor .eml6
// ============================================================================

const std = @import("std");
pub const common = @import("common.zig");
const coder = @import("coder.zig");
const neural = @import("experts/neural.zig");
const bitplane = @import("experts/bitplane.zig");
const context_match = @import("experts/context_match.zig");
const rls_sciml = @import("experts/rls_sciml.zig");

pub const VERSION: u32 = 7;
pub const N_EXP: usize = common.N_EXP;
pub const TRACE_POINTS: usize = common.TRACE_POINTS;
pub const DEFAULT_LR: f32 = common.DEFAULT_LR;
pub const DEFAULT_CHUNK_SIZE: u32 = coder.DEFAULT_CHUNK_SIZE;
pub const crc32 = common.crc32;

pub const UniversalML = struct {
    e0: common.LaplaceCnt,
    e1: neural.NeuralModel,
    e2: bitplane.BitPlaneModel,
    e3: context_match.ContextMatchModel,
    e4: rls_sciml.RlsSciMLModel,
    w: [N_EXP]f64,
    last_p: [N_EXP]f64,
    last_mix_p: f64,
    avg_w: [N_EXP]f64,
    bits_seen: u64,
    bytes_seen: u64,
    active_mask: u8, // bit i = 1 si experto i esta activo en el byte actual

    pub fn create(allocator: std.mem.Allocator) !*UniversalML {
        const u = try allocator.create(UniversalML);
        errdefer allocator.destroy(u);
        u.e0 = .{};
        u.e1.init();
        u.e2.init();
        try u.e3.init(allocator);
        u.e4.init();
        u.w = .{ 0.44, 0.14, 0.14, 0.14, 0.14 };
        u.last_p = .{ 0.5, 0.5, 0.5, 0.5, 0.5 };
        u.last_mix_p = 0.5;
        u.avg_w = .{ 0.0, 0.0, 0.0, 0.0, 0.0 };
        u.bits_seen = 0;
        u.bytes_seen = 0;
        u.active_mask = 0x1F;
        return u;
    }

    pub fn destroy(self: *UniversalML, allocator: std.mem.Allocator) void {
        self.e3.deinit();
        allocator.destroy(self);
    }

    /// Seleccion determinista por byte (identica en compresor y descompresor).
    /// Tras warmup (512 B), cualquier experto con peso < umbral entra en modo
    /// dormido (solo evalua 1 de cada 16 bytes como sonda), salvo E1 que ejecuta
    /// una rafaga sonda cuando un experto no-compresor (O0) domina para detectar
    /// transiciones tipo Rand->XOR3 sin perder velocidad en datos estructurados.
    pub inline fn beginByte(self: *UniversalML) void {
        const bi = self.bytes_seen;
        if (bi < 512) {
            self.active_mask = 0x1F;
            return;
        }
        const probe16 = (bi & 15) == 0;
        const burst_e1 = (self.w[0] > 0.12) and ((bi & 31) < 8);
        var mask: u8 = 0x01; // E0 siempre activo (O(1), < 1ms)
        if (self.w[1] >= 0.025 or burst_e1) mask |= 0x02;
        if (self.w[2] >= 0.015 or probe16) mask |= 0x04;
        if (self.w[3] >= 0.015 or probe16) mask |= 0x08;
        if (self.w[4] >= 0.015 or probe16) mask |= 0x10;
        self.active_mask = mask;
    }

    pub inline fn endByte(self: *UniversalML, byte: u8) void {
        const mask = self.active_mask;
        if ((mask & 0x02) == 0) self.e1.skipByte(byte);
        if ((mask & 0x04) == 0) self.e2.skipByte(byte);
        if ((mask & 0x08) == 0) self.e3.skipByte(byte);
        if ((mask & 0x10) == 0) self.e4.skipByte(byte);
        self.bytes_seen += 1;
    }

    pub fn predict(self: *UniversalML) u16 {
        const mask = self.active_mask;
        const p0 = self.e0.prob();
        self.last_p[0] = p0;
        var mix: f64 = self.w[0] * p0;
        var wsum: f64 = self.w[0];

        if ((mask & 0x02) != 0) {
            const p = self.e1.predict();
            self.last_p[1] = p;
            mix += self.w[1] * p;
            wsum += self.w[1];
        }
        if ((mask & 0x04) != 0) {
            const p = self.e2.predict();
            self.last_p[2] = p;
            mix += self.w[2] * p;
            wsum += self.w[2];
        }
        if ((mask & 0x08) != 0) {
            const p = self.e3.predict();
            self.last_p[3] = p;
            mix += self.w[3] * p;
            wsum += self.w[3];
        }
        if ((mask & 0x10) != 0) {
            const p = self.e4.predict();
            self.last_p[4] = p;
            mix += self.w[4] * p;
            wsum += self.w[4];
        }

        const mix_p = if (wsum > 0.0) mix / wsum else 0.5;
        self.last_mix_p = mix_p;
        return common.clampP12(mix_p);
    }

    pub fn update(self: *UniversalML, bit: u1, lr: f32) void {
        const mask = self.active_mask;
        const sw: f64 = 0.00032;
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(N_EXP));
        const lk_mix_raw = if (bit == 1) self.last_mix_p else (1.0 - self.last_mix_p);
        const lk_mix = if (lk_mix_raw > 1e-9) lk_mix_raw else 1e-9;
        var wsum: f64 = 0.0;

        // Actualizar posterior bayesiano con verosimilitud real de expertos activos;
        // los dormidos usan lk_mix (invarianza exacta: no inflan ni degradan al lider).
        const lk0 = if (bit == 1) self.last_p[0] else (1.0 - self.last_p[0]);
        self.w[0] *= if (lk0 > 1e-9) lk0 else 1e-9;
        wsum += self.w[0];

        inline for (1..N_EXP) |i| {
            const bit_m: u8 = @as(u8, 1) << @as(u3, @intCast(i));
            const lk_eff = if ((mask & bit_m) != 0) blk: {
                const lk = if (bit == 1) self.last_p[i] else (1.0 - self.last_p[i]);
                break :blk if (lk > 1e-9) lk else 1e-9;
            } else lk_mix;
            self.w[i] *= lk_eff;
            wsum += self.w[i];
        }

        if (wsum > 0.0) {
            const inv_ws = (1.0 - sw) / wsum;
            const sw_term = sw * inv_n;
            inline for (0..N_EXP) |i| {
                const nw = self.w[i] * inv_ws + sw_term;
                self.w[i] = nw;
                self.avg_w[i] += nw;
            }
        }
        self.bits_seen += 1;

        self.e0.update(bit);
        if ((mask & 0x02) != 0) self.e1.update(bit, lr, true);
        if ((mask & 0x04) != 0) self.e2.update(bit);
        if ((mask & 0x08) != 0) self.e3.update(bit);
        if ((mask & 0x10) != 0) self.e4.update(bit);
    }
};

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

    const u = try UniversalML.create(allocator);
    defer u.destroy(allocator);

    const step_bytes: usize = @max(1, (input.len + TRACE_POINTS - 1) / TRACE_POINTS);
    var trace_idx: usize = 0;

    var enc = coder.ArithEncoder{ .out = &out, .allocator = allocator };
    for (input, 0..) |byte, bi| {
        u.beginByte();
        for (0..8) |bi_off| {
            const shift: u3 = @intCast(7 - bi_off);
            const bit: u1 = @truncate((byte >> shift) & 1);
            try enc.encodeBit(bit, u.predict());
            u.update(bit, lr);
        }
        u.endByte(byte);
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

    const u = try UniversalML.create(allocator);
    defer u.destroy(allocator);

    var dec = coder.ArithDecoder.init(comp);
    for (0..orig_len) |i| {
        u.beginByte();
        var byte: u8 = 0;
        for (0..8) |_| {
            const bit = dec.decodeBit(u.predict());
            u.update(bit, lr);
            byte = (byte << 1) | @as(u8, bit);
        }
        u.endByte(byte);
        out[i] = byte;
    }
    return out;
}

pub fn packEml6(
    allocator: std.mem.Allocator,
    input: []const u8,
    filename: []const u8,
    chunk_size: u32,
    auto_store: bool,
    lr: f32,
) ![]u8 {
    return coder.packEml6(compressRaw, allocator, input, filename, chunk_size, auto_store, lr);
}

pub fn unpackEml6(allocator: std.mem.Allocator, packed_data: []const u8, lr: f32) !coder.UnpackedEml6 {
    return coder.unpackEml6(decompressRaw, allocator, packed_data, lr);
}
