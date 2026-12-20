// ============================================================================
// datasets.zig — Generadores de bateria hostil (100% reproducibles)
// Compartidos entre CLI nativo y modulo WASM.
// ============================================================================

const std = @import("std");
const common = @import("common.zig");
const splitmix64 = common.splitmix64;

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
