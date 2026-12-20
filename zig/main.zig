// ============================================================================
// main.zig — CLI nativo y tests unitarios rapidos de Entropy ML v7 (Zig 0.17.1)
//
// Uso:
//   zig build bench                         # Suite completa (13 datasets, 32 KB)
//   entropy_ml_v7 c <entrada> <salida.eml6> # Comprimir cualquier archivo
//   entropy_ml_v7 d <entrada.eml6> <salida> # Descomprimir y verificar CRC32
//   entropy_ml_v7 bench <archivo>           # Medir un archivo real
//   zig test zig/main.zig -O ReleaseSafe    # Tests rapidos automaticos
// ============================================================================

const std = @import("std");
const engine = @import("engine.zig");
const datasets = @import("datasets.zig");
const common = engine.common;

const DEFAULT_LR = engine.DEFAULT_LR;
const DEFAULT_CHUNK_SIZE = engine.DEFAULT_CHUNK_SIZE;

fn runBenchmarkCase(io: std.Io, allocator: std.mem.Allocator, writer: *std.Io.Writer, name: []const u8, data: []const u8) !void {
    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    const res = try engine.compressRaw(allocator, data, DEFAULT_LR);
    const t1 = std.Io.Clock.Timestamp.now(io, .awake);
    defer allocator.free(res.data);

    const t2 = std.Io.Clock.Timestamp.now(io, .awake);
    const dec = try engine.decompressRaw(allocator, res.data, data.len, DEFAULT_LR);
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
        "{s: <18} | {d: >6} B ({s}{d: >5.1}%) | {s} | c={d: >5.1}ms d={d: >5.1}ms | O0={d: >4.1} MLP={d: >4.1} BP={d: >4.1} CM={d: >4.1} RLS={d: >4.1}\n",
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
        const packed_out = try engine.packEml6(allocator, raw, base_name, DEFAULT_CHUNK_SIZE, true, DEFAULT_LR);
        defer allocator.free(packed_out);
        try cwd.writeFile(io, .{ .sub_path = args[3], .data = packed_out });
        try stdout.print("EML6 comprimido: {d} B -> {d} B (CRC32={x:0>8})\n", .{ raw.len, packed_out.len, common.crc32(raw) });
        try stdout.flush();
        return;
    }

    if (args.len >= 4 and std.mem.eql(u8, args[1], "d")) {
        const packed_data = try cwd.readFileAlloc(io, args[2], allocator, .limited(128 * 1024 * 1024));
        defer allocator.free(packed_data);
        const unpacked = try engine.unpackEml6(allocator, packed_data, DEFAULT_LR);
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

    try stdout.print("=========================================================================================================\n", .{});
    try stdout.print("  ENTROPY ML v{d} (Zig 0.17.1 | Modular | MLP 24->8 + L3-PAQ O0-O5 + Hybrid-RLS) | N={d} B\n", .{ engine.VERSION, N });
    try stdout.print("=========================================================================================================\n", .{});
    try stdout.flush();

    datasets.fillRandom(buf, 0xA5A5A5A5A5A5A5A5);
    try runBenchmarkCase(io, allocator, stdout, "urandom (det)", buf);

    datasets.fillLcg32(buf);
    try runBenchmarkCase(io, allocator, stdout, "LCG-32 (ANSI)", buf);

    datasets.fillXorshift32(buf);
    try runBenchmarkCase(io, allocator, stdout, "xorshift32", buf);

    datasets.fillSineNoisy(buf);
    try runBenchmarkCase(io, allocator, stdout, "Sine+noise (+-3)", buf);

    datasets.fillMultiToneNoisy(buf);
    try runBenchmarkCase(io, allocator, stdout, "MultiTone (+-3)", buf);

    datasets.fillLogisticNoisy(buf);
    try runBenchmarkCase(io, allocator, stdout, "Logistic (+-3)", buf);

    datasets.fillHenonNoisy(buf);
    try runBenchmarkCase(io, allocator, stdout, "Henon2D (+-2)", buf);

    try datasets.fillXor3Noisy(allocator, buf);
    try runBenchmarkCase(io, allocator, stdout, "XOR3 + 5% noise", buf);

    datasets.fillLcg16Noisy(buf);
    try runBenchmarkCase(io, allocator, stdout, "LCG16 + 5% noise", buf);

    datasets.fillLfsr15(buf);
    try runBenchmarkCase(io, allocator, stdout, "LFSR-15 pure", buf);

    const half = try allocator.alloc(u8, N / 2);
    defer allocator.free(half);
    try datasets.fillXor3Noisy(allocator, half);
    datasets.fillRandom(buf[0 .. N / 2], 777);
    @memcpy(buf[N / 2 ..], half);
    try runBenchmarkCase(io, allocator, stdout, "Rand->XOR3", buf);

    datasets.fillTextXor13(buf);
    try runBenchmarkCase(io, allocator, stdout, "Text^key(13B)", buf);

    if (cwd.readFileAlloc(io, "zig/entropy_ml_v4.zig", allocator, .limited(2 * 1024 * 1024))) |zdata| {
        defer allocator.free(zdata);
        if (zdata.len >= N) {
            try runBenchmarkCase(io, allocator, stdout, "Zig Source (32K)", zdata[0..N]);
        }
    } else |_| {}
}

// ----------------------------------------------------------------------------
// Tests unitarios automaticos y rapidos (zig test zig/main.zig -O ReleaseSafe)
// ----------------------------------------------------------------------------
fn assertRoundTrip(allocator: std.mem.Allocator, data: []const u8) !void {
    const c = try engine.compressRaw(allocator, data, DEFAULT_LR);
    defer allocator.free(c.data);
    const d = try engine.decompressRaw(allocator, c.data, data.len, DEFAULT_LR);
    defer allocator.free(d);
    try std.testing.expectEqualSlices(u8, data, d);
}

test "v7 crc32 ISO-HDLC" {
    try std.testing.expectEqual(@as(u32, 0xcbf43926), common.crc32("123456789"));
}

test "v7 round-trip bordes" {
    const allocator = std.testing.allocator;
    try assertRoundTrip(allocator, &[_]u8{});
    try assertRoundTrip(allocator, &[_]u8{0x42});
    try assertRoundTrip(allocator, &[_]u8{ 0x00, 0xFF, 0xAA, 0x55, 0x13 });

    const zeros: [512]u8 = @splat(0x00);
    try assertRoundTrip(allocator, &zeros);

    const ones: [512]u8 = @splat(0xFF);
    try assertRoundTrip(allocator, &ones);
}

test "v7 sin expansion en ruido y ganancia en caos/paridad/texto" {
    const allocator = std.testing.allocator;
    var buf: [1024]u8 = undefined;

    datasets.fillRandom(&buf, 99);
    const cr = try engine.compressRaw(allocator, &buf, DEFAULT_LR);
    defer allocator.free(cr.data);
    const dr = try engine.decompressRaw(allocator, cr.data, buf.len, DEFAULT_LR);
    defer allocator.free(dr);
    try std.testing.expectEqualSlices(u8, &buf, dr);
    try std.testing.expect(cr.data.len <= buf.len + 16);

    datasets.fillSineNoisy(&buf);
    const cs = try engine.compressRaw(allocator, &buf, DEFAULT_LR);
    defer allocator.free(cs.data);
    const ds = try engine.decompressRaw(allocator, cs.data, buf.len, DEFAULT_LR);
    defer allocator.free(ds);
    try std.testing.expectEqualSlices(u8, &buf, ds);
    try std.testing.expect(cs.data.len < buf.len * 3 / 4);

    datasets.fillLogisticNoisy(&buf);
    const cl = try engine.compressRaw(allocator, &buf, DEFAULT_LR);
    defer allocator.free(cl.data);
    const dl = try engine.decompressRaw(allocator, cl.data, buf.len, DEFAULT_LR);
    defer allocator.free(dl);
    try std.testing.expectEqualSlices(u8, &buf, dl);
    try std.testing.expect(cl.data.len < buf.len * 3 / 4);

    try datasets.fillXor3Noisy(allocator, &buf);
    const cx = try engine.compressRaw(allocator, &buf, DEFAULT_LR);
    defer allocator.free(cx.data);
    const dx = try engine.decompressRaw(allocator, cx.data, buf.len, DEFAULT_LR);
    defer allocator.free(dx);
    try std.testing.expectEqualSlices(u8, &buf, dx);
    try std.testing.expect(cx.data.len < buf.len * 3 / 5);

    var buf2k: [2048]u8 = undefined;
    datasets.fillTextXor13(&buf2k);
    const ct = try engine.compressRaw(allocator, &buf2k, DEFAULT_LR);
    defer allocator.free(ct.data);
    const dt = try engine.decompressRaw(allocator, ct.data, buf2k.len, DEFAULT_LR);
    defer allocator.free(dt);
    try std.testing.expectEqualSlices(u8, &buf2k, dt);
    try std.testing.expect(ct.data.len < buf2k.len / 2);
}

test "v7 contenedor EML6 chunked, auto-store y deteccion CRC32" {
    const allocator = std.testing.allocator;
    var mixed: [1024]u8 = undefined;
    datasets.fillRandom(mixed[0..512], 1234);
    datasets.fillSineNoisy(mixed[512..1024]);

    const packed_ok = try engine.packEml6(allocator, &mixed, "prueba_señal.bin", 512, true, DEFAULT_LR);
    defer allocator.free(packed_ok);

    const unpacked = try engine.unpackEml6(allocator, packed_ok, DEFAULT_LR);
    defer allocator.free(unpacked.data);
    defer allocator.free(unpacked.filename);

    try std.testing.expect(unpacked.crc_ok);
    try std.testing.expectEqualStrings("prueba_señal.bin", unpacked.filename);
    try std.testing.expectEqualSlices(u8, &mixed, unpacked.data);
    try std.testing.expect(packed_ok.len < mixed.len);

    var corrupted = try allocator.dupe(u8, packed_ok);
    defer allocator.free(corrupted);
    corrupted[17] ^= 0xFF;
    const bad = try engine.unpackEml6(allocator, corrupted, DEFAULT_LR);
    defer allocator.free(bad.data);
    defer allocator.free(bad.filename);
    try std.testing.expect(!bad.crc_ok);
}
