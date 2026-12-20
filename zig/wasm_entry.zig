// ============================================================================
// wasm_entry.zig — Interfaz WASM Zero-GC (modo punteros + Arena fija)
//
// Compila entropy_ml_v6.zig directamente a WebAssembly freestanding (Zig 0.17.1).
// Sin garbage collector, sin libc, memoria lineal controlada con fugas=0.
// ============================================================================

const std = @import("std");
const eml = @import("entropy_ml_v6.zig");

// Arena estatica de 28 MB para tablas del modelo (CM O0-O5 + 2-slot match + MLP)
// y buffers de trabajo por bloque (streaming/chunked desde JS).
const ARENA_SIZE: usize = 28 * 1024 * 1024;
var arena_buf: [ARENA_SIZE]u8 align(16) = undefined;
var arena_offset: usize = 0;

// Region separada para intercambio de punteros desde JS (hasta 2 MB por bloque)
const IO_BUF_SIZE: usize = 2 * 1024 * 1024;
var io_in_buf: [IO_BUF_SIZE]u8 align(16) = undefined;
var io_out_buf: [IO_BUF_SIZE]u8 align(16) = undefined;

var last_avg_w: [eml.N_EXP]f32 = .{ 0.2, 0.2, 0.2, 0.2, 0.2 };
var last_trace: [eml.TRACE_POINTS][eml.N_EXP]f32 = undefined;
var last_error_code: u32 = 0;
var peak_arena_used: usize = 0;

fn bumpAlloc(_: *anyopaque, len: usize, alignment: std.mem.Alignment, _: usize) ?[*]u8 {
    const align_bytes = alignment.toByteUnits();
    const mask = align_bytes - 1;
    const aligned = (arena_offset + mask) & ~mask;
    if (aligned + len > ARENA_SIZE) return null;
    arena_offset = aligned + len;
    if (arena_offset > peak_arena_used) peak_arena_used = arena_offset;
    return arena_buf[aligned..].ptr;
}

fn bumpResize(_: *anyopaque, buf: []u8, _: std.mem.Alignment, new_len: usize, _: usize) bool {
    const buf_end = @intFromPtr(buf.ptr) + buf.len;
    const arena_cur = @intFromPtr(&arena_buf) + arena_offset;
    if (buf_end == arena_cur) {
        const base = @intFromPtr(&arena_buf);
        const start = @intFromPtr(buf.ptr) - base;
        if (start + new_len <= ARENA_SIZE) {
            arena_offset = start + new_len;
            if (arena_offset > peak_arena_used) peak_arena_used = arena_offset;
            return true;
        }
    }
    return new_len <= buf.len;
}

fn bumpRemap(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize, _: usize) ?[*]u8 {
    return null;
}

fn bumpFree(_: *anyopaque, buf: []u8, _: std.mem.Alignment, _: usize) void {
    const buf_end = @intFromPtr(buf.ptr) + buf.len;
    const arena_cur = @intFromPtr(&arena_buf) + arena_offset;
    if (buf_end == arena_cur) {
        const base = @intFromPtr(&arena_buf);
        arena_offset = @intFromPtr(buf.ptr) - base;
    }
}

const arena_vtable = std.mem.Allocator.VTable{
    .alloc = bumpAlloc,
    .resize = bumpResize,
    .remap = bumpRemap,
    .free = bumpFree,
};

var dummy_ctx: u8 = 0;

inline fn getAllocator() std.mem.Allocator {
    return .{
        .ptr = &dummy_ctx,
        .vtable = &arena_vtable,
    };
}

// ----------------------------------------------------------------------------
// API Exportada a JavaScript / TypeScript (modo punteros, zero-alloc)
// ----------------------------------------------------------------------------
export fn eml_version() u32 {
    return 6;
}

export fn eml_in_ptr() [*]u8 {
    return &io_in_buf;
}

export fn eml_out_ptr() [*]u8 {
    return &io_out_buf;
}

export fn eml_io_capacity() usize {
    return IO_BUF_SIZE;
}

export fn eml_arena_reset() void {
    arena_offset = 0;
    last_error_code = 0;
}

export fn eml_arena_used() usize {
    return arena_offset;
}

export fn eml_arena_peak() usize {
    return peak_arena_used;
}

export fn eml_arena_capacity() usize {
    return ARENA_SIZE;
}

export fn eml_last_error() u32 {
    return last_error_code;
}

export fn eml_avg_weights_ptr() [*]const f32 {
    return &last_avg_w;
}

export fn eml_trace_ptr() [*]const f32 {
    return @ptrCast(&last_trace);
}

export fn eml_trace_points() usize {
    return eml.TRACE_POINTS;
}

export fn eml_num_experts() usize {
    return eml.N_EXP;
}

export fn eml_default_lr() f32 {
    return eml.DEFAULT_LR;
}

// Calcula CRC32 (ISO-HDLC) sobre io_in_buf[0..len] usando el mismo algoritmo que Zig nativo
export fn eml_crc32(len: usize) u32 {
    if (len > IO_BUF_SIZE) {
        last_error_code = 1;
        return 0;
    }
    return eml.crc32(io_in_buf[0..len]);
}

// Comprime io_in_buf[0..in_len] -> io_out_buf[0..out_len]
// Retorna numero de bytes comprimidos (0 si hubo error; ver eml_last_error())
export fn eml_compress(in_len: usize, lr: f32, record_trace: u32) usize {
    arena_offset = 0;
    last_error_code = 0;

    if (in_len > IO_BUF_SIZE) {
        last_error_code = 1;
        return 0;
    }
    const alloc = getAllocator();
    const input = io_in_buf[0..in_len];
    const trace_ptr: ?*[eml.TRACE_POINTS][eml.N_EXP]f32 = if (record_trace != 0) &last_trace else null;

    const res = eml.compressRawWithTrace(alloc, input, lr, trace_ptr) catch {
        last_error_code = 2;
        arena_offset = 0;
        return 0;
    };
    if (res.data.len > IO_BUF_SIZE) {
        last_error_code = 3;
        arena_offset = 0;
        return 0;
    }
    @memcpy(io_out_buf[0..res.data.len], res.data);
    for (0..eml.N_EXP) |i| {
        last_avg_w[i] = @floatCast(res.avg_w[i]);
    }
    arena_offset = 0;
    return res.data.len;
}

// Descomprime io_in_buf[0..comp_len] -> io_out_buf[0..orig_len]
// Retorna orig_len si tuvo exito, o 0 si hubo error (ver eml_last_error()).
export fn eml_decompress(comp_len: usize, orig_len: usize, lr: f32) usize {
    arena_offset = 0;
    last_error_code = 0;

    if (comp_len > IO_BUF_SIZE or orig_len > IO_BUF_SIZE) {
        last_error_code = 1;
        return 0;
    }
    if (orig_len == 0) return 0;

    const alloc = getAllocator();
    const comp = io_in_buf[0..comp_len];
    const restored = eml.decompressRaw(alloc, comp, orig_len, lr) catch {
        last_error_code = 2;
        arena_offset = 0;
        return 0;
    };
    @memcpy(io_out_buf[0..orig_len], restored);
    arena_offset = 0;
    return orig_len;
}

// Genera uno de los datasets hostiles directamente en io_in_buf[0..len]
export fn eml_gen_dataset(dataset_id: u32, len: usize) usize {
    arena_offset = 0;
    last_error_code = 0;
    if (len > IO_BUF_SIZE) {
        last_error_code = 1;
        return 0;
    }
    const buf = io_in_buf[0..len];
    const alloc = getAllocator();

    switch (dataset_id) {
        0 => eml.fillRandom(buf, 0xA5A5A5A5A5A5A5A5),
        1 => eml.fillLcg32(buf),
        2 => eml.fillXorshift32(buf),
        3 => eml.fillSineNoisy(buf),
        4 => eml.fillMultiToneNoisy(buf),
        5 => eml.fillLogisticNoisy(buf),
        6 => eml.fillHenonNoisy(buf),
        7 => eml.fillXor3Noisy(alloc, buf) catch {
            last_error_code = 2;
            arena_offset = 0;
            return 0;
        },
        8 => eml.fillLcg16Noisy(buf),
        9 => eml.fillLfsr15(buf),
        10 => {
            const half = len / 2;
            eml.fillRandom(buf[0..half], 777);
            eml.fillXor3Noisy(alloc, buf[half..]) catch {
                last_error_code = 2;
                arena_offset = 0;
                return 0;
            };
        },
        11 => eml.fillTextXor13(buf),
        else => {
            last_error_code = 4;
            arena_offset = 0;
            return 0;
        },
    }
    arena_offset = 0;
    return len;
}
