// ============================================================================
// coder.zig — Codificador aritmetico binario exacto (32-bit E1/E2/E3)
//             + contenedor .eml6 (chunked, CRC32 ISO-HDLC, auto-store)
// ============================================================================

const std = @import("std");
const common = @import("common.zig");

const AC_TOP: u32 = 0xFFFFFFFF;
const AC_HALF: u32 = 0x80000000;
const AC_Q1: u32 = 0x40000000;
const AC_Q3: u32 = 0xC0000000;

pub const MAGIC = "EML6";
pub const FLAG_STORED: u8 = 0x01;
pub const FLAG_HAS_CRC: u8 = 0x02;
pub const FLAG_CHUNKED: u8 = 0x04;
pub const DEFAULT_CHUNK_SIZE: u32 = 32768;
pub const EML6_HEADER_BASE: usize = 23;

pub const ArithEncoder = struct {
    low: u32 = 0,
    high: u32 = AC_TOP,
    pending: u64 = 0,
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    cur_out: u8 = 0,
    bit_pos: u4 = 0,

    inline fn putBit(self: *ArithEncoder, bit: u1) !void {
        self.cur_out = (self.cur_out << 1) | @as(u8, bit);
        self.bit_pos += 1;
        if (self.bit_pos == 8) {
            try self.out.append(self.allocator, self.cur_out);
            self.cur_out = 0;
            self.bit_pos = 0;
        }
    }

    inline fn emit(self: *ArithEncoder, bit: u1) !void {
        try self.putBit(bit);
        const inv: u1 = 1 - bit;
        while (self.pending > 0) {
            try self.putBit(inv);
            self.pending -= 1;
        }
    }

    pub inline fn encodeBit(self: *ArithEncoder, bit: u1, p12: u16) !void {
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

    pub fn finish(self: *ArithEncoder) !void {
        self.pending += 1;
        if (self.low < AC_Q1) try self.emit(0) else try self.emit(1);
        if (self.bit_pos > 0) {
            const shifted = self.cur_out << @as(u3, @intCast(8 - self.bit_pos));
            try self.out.append(self.allocator, shifted);
        }
    }
};

pub const ArithDecoder = struct {
    low: u32 = 0,
    high: u32 = AC_TOP,
    value: u32 = 0,
    data: []const u8,
    byte_pos: usize = 0,
    bit_pos: u4 = 0,

    pub fn init(data: []const u8) ArithDecoder {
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

    pub inline fn decodeBit(self: *ArithDecoder, p12: u16) u1 {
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
// Contenedor .eml6 (chunked + CRC32 + nombre UTF-8 + auto-store fallback)
// ----------------------------------------------------------------------------
pub const UnpackedEml6 = struct {
    data: []u8,
    filename: []u8,
    crc_ok: bool,
};

pub fn packEml6(
    comptime compressFn: anytype,
    allocator: std.mem.Allocator,
    input: []const u8,
    filename: []const u8,
    chunk_size: u32,
    auto_store: bool,
    lr: f32,
) ![]u8 {
    const cs: usize = if (chunk_size == 0) DEFAULT_CHUNK_SIZE else chunk_size;
    const safe_name = if (filename.len > 1024) filename[0..1024] else filename;
    const file_crc = common.crc32(input);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var hdr: [EML6_HEADER_BASE]u8 = undefined;
    @memcpy(hdr[0..4], MAGIC);
    hdr[4] = FLAG_HAS_CRC | FLAG_CHUNKED;
    std.mem.writeInt(u32, hdr[5..9], @intCast(cs), .little);
    std.mem.writeInt(u64, hdr[9..17], @intCast(input.len), .little);
    std.mem.writeInt(u32, hdr[17..21], file_crc, .little);
    std.mem.writeInt(u16, hdr[21..23], @intCast(safe_name.len), .little);

    try out.appendSlice(allocator, &hdr);
    try out.appendSlice(allocator, safe_name);

    var off: usize = 0;
    while (off < input.len) {
        const end = @min(off + cs, input.len);
        const block = input[off..end];
        const res = try compressFn(allocator, block, lr);
        defer allocator.free(res.data);

        const use_raw = auto_store and res.data.len >= block.len;
        const payload = if (use_raw) block else res.data;
        var bh: [5]u8 = undefined;
        bh[0] = if (use_raw) FLAG_STORED else 0;
        std.mem.writeInt(u32, bh[1..5], @intCast(payload.len), .little);
        try out.appendSlice(allocator, &bh);
        try out.appendSlice(allocator, payload);
        off = end;
    }

    return out.toOwnedSlice(allocator);
}

pub fn unpackEml6(
    comptime decompressFn: anytype,
    allocator: std.mem.Allocator,
    packed_data: []const u8,
    lr: f32,
) !UnpackedEml6 {
    if (packed_data.len < EML6_HEADER_BASE or !std.mem.eql(u8, packed_data[0..4], MAGIC)) {
        return error.InvalidHeader;
    }
    const flags = packed_data[4];
    const chunk_size: usize = std.mem.readInt(u32, packed_data[5..9], .little);
    const orig_len: usize = @intCast(std.mem.readInt(u64, packed_data[9..17], .little));
    const expected_crc = std.mem.readInt(u32, packed_data[17..21], .little);
    const name_len: usize = std.mem.readInt(u16, packed_data[21..23], .little);

    if (packed_data.len < EML6_HEADER_BASE + name_len) return error.TruncatedHeader;
    const filename = try allocator.dupe(u8, packed_data[EML6_HEADER_BASE .. EML6_HEADER_BASE + name_len]);
    errdefer allocator.free(filename);

    var out = try allocator.alloc(u8, orig_len);
    errdefer allocator.free(out);

    var cursor: usize = EML6_HEADER_BASE + name_len;
    if ((flags & FLAG_CHUNKED) == 0) {
        if (packed_data.len < cursor + 4) return error.TruncatedBlock;
        const payload_len: usize = std.mem.readInt(u32, packed_data[cursor..][0..4], .little);
        cursor += 4;
        if (packed_data.len < cursor + payload_len) return error.TruncatedBlock;
        const payload = packed_data[cursor .. cursor + payload_len];
        if ((flags & FLAG_STORED) != 0) {
            if (payload.len != orig_len) return error.CorruptedSize;
            @memcpy(out, payload);
        } else {
            const dec = try decompressFn(allocator, payload, orig_len, lr);
            defer allocator.free(dec);
            @memcpy(out, dec);
        }
    } else {
        var written: usize = 0;
        const cs: usize = if (chunk_size == 0) DEFAULT_CHUNK_SIZE else chunk_size;
        while (written < orig_len) {
            if (packed_data.len < cursor + 5) return error.TruncatedBlock;
            const bflags = packed_data[cursor];
            const payload_len: usize = std.mem.readInt(u32, packed_data[cursor + 1 ..][0..4], .little);
            cursor += 5;
            if (packed_data.len < cursor + payload_len) return error.TruncatedBlock;
            const payload = packed_data[cursor .. cursor + payload_len];
            cursor += payload_len;

            const block_orig_len = @min(cs, orig_len - written);
            if ((bflags & FLAG_STORED) != 0) {
                if (payload.len != block_orig_len) return error.CorruptedSize;
                @memcpy(out[written .. written + block_orig_len], payload);
            } else {
                const dec = try decompressFn(allocator, payload, block_orig_len, lr);
                defer allocator.free(dec);
                @memcpy(out[written .. written + block_orig_len], dec);
            }
            written += block_orig_len;
        }
    }

    const crc_ok = if ((flags & FLAG_HAS_CRC) != 0) (common.crc32(out) == expected_crc) else true;
    return .{ .data = out, .filename = filename, .crc_ok = crc_ok };
}
