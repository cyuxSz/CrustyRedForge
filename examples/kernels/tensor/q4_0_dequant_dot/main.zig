const std = @import("std");

inline fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn q4Dot(frame: []const u8) f32 {
    const n_blocks = frame.len / 52;
    var total: f64 = 0.0;
    for (0..n_blocks) |b| {
        const blk = frame[b * 52 .. b * 52 + 52];
        const d_w = f16ToF32(std.mem.readInt(u16, blk[0..2], .little));
        const d_x = f16ToF32(std.mem.readInt(u16, blk[18..20], .little));
        if (!std.math.isFinite(d_w) or !std.math.isFinite(d_x)) continue;
        var isum: i32 = 0;
        for (0..16) |j| {
            const byte = blk[2 + j];
            const w_lo: i32 = @as(i32, byte & 0x0F) - 8;
            const w_hi: i32 = @as(i32, byte >> 4) - 8;
            const x_lo: i32 = @as(i8, @bitCast(blk[20 + j]));
            const x_hi: i32 = @as(i8, @bitCast(blk[36 + j]));
            isum +%= w_lo *% x_lo +% w_hi *% x_hi;
        }
        total += @as(f64, d_w * d_x) * @as(f64, @floatFromInt(isum));
    }
    return @floatCast(total);
}

fn readFrame(reader: anytype, payload: *std.ArrayList(u8)) !bool {
    var hdr: [4]u8 = undefined;
    const n = try reader.readAll(&hdr);
    if (n == 0) return false;
    if (n < hdr.len) return error.EndOfStream;
    try payload.resize(std.mem.readInt(u32, &hdr, .little));
    try reader.readNoEof(payload.items);
    return true;
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const alloc = gpa.allocator();

    var br = std.io.bufferedReaderSize(65536, std.io.getStdIn().reader());
    const reader = br.reader();
    const stdout_w = std.io.getStdOut().writer();
    var bw = std.io.BufferedWriter(65536, @TypeOf(stdout_w)){ .unbuffered_writer = stdout_w };
    const writer = bw.writer();

    var payload = std.ArrayList(u8).init(alloc);
    defer payload.deinit();

    while (true) {
        const more = readFrame(reader, &payload) catch |err| {
            try bw.flush();
            return err;
        };
        if (!more) break;
        const val = q4Dot(payload.items);
        var out: [8]u8 = undefined;
        std.mem.writeInt(u32, out[0..4], 4, .little);
        std.mem.writeInt(u32, out[4..8], @bitCast(val), .little);
        try writer.writeAll(&out);
    }
    try bw.flush();
}
