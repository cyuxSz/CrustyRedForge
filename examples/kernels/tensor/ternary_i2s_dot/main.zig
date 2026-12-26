const std = @import("std");

const I2S_LUT: [256][4]i8 = blk: {
    @setEvalBranchQuota(4000);
    var lut: [256][4]i8 = undefined;
    for (0..256) |b| {
        const bu: u8 = @intCast(b);
        for (0..4) |lane| {
            const sh: u3 = @intCast(lane * 2);
            const code = (bu >> sh) & 3;
            lut[b][lane] = if (code == 0) -1 else if (code == 2) 1 else 0;
        }
    }
    break :blk lut;
};

fn ternaryI2sDot(frame: []const u8) i32 {
    const n_quads = frame.len / 5;
    if (n_quads == 0) return 0;
    const packed_w = frame[0..n_quads];
    const acts = frame[n_quads .. n_quads * 5];
    var a0: i32 = 0;
    var a1: i32 = 0;
    var a2: i32 = 0;
    var a3: i32 = 0;
    for (0..n_quads) |q| {
        const w = I2S_LUT[packed_w[q]];
        const base = q * 4;
        a0 +%= @as(i32, w[0]) *% @as(i32, @as(i8, @bitCast(acts[base])));
        a1 +%= @as(i32, w[1]) *% @as(i32, @as(i8, @bitCast(acts[base + 1])));
        a2 +%= @as(i32, w[2]) *% @as(i32, @as(i8, @bitCast(acts[base + 2])));
        a3 +%= @as(i32, w[3]) *% @as(i32, @as(i8, @bitCast(acts[base + 3])));
    }
    return (a0 +% a1) +% (a2 +% a3);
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
        const dot = ternaryI2sDot(payload.items);
        var out: [8]u8 = undefined;
        std.mem.writeInt(u32, out[0..4], 4, .little);
        std.mem.writeInt(i32, out[4..8], dot, .little);
        try writer.writeAll(&out);
    }
    try bw.flush();
}
