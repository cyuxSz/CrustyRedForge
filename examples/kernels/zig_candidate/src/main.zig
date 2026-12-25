const std = @import("std");

// Bit-exact Zig 0.14 reference kernel matching examples/kernels/rust_baseline/src/main.rs.
// Passes Gate 1 under ReleaseSafe (bounds/overflow traps) and Gate 2 under ReleaseFast.

fn processFrame(frame: []const u8, out: *[24]u8) void {
    var count: u64 = 0;
    var sum: u64 = 0;
    var hash: u64 = 0xCBF29CE484222325;
    const max_u64: u64 = std.math.maxInt(u64);

    var pos: usize = 0;
    while (pos < frame.len) {
        var end: usize = pos;
        while (end < frame.len and frame[end] != ';' and frame[end] != '\n') : (end += 1) {}
        if (end > pos) {
            const rec = frame[pos..end];
            if (std.mem.indexOfScalar(u8, rec, '=')) |eq| {
                if (eq > 0) {
                    count +%= 1;
                    for (rec[0..eq]) |b| {
                        hash ^= @as(u64, b);
                        hash *%= 0x00000100000001B3;
                    }
                    const val = rec[eq + 1 ..];
                    if (val.len > 0) {
                        var acc: u64 = 0;
                        var ok: bool = true;
                        for (val) |c| {
                            if (c < '0' or c > '9') {
                                ok = false;
                                break;
                            }
                            const d: u64 = @as(u64, c - '0');
                            if (acc > (max_u64 - d) / 10) {
                                ok = false;
                                break;
                            }
                            acc = acc * 10 + d;
                        }
                        if (ok) {
                            sum +%= acc;
                        }
                    }
                }
            }
        }
        pos = end + 1;
    }

    std.mem.writeInt(u64, out[0..8], count, .little);
    std.mem.writeInt(u64, out[8..16], sum, .little);
    std.mem.writeInt(u64, out[16..24], hash, .little);
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const stdout_w = std.io.getStdOut().writer();
    var br = std.io.bufferedReaderSize(65536, std.io.getStdIn().reader());
    var bw = std.io.BufferedWriter(65536, @TypeOf(stdout_w)){ .unbuffered_writer = stdout_w };
    const reader = br.reader();
    const writer = bw.writer();

    var frame = try std.ArrayList(u8).initCapacity(allocator, 4096);
    defer frame.deinit();

    var len_buf: [4]u8 = undefined;
    var out_frame: [28]u8 = undefined;
    std.mem.writeInt(u32, out_frame[0..4], 24, .little);

    while (true) {
        const n = try reader.readAtLeast(&len_buf, 4);
        if (n == 0) break;
        if (n < 4) return error.UnexpectedEof;
        const len: usize = @as(usize, std.mem.readInt(u32, &len_buf, .little));
        try frame.resize(len);
        if (len > 0) {
            try reader.readNoEof(frame.items);
        }
        processFrame(frame.items, out_frame[4..28]);
        try writer.writeAll(&out_frame);
    }

    try bw.flush();
}
