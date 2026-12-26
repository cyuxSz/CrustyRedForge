const std = @import("std");

const K: usize = 4;

fn moeTopK(frame: []const u8) [K * 2]f32 {
    var out = [_]f32{0.0} ** (K * 2);
    if (frame.len < 4) return out;
    const raw_len = (frame.len - 4) / 4;
    const n = @min(raw_len, 256);
    if (n == 0) return out;

    var top_v = [_]f32{-std.math.inf(f32)} ** K;
    var top_i = [_]u32{std.math.maxInt(u32)} ** K;

    for (0..n) |idx| {
        const off = 4 + idx * 4;
        const bits = std.mem.readInt(u32, frame[off..][0..4], .little);
        const raw: f32 = @bitCast(bits);
        const v: f32 = if (std.math.isFinite(raw)) std.math.clamp(raw, -80.0, 80.0) else -80.0;
        const uidx: u32 = @intCast(idx);
        if (v > top_v[K - 1] or (v == top_v[K - 1] and uidx < top_i[K - 1])) {
            var pos: usize = K - 1;
            while (pos > 0 and (v > top_v[pos - 1] or (v == top_v[pos - 1] and uidx < top_i[pos - 1]))) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                pos -= 1;
            }
            top_v[pos] = v;
            top_i[pos] = uidx;
        }
    }

    const take = @min(n, K);
    const max_v = top_v[0];
    var sum_exp: f32 = 0.0;
    var exps = [_]f32{0.0} ** K;
    for (0..take) |i| {
        out[i] = @floatFromInt(top_i[i]);
        const e = @exp(top_v[i] - max_v);
        exps[i] = e;
        sum_exp += e;
    }
    if (sum_exp > 0.0) {
        const inv = 1.0 / sum_exp;
        for (0..take) |i| {
            out[K + i] = exps[i] * inv;
        }
    }
    return out;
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

    var out_buf: [4 + K * 8]u8 = undefined;
    std.mem.writeInt(u32, out_buf[0..4], K * 8, .little);
    while (true) {
        const more = readFrame(reader, &payload) catch |err| {
            try bw.flush();
            return err;
        };
        if (!more) break;
        const res = moeTopK(payload.items);
        for (0..K * 2) |i| {
            std.mem.writeInt(u32, out_buf[4 + i * 4 ..][0..4], @bitCast(res[i]), .little);
        }
        try writer.writeAll(&out_buf);
    }
    try bw.flush();
}
