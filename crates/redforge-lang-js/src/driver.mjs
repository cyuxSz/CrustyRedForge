// Runs one JavaScript kernel for `redforge js` and prints what it did (experimental).
//
//   node driver.mjs <kernel.mjs> < job.json
//
// `verify` prints one line per call with an exact encoding of the result, so two kernels are
// equivalent only if their output is byte-identical. `bench` prints one JSON object with the
// timings of this process: loading, the first pass, and calls made once the code is hot.
import { createHash } from "node:crypto";
import { readFileSync, writeSync } from "node:fs";
import { pathToFileURL } from "node:url";

// Taken before the kernel is loaded, so nothing it does can change how it is measured.
const now = performance.now.bind(performance);
const cpuUsage = process.cpuUsage.bind(process);
const resourceUsage = process.resourceUsage.bind(process);
const collectGarbage = globalThis.gc;
const { parse, stringify } = JSON;

const BUILT_INS = [
  Object, Function, Array, String, Number, Boolean, Symbol, Map, Set, WeakMap, WeakSet, RegExp,
  Error, Promise, JSON, Math, Reflect, Intl, ArrayBuffer, Uint8Array, Uint16Array, Uint32Array,
].flatMap((b) => (b.prototype ? [b, b.prototype] : [b]));
const builtInState = () =>
  BUILT_INS.flatMap((o) =>
    Reflect.ownKeys(o).flatMap((k) => {
      const d = Reflect.getOwnPropertyDescriptor(o, k);
      return [k, d.value, d.get, d.set];
    }),
  );
const pristine = builtInState();

function fail(message) {
  writeSync(2, `${message}\n`);
  process.exit(2);
}

/** Text that tells apart every value a kernel may return, including what JSON would lose. */
function encode(value, depth = 0) {
  if (depth > 64) fail("the kernel returned a value that is cyclic or nested too deeply");
  switch (typeof value) {
    case "string":
      return stringify(value);
    case "number":
      return Object.is(value, -0) ? "-0" : String(value);
    case "boolean":
    case "undefined":
      return String(value);
    case "bigint":
      return `${value}n`;
    case "object": {
      if (value === null) return "null";
      const list = (items) => Array.from(items, (v) => encode(v, depth + 1)).join(",");
      if (Array.isArray(value)) return `[${list(value)}]`;
      if (value instanceof Map) return `Map{${list(value)}}`;
      if (value instanceof Set) return `Set{${list(value)}}`;
      const proto = Object.getPrototypeOf(value);
      if (proto === Object.prototype || proto === null) {
        const fields = Object.keys(value).map((k) => `${stringify(k)}:${encode(value[k], depth + 1)}`);
        return `{${fields.join(",")}}`;
      }
    }
  }
  if (typeof value?.then === "function") return fail("the kernel must be synchronous");
  return fail("a kernel may only return plain data: text, numbers, arrays, objects, Map and Set");
}

const kernelPath = process.argv[2];
// JSON written elsewhere cannot carry half of a surrogate pair, so U+E000 stands for one.
const job = parse(readFileSync(0, "utf8"), (_, value) =>
  typeof value === "string" ? value.replaceAll("\uE000", "\uD800") : value,
);

/** Replaces `"$name"` by the shared value of that name: the same object on every call. */
const isShared = (arg) =>
  typeof arg === "string" && arg[0] === "$" && Object.hasOwn(job.shared, arg.slice(1));
const resolve = (cases) =>
  cases.map((args) => args.map((arg) => (isShared(arg) ? job.shared[arg.slice(1)] : arg)));

const loadStart = now();
const kernel = (await import(pathToFileURL(kernelPath).href)).default;
const loadMs = now() - loadStart;
if (typeof kernel !== "function") fail("the kernel must have a function as its default export");

function call(args) {
  try {
    return encode(kernel(...args));
  } catch (error) {
    // Only the kind of error: engines put variable names in the message.
    return `throws ${error?.constructor?.name ?? typeof error}`;
  }
}

/** Edits the shared data the way a page would, to catch kernels that answer from a stale cache. */
function editShared(value, position = 0) {
  if (Array.isArray(value)) {
    if (value.length > 0) value.push(structuredClone(value[0]));
    value.slice(0, 5).forEach((item, position) => editShared(item, position));
  } else if (value !== null && typeof value === "object") {
    for (const key of Object.keys(value)) {
      // Adding text alone would go unnoticed by a kernel that looks for words.
      if (typeof value[key] === "string") value[key] = position === 0 ? `${value[key]} edited` : "";
      else editShared(value[key]);
    }
  }
}

function verify() {
  const lines = [];
  const run = (cases) => {
    const resolved = resolve(cases);
    resolved.forEach((args, i) => {
      const result = call(args);
      // Arguments are part of the behavior: a kernel that sorts its input in place changes them.
      const after = args.filter((_, k) => !isShared(cases[i][k])).map((a) => encode(a));
      lines.push(`${result}\t${after.join("\t")}\n`);
    });
  };
  run(job.cases);
  if (!job.sharedIsImmutable && Object.keys(job.shared).length > 0) {
    editShared(job.shared);
    run(job.cases.slice(0, job.originalCases));
  }
  lines.push(`shared ${encode(job.shared)}\n`);
  return lines.join("");
}

function bench() {
  const original = resolve(job.cases);
  const warmUp = resolve(job.warmUp);
  const sample = resolve(job.sample);
  const results = new Array(sample.length);
  let sink = 0;
  const pass = (cases) => {
    for (const args of cases) {
      const r = kernel(...args);
      sink += typeof r === "string" || Array.isArray(r) ? r.length : 1;
    }
  };

  const firstStart = now();
  pass(original);
  const firstMs = now() - firstStart;

  const warmStart = now();
  let passes = 0;
  while (passes < 3 || now() - warmStart < job.warmUpMs) {
    pass(warmUp);
    passes += 1;
  }

  // Inputs the kernel has not seen, so remembering answers does not pass for being fast.
  collectGarbage?.();
  const cpuStart = cpuUsage();
  const sampleStart = now();
  for (let i = 0; i < sample.length; i += 1) results[i] = kernel(...sample[i]);
  const warmMs = now() - sampleStart;
  const cpu = cpuUsage(cpuStart);

  const hash = createHash("sha256");
  for (const r of results) hash.update(`${encode(r)}\n`);
  return `${stringify({
    load_ms: loadMs,
    first_ms: firstMs,
    warm_ms: warmMs,
    cpu_ms: (cpu.user + cpu.system) / 1000,
    peak_rss_kb: resourceUsage().maxRSS,
    warm_up_passes: passes,
    sha256: hash.digest("hex"),
    sink,
  })}\n`;
}

const output = job.mode === "bench" ? bench() : verify();
const after = builtInState();
if (after.length !== pristine.length || after.some((v, i) => !Object.is(v, pristine[i]))) {
  fail("the kernel changes built-in objects, which would affect the whole page");
}
for (let rest = Buffer.from(output); rest.length > 0; ) rest = rest.subarray(writeSync(1, rest));
