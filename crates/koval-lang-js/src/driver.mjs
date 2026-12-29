// Runs one JavaScript kernel for `koval js` and prints what it did (experimental).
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
const exit = process.exit.bind(process);
const { parse, stringify } = JSON;
const { is, keys, hasOwn, getPrototypeOf, prototype: objectPrototype } = Object;
const { ownKeys, getOwnPropertyDescriptor } = Reflect;
const { isArray } = Array;
// Turns a method into a function that no longer looks anything up when it is called.
const unbound = (method) => Function.prototype.call.bind(method);
const mapForEach = unbound(Map.prototype.forEach);
const setForEach = unbound(Set.prototype.forEach);
const symbolText = unbound(Symbol.prototype.toString);

const BUILT_INS = [
  Object, Function, Array, String, Number, Boolean, Symbol, Map, Set, WeakMap, WeakSet, RegExp,
  Error, Promise, JSON, Math, Reflect, Intl, ArrayBuffer, Uint8Array, Uint16Array, Uint32Array,
].flatMap((b) => (b.prototype ? [b, b.prototype] : [b]));
BUILT_INS.push(getPrototypeOf([][Symbol.iterator]()), getPrototypeOf(Uint8Array.prototype));

// From here on, code that runs after the kernel uses plain loops and the names above only.
function builtInState() {
  const state = [];
  let n = 0;
  for (let i = 0; i < BUILT_INS.length; i += 1) {
    const names = ownKeys(BUILT_INS[i]);
    for (let k = 0; k < names.length; k += 1) {
      const d = getOwnPropertyDescriptor(BUILT_INS[i], names[k]);
      state[n] = names[k];
      state[n + 1] = d.value;
      state[n + 2] = d.get;
      state[n + 3] = d.set;
      n += 4;
    }
  }
  return state;
}
const pristine = builtInState();
function checkBuiltIns() {
  const state = builtInState();
  let same = state.length === pristine.length;
  for (let i = 0; same && i < state.length; i += 1) same = is(state[i], pristine[i]);
  if (!same) fail("the kernel changes built-in objects, which would affect the whole page");
}

function fail(message) {
  writeSync(2, `${message}\n`);
  exit(2);
}

/** Text that tells apart every value a kernel may return, including what JSON would lose. */
function encode(value, depth = 0) {
  if (depth > 64) fail("the kernel returned a value that is cyclic or nested too deeply");
  switch (typeof value) {
    case "string":
      return stringify(value);
    case "number":
      return is(value, -0) ? "-0" : `${value}`;
    case "boolean":
    case "undefined":
      return `${value}`;
    case "bigint":
      return `${value}n`;
    case "object": {
      if (value === null) return "null";
      let text = "";
      const add = (item) => {
        text += text === "" ? item : `,${item}`;
      };
      if (isArray(value)) {
        for (let i = 0; i < value.length; i += 1) {
          add(hasOwn(value, i) ? encode(value[i], depth + 1) : "<hole>");
        }
        return `[${text}]`;
      }
      if (value instanceof Map) {
        mapForEach(value, (v, k) => add(`[${encode(k, depth + 1)},${encode(v, depth + 1)}]`));
        return `Map{${text}}`;
      }
      if (value instanceof Set) {
        setForEach(value, (v) => add(encode(v, depth + 1)));
        return `Set{${text}}`;
      }
      const proto = getPrototypeOf(value);
      if (proto === objectPrototype || proto === null) {
        const names = keys(value);
        for (let i = 0; i < names.length; i += 1) {
          add(`${stringify(names[i])}:${encode(value[names[i]], depth + 1)}`);
        }
        return `{${text}}`;
      }
    }
  }
  if (typeof value?.then === "function") return fail("the kernel must be synchronous");
  return fail("a kernel may only return plain data: text, numbers, arrays, objects, Map and Set");
}

const kernelPath = process.argv[2];
const job = parse(readFileSync(0, "utf8"));

/** Replaces `"$name"` by the shared value of that name: the same object on every call. */
const isShared = (arg) =>
  typeof arg === "string" && arg[0] === "$" && Object.hasOwn(job.shared, arg.slice(1));
const resolve = (cases) =>
  cases.map((args) => args.map((arg) => (isShared(arg) ? job.shared[arg.slice(1)] : arg)));

// Only generated text uses the escapes written by mutate.
function decodeFuzzed(value) {
  if (typeof value === "string" && !isShared(value)) {
    return value.replace(/\uE000([\uE000s])/g, (_, tag) => (tag === "s" ? "\uD800" : "\uE000"));
  }
  if (value !== null && typeof value === "object") {
    for (const key of Object.keys(value)) value[key] = decodeFuzzed(value[key]);
  }
  return value;
}

for (let i = job.originalCases; i < job.cases.length; i += 1) decodeFuzzed(job.cases[i]);

const loadStart = now();
const kernel = (await import(pathToFileURL(kernelPath).href)).default;
const loadMs = now() - loadStart;
checkBuiltIns();
if (typeof kernel !== "function") fail("the kernel must have a function as its default export");

// Keep exceptions distinct from strings without encoding successful calls inside the timer.
class Thrown {
  constructor(error) {
    this.kind = error?.constructor?.name ?? typeof error;
    // The text of an error object belongs to the engine; a thrown primitive belongs to the kernel.
    this.isPrimitive = error === null || (typeof error !== "object" && typeof error !== "function");
    if (this.isPrimitive) this.value = error;
  }
}

function call(args) {
  try {
    return kernel(...args);
  } catch (error) {
    return new Thrown(error);
  }
}

function outcome(value) {
  if (!(value instanceof Thrown)) return encode(value);
  if (!value.isPrimitive) return `throws ${value.kind}`;
  const thrown = value.value;
  return `throws ${typeof thrown} ${typeof thrown === "symbol" ? symbolText(thrown) : encode(thrown)}`;
}

// Each variation comes from example i modulo the number of examples.
function screen() {
  const kind = (args) => {
    const result = call(args);
    return result instanceof Thrown ? result.kind : null;
  };
  const examples = resolve(job.cases.slice(0, job.originalCases)).map(kind);
  const valid = [];
  for (const group of [job.cases.slice(job.originalCases), job.warmUp, job.sample]) {
    resolve(group).forEach((args, i) => {
      const error = kind(args);
      valid.push(error === null || error === examples[i % examples.length]);
    });
  }
  return stringify(valid);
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
  const hasShared = Object.keys(job.shared).length > 0;
  const run = (cases) => {
    const resolved = resolve(cases);
    resolved.forEach((args, i) => {
      const result = outcome(call(args));
      // Arguments are part of the behavior: a kernel that sorts its input in place changes them.
      const after = args.filter((_, k) => !isShared(cases[i][k])).map((a) => encode(a));
      if (hasShared) after.push(createHash("sha256").update(encode(job.shared)).digest("hex"));
      lines.push(`${result}\t${after.join("\t")}\n`);
    });
  };
  run(job.cases);
  if (!job.sharedIsImmutable && hasShared) {
    editShared(job.shared);
    run(job.cases.slice(0, job.originalCases));
  }
  checkBuiltIns();
  lines.push(`shared ${encode(job.shared)}\n`);
  return lines.join("");
}

function bench() {
  const original = resolve(job.cases);
  const warmUp = resolve(job.warmUp);
  const sample = resolve(job.sample);
  const results = new Array(sample.length);
  let sink = 0;
  const firstErrors = new Array(original.length);
  const warmErrors = new Array(warmUp.length);
  const pass = (cases, errors, record) => {
    for (let i = 0; i < cases.length; i += 1) {
      const r = call(cases[i]);
      const error = r instanceof Thrown ? r.kind : null;
      if (record) errors[i] = error;
      else if (error !== errors[i]) fail("inconsistent exception during warm-up");
      sink += typeof r === "string" || Array.isArray(r) ? r.length : 1;
    }
  };

  const firstStart = now();
  pass(original, firstErrors, true);
  const firstMs = now() - firstStart;

  const warmStart = now();
  let passes = 0;
  while (passes < 3 || now() - warmStart < job.warmUpMs) {
    pass(warmUp, warmErrors, passes === 0);
    passes += 1;
  }

  // Inputs the kernel has not seen, so remembering answers does not pass for being fast.
  collectGarbage?.();
  const cpuStart = cpuUsage();
  const sampleStart = now();
  for (let i = 0; i < sample.length; i += 1) results[i] = call(sample[i]);
  const warmMs = now() - sampleStart;
  const cpu = cpuUsage(cpuStart);
  checkBuiltIns();

  const hash = createHash("sha256");
  hash.update(stringify([firstErrors, warmErrors]));
  for (const r of results) hash.update(`${outcome(r)}\n`);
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

const output = job.mode === "bench" ? bench() : job.mode === "screen" ? screen() : verify();
checkBuiltIns();
for (let rest = Buffer.from(output); rest.length > 0; ) rest = rest.subarray(writeSync(1, rest));
