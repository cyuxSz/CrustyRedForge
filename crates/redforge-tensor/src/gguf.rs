//! Streaming, bounds-checked GGUF (v2/v3) reader for the Phase 3 real-model path.
//!
//! - Zero `unsafe`: no `mmap`. The header is parsed from any `Read + Seek` source (e.g. a
//!   `BufReader<File>`), and tensor data is pulled on demand with `seek` + `read_exact`.
//! - Every length, count, shape and offset coming from the file is validated against
//!   [`GgufLimits`] and the real file length before any allocation proportional to it.
//! - [`GgufFile::stream_matvec_q4_0`] multiplies a `Q4_0` weight matrix by a `Q8_0` activation
//!   vector one row at a time, so peak weight RAM is one row (`blocks_per_row * 18` bytes) instead
//!   of the whole tensor. It reuses the [`ComputeBackend`] kernels unchanged.

use crate::{ComputeBackend, Q4Block, Q8Block};
use std::fmt;
use std::io::{ErrorKind, Read, Seek, SeekFrom};

/// File magic (`"GGUF"`, little-endian).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Alignment used when `general.alignment` is absent.
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
/// `GGML_MAX_DIMS`.
pub const GGUF_MAX_DIMS: u32 = 4;
/// Elements per `Q4_0` / `Q8_0` block.
pub const QK: u64 = 32;
/// On-disk bytes of one `Q4_0` block (`f16` scale + 16 nibble bytes).
pub const Q4_0_BLOCK_BYTES: u64 = 18;
/// On-disk bytes of one `Q8_0` block (`f16` scale + 32 `i8`).
pub const Q8_0_BLOCK_BYTES: u64 = 34;

/// Caps applied to values read from an untrusted file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufLimits {
    pub max_tensors: u64,
    pub max_kv: u64,
    pub max_string_len: u64,
    pub max_array_len: u64,
    /// Total bytes of metadata accepted: keys, strings and array elements as held in RAM.
    pub max_metadata_bytes: u64,
    /// Largest single tensor that [`GgufFile::read_tensor_bytes`] will load at once.
    pub max_tensor_load_bytes: u64,
}

impl Default for GgufLimits {
    fn default() -> Self {
        Self {
            max_tensors: 65_536,
            max_kv: 65_536,
            max_string_len: 1 << 20,
            max_array_len: 1 << 22,
            max_metadata_bytes: 256 << 20,
            max_tensor_load_bytes: 1 << 30,
        }
    }
}

/// Reader errors. Messages never include file contents beyond tensor names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufError {
    Io(ErrorKind),
    Truncated,
    BadMagic,
    BigEndian,
    UnsupportedVersion(u32),
    LimitExceeded {
        what: &'static str,
        value: u64,
        limit: u64,
    },
    InvalidUtf8,
    InvalidValueType(u32),
    NestedArray,
    BadAlignment(u64),
    DuplicateTensor(String),
    InvalidTensor {
        name: String,
        reason: &'static str,
    },
    UnsupportedType {
        name: String,
        ggml_type: u32,
    },
    ShapeMismatch {
        expected: u64,
        got: u64,
    },
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(k) => write!(f, "I/O error: {k:?}"),
            Self::Truncated => write!(f, "file ends before the data it declares"),
            Self::BadMagic => write!(f, "not a GGUF file"),
            Self::BigEndian => write!(f, "big-endian GGUF is not supported"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v}"),
            Self::LimitExceeded { what, value, limit } => {
                write!(f, "{what} = {value} exceeds the limit {limit}")
            }
            Self::InvalidUtf8 => write!(f, "string is not valid UTF-8"),
            Self::InvalidValueType(t) => write!(f, "unknown metadata value type {t}"),
            Self::NestedArray => write!(f, "nested metadata arrays are not supported"),
            Self::BadAlignment(a) => write!(f, "alignment {a} is not a power of two"),
            Self::DuplicateTensor(n) => write!(f, "tensor `{n}` appears twice"),
            Self::InvalidTensor { name, reason } => write!(f, "tensor `{name}`: {reason}"),
            Self::UnsupportedType { name, ggml_type } => {
                write!(
                    f,
                    "tensor `{name}`: ggml type {ggml_type} is not supported here"
                )
            }
            Self::ShapeMismatch { expected, got } => {
                write!(f, "expected {expected} activation blocks, got {got}")
            }
        }
    }
}

impl std::error::Error for GgufError {}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        if e.kind() == ErrorKind::UnexpectedEof {
            Self::Truncated
        } else {
            Self::Io(e.kind())
        }
    }
}

/// One metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    /// Integer view of any unsigned/signed scalar that fits in `u64`.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// ggml tensor element types this reader knows the size of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    BF16,
    /// Any other id: listed in the header, but its bytes cannot be sized or decoded here.
    Other(u32),
}

impl GgmlType {
    pub fn from_id(id: u32) -> Self {
        match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            30 => Self::BF16,
            other => Self::Other(other),
        }
    }

    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q8_0 => 8,
            Self::BF16 => 30,
            Self::Other(id) => id,
        }
    }

    /// `(elements per block, bytes per block)`.
    pub fn block_layout(self) -> Option<(u64, u64)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((QK, Q4_0_BLOCK_BYTES)),
            Self::Q8_0 => Some((QK, Q8_0_BLOCK_BYTES)),
            Self::Other(_) => None,
        }
    }
}

/// One tensor entry of the header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// `ne[0]` first (row length), as stored in the file.
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Offset relative to the start of the data section.
    pub offset: u64,
    pub n_elements: u64,
    /// Byte size, when the type is known.
    pub n_bytes: Option<u64>,
}

impl TensorInfo {
    /// Row length (`ne[0]`) and number of rows (product of the other dims).
    pub fn rows(&self) -> (u64, u64) {
        let ne0 = self.dims.first().copied().unwrap_or(1);
        (ne0, self.n_elements.checked_div(ne0).unwrap_or(0))
    }
}

/// Memory/IO counters from a streamed matrix-vector product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamStats {
    pub rows: u64,
    pub bytes_read: u64,
    /// Largest weight buffer held at once.
    pub peak_weight_buffer_bytes: u64,
    /// What loading the whole tensor would have held.
    pub full_tensor_bytes: u64,
}

/// Parsed header of a GGUF file; tensor data stays on disk.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: Vec<(String, GgufValue)>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Absolute offset of the data section.
    pub data_offset: u64,
    pub file_len: u64,
}

struct Cursor<'a, R: Read> {
    r: &'a mut R,
    limits: &'a GgufLimits,
    metadata_bytes: u64,
}

impl<R: Read> Cursor<'_, R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut b = [0u8; N];
        self.r.read_exact(&mut b)?;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn charge(&mut self, n: u64) -> Result<(), GgufError> {
        self.metadata_bytes = self.metadata_bytes.saturating_add(n);
        if self.metadata_bytes > self.limits.max_metadata_bytes {
            return Err(GgufError::LimitExceeded {
                what: "metadata bytes",
                value: self.metadata_bytes,
                limit: self.limits.max_metadata_bytes,
            });
        }
        Ok(())
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len = self.u64()?;
        if len > self.limits.max_string_len {
            return Err(GgufError::LimitExceeded {
                what: "string length",
                value: len,
                limit: self.limits.max_string_len,
            });
        }
        self.charge(len)?;
        let mut buf = Vec::new();
        let got = (&mut *self.r).take(len).read_to_end(&mut buf)?;
        if got as u64 != len {
            return Err(GgufError::Truncated);
        }
        String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8)
    }

    fn scalar(&mut self, ty: u32) -> Result<GgufValue, GgufError> {
        Ok(match ty {
            0 => GgufValue::U8(u8::from_le_bytes(self.bytes()?)),
            1 => GgufValue::I8(i8::from_le_bytes(self.bytes()?)),
            2 => GgufValue::U16(u16::from_le_bytes(self.bytes()?)),
            3 => GgufValue::I16(i16::from_le_bytes(self.bytes()?)),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(i32::from_le_bytes(self.bytes()?)),
            6 => GgufValue::F32(f32::from_le_bytes(self.bytes()?)),
            7 => {
                let [b] = self.bytes::<1>()?;
                GgufValue::Bool(b != 0)
            }
            8 => GgufValue::Str(self.string()?),
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(i64::from_le_bytes(self.bytes()?)),
            12 => GgufValue::F64(f64::from_le_bytes(self.bytes()?)),
            9 => return Err(GgufError::NestedArray),
            other => return Err(GgufError::InvalidValueType(other)),
        })
    }

    fn value(&mut self, ty: u32) -> Result<GgufValue, GgufError> {
        if ty != 9 {
            return self.scalar(ty);
        }
        let elem_ty = self.u32()?;
        let len = self.u64()?;
        if len > self.limits.max_array_len {
            return Err(GgufError::LimitExceeded {
                what: "array length",
                value: len,
                limit: self.limits.max_array_len,
            });
        }
        // Charge what the elements take in RAM, not in the file: a one-byte element becomes a
        // whole `GgufValue`. Strings are charged again for their payload. `len` is capped above.
        self.charge(len.saturating_mul(size_of::<GgufValue>() as u64))?;
        let mut out = Vec::with_capacity(len.min(4096) as usize);
        for _ in 0..len {
            out.push(self.scalar(elem_ty)?);
        }
        Ok(GgufValue::Array(out))
    }
}

fn align_up(v: u64, a: u64) -> Option<u64> {
    let mask = a - 1;
    v.checked_add(mask).map(|x| x & !mask)
}

fn invalid(name: &str, reason: &'static str) -> GgufError {
    GgufError::InvalidTensor {
        name: name.to_owned(),
        reason,
    }
}

impl GgufFile {
    /// Parses the header and tensor table. Reads only metadata, never tensor data.
    pub fn read_header<R: Read + Seek>(r: &mut R, limits: &GgufLimits) -> Result<Self, GgufError> {
        let file_len = r.seek(SeekFrom::End(0))?;
        r.seek(SeekFrom::Start(0))?;
        let mut c = Cursor {
            r,
            limits,
            metadata_bytes: 0,
        };

        if c.bytes::<4>()? != GGUF_MAGIC {
            return Err(GgufError::BadMagic);
        }
        let version = c.u32()?;
        if version.swap_bytes() == 2 || version.swap_bytes() == 3 {
            return Err(GgufError::BigEndian);
        }
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;
        for (what, value, limit) in [
            ("tensor count", n_tensors, limits.max_tensors),
            ("metadata count", n_kv, limits.max_kv),
        ] {
            if value > limit {
                return Err(GgufError::LimitExceeded { what, value, limit });
            }
        }

        let mut metadata = Vec::with_capacity(n_kv.min(4096) as usize);
        for _ in 0..n_kv {
            let key = c.string()?;
            let ty = c.u32()?;
            let val = c.value(ty)?;
            metadata.push((key, val));
        }

        let alignment = match metadata.iter().find(|(k, _)| k == "general.alignment") {
            Some((_, v)) => v.as_u64().unwrap_or(0),
            None => GGUF_DEFAULT_ALIGNMENT,
        };
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(GgufError::BadAlignment(alignment));
        }

        let mut tensors: Vec<TensorInfo> = Vec::with_capacity(n_tensors.min(4096) as usize);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()?;
            if n_dims == 0 || n_dims > GGUF_MAX_DIMS {
                return Err(invalid(&name, "number of dimensions must be 1 to 4"));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            let mut n_elements: u64 = 1;
            for _ in 0..n_dims {
                let d = c.u64()?;
                if d == 0 {
                    return Err(invalid(&name, "a dimension is zero"));
                }
                n_elements = n_elements
                    .checked_mul(d)
                    .ok_or_else(|| invalid(&name, "element count overflows"))?;
                dims.push(d);
            }
            let ggml_type = GgmlType::from_id(c.u32()?);
            let offset = c.u64()?;
            if offset % alignment != 0 {
                return Err(invalid(&name, "offset is not aligned"));
            }
            let n_bytes = match ggml_type.block_layout() {
                Some((per_block, block_bytes)) => {
                    if dims[0] % per_block != 0 {
                        return Err(invalid(
                            &name,
                            "row length is not a multiple of the block size",
                        ));
                    }
                    Some(
                        (n_elements / per_block)
                            .checked_mul(block_bytes)
                            .ok_or_else(|| invalid(&name, "byte size overflows"))?,
                    )
                }
                None => None,
            };
            if !seen.insert(name.clone()) {
                return Err(GgufError::DuplicateTensor(name));
            }
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
                n_elements,
                n_bytes,
            });
        }

        let header_end = c.r.stream_position()?;
        let data_offset = align_up(header_end, alignment).ok_or(GgufError::Truncated)?;
        for t in &tensors {
            if let Some(n) = t.n_bytes {
                let end = data_offset
                    .checked_add(t.offset)
                    .and_then(|s| s.checked_add(n))
                    .ok_or_else(|| invalid(&t.name, "end offset overflows"))?;
                if end > file_len {
                    return Err(invalid(&t.name, "data runs past the end of the file"));
                }
            }
        }

        Ok(Self {
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
            file_len,
        })
    }

    pub fn metadata(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    fn sized(t: &TensorInfo) -> Result<u64, GgufError> {
        t.n_bytes.ok_or_else(|| GgufError::UnsupportedType {
            name: t.name.clone(),
            ggml_type: t.ggml_type.id(),
        })
    }

    fn expect_type(t: &TensorInfo, want: GgmlType) -> Result<(), GgufError> {
        if t.ggml_type == want {
            Ok(())
        } else {
            Err(GgufError::UnsupportedType {
                name: t.name.clone(),
                ggml_type: t.ggml_type.id(),
            })
        }
    }

    /// Loads one whole tensor's raw bytes (capped by `limits.max_tensor_load_bytes`).
    pub fn read_tensor_bytes<R: Read + Seek>(
        &self,
        r: &mut R,
        t: &TensorInfo,
        limits: &GgufLimits,
    ) -> Result<Vec<u8>, GgufError> {
        let n = Self::sized(t)?;
        if n > limits.max_tensor_load_bytes {
            return Err(GgufError::LimitExceeded {
                what: "tensor load bytes",
                value: n,
                limit: limits.max_tensor_load_bytes,
            });
        }
        r.seek(SeekFrom::Start(self.data_offset + t.offset))?;
        let mut buf = vec![0u8; n as usize];
        r.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Reads an `F32` tensor.
    pub fn read_f32<R: Read + Seek>(
        &self,
        r: &mut R,
        t: &TensorInfo,
        limits: &GgufLimits,
    ) -> Result<Vec<f32>, GgufError> {
        Self::expect_type(t, GgmlType::F32)?;
        let raw = self.read_tensor_bytes(r, t, limits)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// Reads a whole `Q4_0` tensor into blocks (row-major, `ne[0] / 32` blocks per row).
    pub fn read_q4_0_blocks<R: Read + Seek>(
        &self,
        r: &mut R,
        t: &TensorInfo,
        limits: &GgufLimits,
    ) -> Result<Vec<Q4Block>, GgufError> {
        Self::expect_type(t, GgmlType::Q4_0)?;
        let raw = self.read_tensor_bytes(r, t, limits)?;
        let mut out = Vec::with_capacity(raw.len() / Q4_0_BLOCK_BYTES as usize);
        decode_q4_0(&raw, &mut out);
        Ok(out)
    }

    /// `out[row] = W[row] · x` for a `Q4_0` matrix `W` read from disk one row at a time.
    pub fn stream_matvec_q4_0<R: Read + Seek>(
        &self,
        r: &mut R,
        t: &TensorInfo,
        x: &[Q8Block],
        backend: &dyn ComputeBackend,
        out: &mut [f32],
    ) -> Result<StreamStats, GgufError> {
        Self::expect_type(t, GgmlType::Q4_0)?;
        let full = Self::sized(t)?;
        let (ne0, rows) = t.rows();
        let blocks_per_row = ne0 / QK;
        if x.len() as u64 != blocks_per_row {
            return Err(GgufError::ShapeMismatch {
                expected: blocks_per_row,
                got: x.len() as u64,
            });
        }
        if out.len() as u64 != rows {
            return Err(GgufError::ShapeMismatch {
                expected: rows,
                got: out.len() as u64,
            });
        }
        let row_bytes = blocks_per_row * Q4_0_BLOCK_BYTES;
        let mut raw = vec![0u8; row_bytes as usize];
        let mut blocks = Vec::with_capacity(blocks_per_row as usize);
        r.seek(SeekFrom::Start(self.data_offset + t.offset))?;
        for slot in out.iter_mut() {
            r.read_exact(&mut raw)?;
            blocks.clear();
            decode_q4_0(&raw, &mut blocks);
            *slot = backend.q4_0_dequant_dot(&blocks, x);
        }
        Ok(StreamStats {
            rows,
            bytes_read: rows * row_bytes,
            peak_weight_buffer_bytes: row_bytes,
            full_tensor_bytes: full,
        })
    }
}

/// Decodes packed little-endian `Q4_0` blocks (`raw.len()` must be a multiple of 18).
pub fn decode_q4_0(raw: &[u8], out: &mut Vec<Q4Block>) {
    for b in raw.as_chunks::<18>().0 {
        let mut qs = [0u8; 16];
        qs.copy_from_slice(&b[2..18]);
        out.push(Q4Block {
            d_bits: u16::from_le_bytes([b[0], b[1]]),
            qs,
        });
    }
}

/// The largest `|x|`, ignoring NaN, eight lanes at a time.
fn max_abs(x: &[f32; 32]) -> f32 {
    let mut m = [0.0f32; 8];
    for c in x.as_chunks::<8>().0 {
        for (m, v) in m.iter_mut().zip(c) {
            // Unlike `f32::max`, this is one SIMD instruction, and NaN never wins either.
            *m = if v.abs() > *m { v.abs() } else { *m };
        }
    }
    m.into_iter().fold(0.0, f32::max)
}

/// `v.round().clamp(-127.0, 127.0) as i8` without a call per value: adding the largest number
/// below one half and dropping the fraction rounds halves away from zero, as `round` does.
fn round_to_i8(v: f32) -> i8 {
    const HALF: f32 = 0.5f32.next_down();
    (v + HALF.copysign(v)).clamp(-127.0, 127.0) as i32 as i8
}

/// Reference `Q8_0` activation quantization (`d = max|x| / 127`, round to nearest).
/// `x.len()` must be a multiple of 32; a trailing partial block is ignored.
pub fn quantize_row_q8_0(x: &[f32]) -> Vec<Q8Block> {
    x.as_chunks::<32>()
        .0
        .iter()
        .map(|chunk| {
            let d = max_abs(chunk) / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut qs = [0i8; 32];
            for (q, v) in qs.iter_mut().zip(chunk) {
                *q = round_to_i8(v * id);
            }
            Q8Block {
                d_bits: crate::f32_to_f16(d),
                qs,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuSwarBackend, ScalarReferenceBackend, f16_to_f32, f32_to_f16};
    use std::io::Cursor as IoCursor;

    #[test]
    fn the_fast_rounding_is_the_same_as_round() {
        let check = |v: f32| {
            let want = v.round().clamp(-127.0, 127.0) as i8;
            assert_eq!(round_to_i8(v), want, "{v:e}");
        };
        // Every float around each half and each integer, a dense sweep, and the odd ones.
        for i in -260..=260 {
            let mut v = i as f32 / 2.0;
            for _ in 0..64 {
                v = v.next_down();
            }
            for _ in 0..128 {
                check(v);
                v = v.next_up();
            }
        }
        for bits in (0..=u32::MAX).step_by(9_973) {
            check(f32::from_bits(bits));
        }
        let mut x = [0.25f32; 32];
        assert_eq!(max_abs(&x), 0.25);
        x[13] = -3.0;
        x[14] = f32::NAN;
        assert_eq!(max_abs(&x), 3.0);
    }

    /// Minimal GGUF v3 writer for tests.
    struct Writer {
        kv: Vec<u8>,
        n_kv: u64,
        tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
        alignment: u64,
    }

    fn put_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    impl Writer {
        fn new() -> Self {
            Self {
                kv: Vec::new(),
                n_kv: 0,
                tensors: Vec::new(),
                alignment: GGUF_DEFAULT_ALIGNMENT,
            }
        }
        fn kv_u32(&mut self, k: &str, v: u32) -> &mut Self {
            put_str(&mut self.kv, k);
            self.kv.extend_from_slice(&4u32.to_le_bytes());
            self.kv.extend_from_slice(&v.to_le_bytes());
            self.n_kv += 1;
            self
        }
        fn kv_str(&mut self, k: &str, v: &str) -> &mut Self {
            put_str(&mut self.kv, k);
            self.kv.extend_from_slice(&8u32.to_le_bytes());
            put_str(&mut self.kv, v);
            self.n_kv += 1;
            self
        }
        fn kv_str_array(&mut self, k: &str, items: &[&str]) -> &mut Self {
            put_str(&mut self.kv, k);
            self.kv.extend_from_slice(&9u32.to_le_bytes());
            self.kv.extend_from_slice(&8u32.to_le_bytes());
            self.kv
                .extend_from_slice(&(items.len() as u64).to_le_bytes());
            for s in items {
                put_str(&mut self.kv, s);
            }
            self.n_kv += 1;
            self
        }
        fn tensor(&mut self, name: &str, dims: &[u64], ty: u32, data: Vec<u8>) -> &mut Self {
            self.tensors
                .push((name.to_owned(), dims.to_vec(), ty, data));
            self
        }
        fn build(&self) -> Vec<u8> {
            let a = self.alignment as usize;
            let mut out = Vec::new();
            out.extend_from_slice(&GGUF_MAGIC);
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&self.n_kv.to_le_bytes());
            out.extend_from_slice(&self.kv);
            let mut offset = 0usize;
            let mut offsets = Vec::new();
            for (_, _, _, data) in &self.tensors {
                offsets.push(offset);
                offset = (offset + data.len()).div_ceil(a) * a;
            }
            for ((name, dims, ty, _), off) in self.tensors.iter().zip(&offsets) {
                put_str(&mut out, name);
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for d in dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&(*off as u64).to_le_bytes());
            }
            out.resize(out.len().div_ceil(a) * a, 0);
            let base = out.len();
            for ((_, _, _, data), off) in self.tensors.iter().zip(&offsets) {
                out.resize(base + off, 0);
                out.extend_from_slice(data);
            }
            out
        }
    }

    struct Rng(u64);
    impl Rng {
        fn step(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn f(&mut self) -> f32 {
            (self.step() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
    }

    fn q4_bytes(rows: u64, ne0: u64, rng: &mut Rng) -> Vec<u8> {
        let mut out = Vec::new();
        for _ in 0..rows * ne0 / QK {
            out.extend_from_slice(&f32_to_f16(0.01 + rng.f().abs() * 0.05).to_le_bytes());
            for _ in 0..16 {
                out.push((rng.step() & 0xFF) as u8);
            }
        }
        out
    }

    fn sample(rows: u64, ne0: u64) -> (Vec<u8>, Vec<f32>) {
        let mut rng = Rng(7);
        let norm: Vec<f32> = (0..ne0).map(|_| rng.f()).collect();
        let norm_bytes: Vec<u8> = norm.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut w = Writer::new();
        w.kv_str("general.architecture", "tiny")
            .kv_u32("tiny.embedding_length", ne0 as u32)
            .kv_str_array("tokenizer.ggml.tokens", &["<s>", "ñ", "hola"])
            .tensor(
                "blk.0.ffn_down.weight",
                &[ne0, rows],
                2,
                q4_bytes(rows, ne0, &mut rng),
            )
            .tensor("output_norm.weight", &[ne0], 0, norm_bytes);
        (w.build(), norm)
    }

    fn parse(bytes: &[u8]) -> Result<GgufFile, GgufError> {
        GgufFile::read_header(&mut IoCursor::new(bytes), &GgufLimits::default())
    }

    #[test]
    fn reads_header_metadata_and_tensor_table() {
        let (bytes, norm) = sample(37, 128);
        let g = parse(&bytes).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(
            g.metadata("general.architecture")
                .and_then(GgufValue::as_str),
            Some("tiny")
        );
        assert_eq!(
            g.metadata("tiny.embedding_length")
                .and_then(GgufValue::as_u64),
            Some(128)
        );
        match g.metadata("tokenizer.ggml.tokens") {
            Some(GgufValue::Array(v)) => assert_eq!(v[1].as_str(), Some("ñ")),
            other => panic!("tokens: {other:?}"),
        }
        let w = g.tensor("blk.0.ffn_down.weight").unwrap();
        assert_eq!((w.ggml_type, w.rows()), (GgmlType::Q4_0, (128, 37)));
        assert_eq!(w.n_bytes, Some(37 * 4 * 18));
        assert_eq!(g.data_offset % g.alignment, 0);
        let n = g.tensor("output_norm.weight").unwrap();
        let mut r = IoCursor::new(&bytes);
        assert_eq!(g.read_f32(&mut r, n, &GgufLimits::default()).unwrap(), norm);
    }

    #[test]
    fn streamed_q4_0_matvec_is_bit_exact_with_whole_tensor_and_holds_one_row() {
        let lim = GgufLimits::default();
        for (rows, ne0) in [(1u64, 32u64), (37, 128), (257, 64), (64, 4099 / 32 * 32)] {
            let mut rng = Rng(11);
            let mut w = Writer::new();
            w.tensor("w", &[ne0, rows], 2, q4_bytes(rows, ne0, &mut rng));
            let bytes = w.build();
            let g = parse(&bytes).unwrap();
            let t = g.tensor("w").unwrap();
            let x: Vec<f32> = (0..ne0).map(|_| rng.f()).collect();
            let xq = quantize_row_q8_0(&x);
            let mut r = IoCursor::new(&bytes);
            let whole = g.read_q4_0_blocks(&mut r, t, &lim).unwrap();
            for backend in [
                &ScalarReferenceBackend as &dyn ComputeBackend,
                &CpuSwarBackend,
            ] {
                let mut streamed = vec![0.0f32; rows as usize];
                let stats = g
                    .stream_matvec_q4_0(&mut r, t, &xq, backend, &mut streamed)
                    .unwrap();
                let mut loaded = vec![0.0f32; rows as usize];
                backend.matvec_q4_0(rows as usize, (ne0 / QK) as usize, &whole, &xq, &mut loaded);
                assert_eq!(
                    streamed.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    loaded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "rows={rows} ne0={ne0}"
                );
                assert_eq!(stats.peak_weight_buffer_bytes, ne0 / QK * 18);
                assert_eq!(stats.full_tensor_bytes, rows * ne0 / QK * 18);
                assert_eq!(stats.bytes_read, stats.full_tensor_bytes);
            }
        }
    }

    #[test]
    fn q4_0_decode_matches_float_reference_within_q8_error() {
        let mut rng = Rng(3);
        let (rows, ne0) = (8u64, 256u64);
        let mut w = Writer::new();
        w.tensor("w", &[ne0, rows], 2, q4_bytes(rows, ne0, &mut rng));
        let bytes = w.build();
        let g = parse(&bytes).unwrap();
        let t = g.tensor("w").unwrap();
        let mut r = IoCursor::new(&bytes);
        let blocks = g
            .read_q4_0_blocks(&mut r, t, &GgufLimits::default())
            .unwrap();
        let x: Vec<f32> = (0..ne0).map(|_| rng.f()).collect();
        let xq = quantize_row_q8_0(&x);
        let mut got = vec![0.0f32; rows as usize];
        g.stream_matvec_q4_0(&mut r, t, &xq, &CpuSwarBackend, &mut got)
            .unwrap();
        // Independent f64 reference on the dequantized weights and activations.
        for (row, g_val) in got.iter().enumerate() {
            let mut want = 0.0f64;
            for (b, xb) in blocks[row * 8..row * 8 + 8].iter().zip(&xq) {
                let d = f64::from(f16_to_f32(b.d_bits));
                let dx = f64::from(f16_to_f32(xb.d_bits));
                for (j, q) in b.qs.iter().enumerate() {
                    let lo = (f64::from(q & 0x0F) - 8.0) * d;
                    let hi = (f64::from(q >> 4) - 8.0) * d;
                    want += lo * f64::from(xb.qs[j]) * dx + hi * f64::from(xb.qs[16 + j]) * dx;
                }
            }
            let err = (f64::from(*g_val) - want).abs();
            assert!(
                err < 1e-4 * want.abs().max(1.0),
                "row {row}: {g_val} vs {want}"
            );
        }
    }

    #[test]
    fn rejects_bad_magic_versions_and_truncation() {
        let (bytes, _) = sample(4, 64);
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert_eq!(parse(&bad), Err(GgufError::BadMagic));
        let mut v1 = bytes.clone();
        v1[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(parse(&v1), Err(GgufError::UnsupportedVersion(1)));
        let mut be = bytes.clone();
        be[4..8].copy_from_slice(&3u32.to_be_bytes());
        assert_eq!(parse(&be), Err(GgufError::BigEndian));
        // Every cut inside the header fails cleanly; cuts inside the data fail the bounds check.
        for cut in [0usize, 3, 7, 15, 23, 40, 100, bytes.len() - 1] {
            let e = parse(&bytes[..cut]).unwrap_err();
            assert!(
                matches!(
                    e,
                    GgufError::Truncated | GgufError::BadMagic | GgufError::InvalidTensor { .. }
                ),
                "cut={cut}: {e:?}"
            );
        }
    }

    #[test]
    fn rejects_hostile_counts_and_lengths_before_allocating() {
        let lim = GgufLimits::default();
        let mut huge_tensors = Vec::from(GGUF_MAGIC);
        huge_tensors.extend_from_slice(&3u32.to_le_bytes());
        huge_tensors.extend_from_slice(&u64::MAX.to_le_bytes());
        huge_tensors.extend_from_slice(&0u64.to_le_bytes());
        assert!(matches!(
            parse(&huge_tensors),
            Err(GgufError::LimitExceeded {
                what: "tensor count",
                ..
            })
        ));

        let mut huge_str = Vec::from(GGUF_MAGIC);
        huge_str.extend_from_slice(&3u32.to_le_bytes());
        huge_str.extend_from_slice(&0u64.to_le_bytes());
        huge_str.extend_from_slice(&1u64.to_le_bytes());
        huge_str.extend_from_slice(&(lim.max_string_len + 1).to_le_bytes());
        assert!(matches!(
            parse(&huge_str),
            Err(GgufError::LimitExceeded {
                what: "string length",
                ..
            })
        ));

        let mut huge_array = Vec::from(GGUF_MAGIC);
        huge_array.extend_from_slice(&3u32.to_le_bytes());
        huge_array.extend_from_slice(&0u64.to_le_bytes());
        huge_array.extend_from_slice(&1u64.to_le_bytes());
        put_str(&mut huge_array, "k");
        huge_array.extend_from_slice(&9u32.to_le_bytes());
        huge_array.extend_from_slice(&4u32.to_le_bytes());
        huge_array.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            parse(&huge_array),
            Err(GgufError::LimitExceeded {
                what: "array length",
                ..
            })
        ));

        let tight = GgufLimits {
            max_metadata_bytes: 8,
            ..lim
        };
        let (bytes, _) = sample(2, 32);
        assert!(matches!(
            GgufFile::read_header(&mut IoCursor::new(&bytes), &tight),
            Err(GgufError::LimitExceeded {
                what: "metadata bytes",
                ..
            })
        ));
        let small_load = GgufLimits {
            max_tensor_load_bytes: 16,
            ..lim
        };
        let g = parse(&bytes).unwrap();
        let t = g.tensor("blk.0.ffn_down.weight").unwrap();
        assert!(matches!(
            g.read_tensor_bytes(&mut IoCursor::new(&bytes), t, &small_load),
            Err(GgufError::LimitExceeded {
                what: "tensor load bytes",
                ..
            })
        ));
    }

    #[test]
    fn array_elements_are_charged_at_their_size_in_ram() {
        let mut one_byte_each = Vec::from(GGUF_MAGIC);
        one_byte_each.extend_from_slice(&3u32.to_le_bytes());
        one_byte_each.extend_from_slice(&0u64.to_le_bytes());
        one_byte_each.extend_from_slice(&1u64.to_le_bytes());
        put_str(&mut one_byte_each, "k");
        one_byte_each.extend_from_slice(&9u32.to_le_bytes());
        one_byte_each.extend_from_slice(&0u32.to_le_bytes());
        one_byte_each.extend_from_slice(&1000u64.to_le_bytes());
        one_byte_each.resize(one_byte_each.len() + 1000 + 64, 0);
        // The key and the elements fit in 2000 bytes of file, but not in 2000 bytes of RAM.
        let lim = |max_metadata_bytes| GgufLimits {
            max_metadata_bytes,
            ..GgufLimits::default()
        };
        let read = |l| GgufFile::read_header(&mut IoCursor::new(&one_byte_each), &l);
        assert!(matches!(
            read(lim(2000)),
            Err(GgufError::LimitExceeded {
                what: "metadata bytes",
                ..
            })
        ));
        assert!(read(lim(1 << 20)).is_ok());
    }

    #[test]
    fn rejects_bad_tensor_entries() {
        let data = vec![0u8; 18];
        let mut w = Writer::new();
        w.tensor("a", &[33], 2, data.clone());
        assert!(matches!(
            parse(&w.build()),
            Err(GgufError::InvalidTensor { .. })
        ));
        let mut w = Writer::new();
        w.tensor("a", &[0], 0, Vec::new());
        assert!(matches!(
            parse(&w.build()),
            Err(GgufError::InvalidTensor { .. })
        ));
        let mut w = Writer::new();
        w.tensor("a", &[1, 1, 1, 1, 1], 0, vec![0; 4]);
        assert!(matches!(
            parse(&w.build()),
            Err(GgufError::InvalidTensor { .. })
        ));
        let mut w = Writer::new();
        w.tensor("a", &[u64::MAX, 2], 0, vec![0; 4]);
        assert!(matches!(
            parse(&w.build()),
            Err(GgufError::InvalidTensor { .. })
        ));
        let mut w = Writer::new();
        w.tensor("a", &[32], 2, data.clone())
            .tensor("a", &[32], 2, data.clone());
        assert_eq!(
            parse(&w.build()),
            Err(GgufError::DuplicateTensor("a".into()))
        );
        let mut w = Writer::new();
        w.kv_u32("general.alignment", 24)
            .tensor("a", &[32], 2, data.clone());
        assert_eq!(parse(&w.build()), Err(GgufError::BadAlignment(24)));
        // Declares 2 rows but the file only holds one.
        let mut w = Writer::new();
        w.tensor("a", &[32, 2], 2, data.clone());
        let mut bytes = w.build();
        bytes.truncate(bytes.len() - 1);
        assert!(matches!(
            parse(&bytes),
            Err(GgufError::InvalidTensor { .. })
        ));
    }

    #[test]
    fn unknown_types_are_listed_but_not_decoded_and_shapes_are_checked() {
        let mut w = Writer::new();
        w.tensor("i2s", &[64], 36, vec![0; 16])
            .tensor("q", &[64, 2], 2, vec![0; 72]);
        let bytes = w.build();
        let g = parse(&bytes).unwrap();
        let t = g.tensor("i2s").unwrap();
        assert_eq!((t.ggml_type, t.n_bytes), (GgmlType::Other(36), None));
        let mut r = IoCursor::new(&bytes);
        assert!(matches!(
            g.read_tensor_bytes(&mut r, t, &GgufLimits::default()),
            Err(GgufError::UnsupportedType { ggml_type: 36, .. })
        ));
        let q = g.tensor("q").unwrap();
        let x = quantize_row_q8_0(&[0.5; 32]);
        let mut out = [0.0f32; 2];
        assert_eq!(
            g.stream_matvec_q4_0(&mut r, q, &x, &CpuSwarBackend, &mut out),
            Err(GgufError::ShapeMismatch {
                expected: 2,
                got: 1
            })
        );
        let x2 = quantize_row_q8_0(&[0.5; 64]);
        let mut out3 = [0.0f32; 3];
        assert_eq!(
            g.stream_matvec_q4_0(&mut r, q, &x2, &CpuSwarBackend, &mut out3),
            Err(GgufError::ShapeMismatch {
                expected: 2,
                got: 3
            })
        );
    }

    #[test]
    fn q8_0_quantization_round_trips_and_handles_zero_blocks() {
        let x: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) / 10.0).collect();
        let q = quantize_row_q8_0(&x);
        assert_eq!(q.len(), 2);
        for (b, chunk) in q.iter().zip(x.as_chunks::<32>().0) {
            let d = f16_to_f32(b.d_bits);
            for (qv, v) in b.qs.iter().zip(chunk) {
                assert!((f32::from(*qv) * d - v).abs() <= d * 0.65);
            }
        }
        let zero = quantize_row_q8_0(&[0.0; 32]);
        assert_eq!((zero[0].d_bits, zero[0].qs), (0, [0i8; 32]));
    }

    /// Opt-in check against a real model file placed at `models/real.gguf` in the workspace root:
    /// `cargo test -p redforge-tensor --release -- --ignored real_gguf --nocapture`.
    /// Skips quietly when the file is absent. Prints only counts, shapes and timings.
    #[test]
    #[ignore = "needs models/real.gguf"]
    fn real_gguf_header_and_q4_0_tensor_stream() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/real.gguf");
        let Ok(file) = std::fs::File::open(&path) else {
            println!("models/real.gguf not found; skipping");
            return;
        };
        let mut r = std::io::BufReader::new(file);
        let lim = GgufLimits::default();
        let g = GgufFile::read_header(&mut r, &lim).expect("parse GGUF");
        let mut types: Vec<(u32, usize)> = Vec::new();
        for t in &g.tensors {
            match types.iter_mut().find(|(id, _)| *id == t.ggml_type.id()) {
                Some((_, n)) => *n += 1,
                None => types.push((t.ggml_type.id(), 1)),
            }
        }
        types.sort_unstable();
        let arch = g
            .metadata("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("?");
        println!(
            "gguf v{} arch={arch} tensors={} metadata={} alignment={} types(id:count)={types:?}",
            g.version,
            g.tensors.len(),
            g.metadata.len(),
            g.alignment
        );
        assert!(g.version >= 2 && !g.tensors.is_empty());
        let q4: Vec<&TensorInfo> = g
            .tensors
            .iter()
            .filter(|t| t.ggml_type == GgmlType::Q4_0 && t.dims.len() == 2)
            .collect();
        assert!(!q4.is_empty(), "no 2-D Q4_0 tensor in this file");
        // The largest Q4_0 matrix stresses the streaming path the most.
        let t = q4
            .iter()
            .max_by_key(|t| t.n_bytes.unwrap_or(0))
            .copied()
            .unwrap();
        let (ne0, rows) = t.rows();
        let mut rng = Rng(5);
        let x: Vec<f32> = (0..ne0).map(|_| rng.f()).collect();
        let xq = quantize_row_q8_0(&x);
        let mut a = vec![0.0f32; rows as usize];
        let mut b = vec![0.0f32; rows as usize];
        let t0 = std::time::Instant::now();
        let sa = g
            .stream_matvec_q4_0(&mut r, t, &xq, &ScalarReferenceBackend, &mut a)
            .unwrap();
        let t1 = std::time::Instant::now();
        g.stream_matvec_q4_0(&mut r, t, &xq, &CpuSwarBackend, &mut b)
            .unwrap();
        let t2 = std::time::Instant::now();
        let max_abs = a
            .iter()
            .zip(&b)
            .fold(0.0f32, |m, (p, q)| m.max((p - q).abs()));
        let scale = a.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        println!(
            "tensor={} rows={rows} ne0={ne0} peak_row_bytes={} full_tensor_mib={:.1} \
             scalar_ms={:.1} swar_ms={:.1} max_abs_err={max_abs:e}",
            t.name,
            sa.peak_weight_buffer_bytes,
            sa.full_tensor_bytes as f64 / (1024.0 * 1024.0),
            (t1 - t0).as_secs_f64() * 1e3,
            (t2 - t1).as_secs_f64() * 1e3
        );
        assert!(max_abs <= 1e-3 * scale);
    }
}
