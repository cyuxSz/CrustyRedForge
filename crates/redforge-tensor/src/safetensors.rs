//! Bounds-checked `safetensors` reader for original (unquantized) weights.
//!
//! The file is `u64 header length | JSON header | data`. Nothing in the header is trusted: its
//! length is capped, the JSON subset is parsed without recursion on file-controlled depth, and
//! every `data_offsets` pair is checked against the shape and the real file length before any
//! buffer is sized from it.

use crate::f16_to_f32;
use std::io::{Read, Seek, SeekFrom};

/// Largest JSON header accepted.
pub const MAX_HEADER_BYTES: u64 = 16 << 20;
/// Largest number of tensors accepted.
pub const MAX_TENSORS: usize = 65_536;
/// Largest single tensor accepted, in elements.
pub const MAX_ELEMENTS: u64 = 1 << 28;

/// Element types this reader converts to `f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
}

impl Dtype {
    fn size(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }
}

/// One tensor entry; offsets are absolute in the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StTensor {
    pub name: String,
    pub dtype: Dtype,
    /// Row-major shape, as written by the framework (rows first).
    pub shape: Vec<u64>,
    pub start: u64,
    pub elements: u64,
}

/// Parsed header of a `safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeTensors {
    pub tensors: Vec<StTensor>,
}

struct Json<'a> {
    b: &'a [u8],
    i: usize,
}

impl Json<'_> {
    fn ws(&mut self) {
        while matches!(self.b.get(self.i), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.i += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.b.get(self.i).copied()
    }

    fn eat(&mut self, c: u8) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("header JSON: expected `{}`", char::from(c)))
        }
    }

    /// A string without `\u` escapes (tensor names and dtypes never need them).
    fn string(&mut self) -> Result<String, String> {
        self.eat(b'"')?;
        let mut out = Vec::new();
        loop {
            match self.b.get(self.i) {
                Some(b'"') => {
                    self.i += 1;
                    return String::from_utf8(out).map_err(|_| "header JSON: bad UTF-8".into());
                }
                Some(b'\\') => {
                    let c = match self.b.get(self.i + 1) {
                        Some(b'n') => b'\n',
                        Some(b't') => b'\t',
                        Some(c @ (b'"' | b'\\' | b'/')) => *c,
                        _ => return Err("header JSON: unsupported escape".into()),
                    };
                    out.push(c);
                    self.i += 2;
                }
                Some(c) => {
                    out.push(*c);
                    self.i += 1;
                }
                None => return Err("header JSON: unterminated string".into()),
            }
        }
    }

    fn number(&mut self) -> Result<u64, String> {
        self.ws();
        let mut v: Option<u64> = None;
        while let Some(c @ b'0'..=b'9') = self.b.get(self.i) {
            v = Some(
                v.unwrap_or(0)
                    .checked_mul(10)
                    .and_then(|x| x.checked_add(u64::from(c - b'0')))
                    .ok_or("header JSON: number overflows")?,
            );
            self.i += 1;
        }
        v.ok_or_else(|| "header JSON: expected an unsigned integer".into())
    }

    fn numbers(&mut self, max: usize) -> Result<Vec<u64>, String> {
        self.eat(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(out);
        }
        loop {
            if out.len() == max {
                return Err("header JSON: array is too long".into());
            }
            out.push(self.number()?);
            if self.peek() == Some(b',') {
                self.i += 1;
            } else {
                self.eat(b']')?;
                return Ok(out);
            }
        }
    }

    /// Calls `f` for every key of an object; `f` must consume the value.
    fn object(
        &mut self,
        mut f: impl FnMut(&mut Self, String) -> Result<(), String>,
    ) -> Result<(), String> {
        self.eat(b'{')?;
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(());
        }
        loop {
            let k = self.string()?;
            self.eat(b':')?;
            f(self, k)?;
            if self.peek() == Some(b',') {
                self.i += 1;
            } else {
                return self.eat(b'}');
            }
        }
    }
}

impl SafeTensors {
    pub fn read_header<R: Read + Seek>(r: &mut R) -> Result<Self, String> {
        let io = |e: std::io::Error| format!("I/O error: {:?}", e.kind());
        let file_len = r.seek(SeekFrom::End(0)).map_err(io)?;
        r.seek(SeekFrom::Start(0)).map_err(io)?;
        let mut n = [0u8; 8];
        r.read_exact(&mut n).map_err(io)?;
        let n = u64::from_le_bytes(n);
        if n > MAX_HEADER_BYTES || n + 8 > file_len {
            return Err(format!("header length {n} is out of bounds"));
        }
        let mut raw = vec![0u8; n as usize];
        r.read_exact(&mut raw).map_err(io)?;
        let base = n + 8;
        let mut tensors: Vec<StTensor> = Vec::new();
        let mut j = Json { b: &raw, i: 0 };
        j.object(|j, name| {
            if name == "__metadata__" {
                return j.object(|j, _| j.string().map(|_| ()));
            }
            if tensors.len() == MAX_TENSORS {
                return Err("too many tensors".into());
            }
            let (mut dtype, mut shape, mut off) = (None, None, None);
            j.object(|j, k| {
                match k.as_str() {
                    "dtype" => {
                        dtype = Some(match j.string()?.as_str() {
                            "F32" => Dtype::F32,
                            "F16" => Dtype::F16,
                            "BF16" => Dtype::BF16,
                            other => return Err(format!("dtype {other} is not supported")),
                        });
                    }
                    "shape" => shape = Some(j.numbers(4)?),
                    "data_offsets" => off = Some(j.numbers(2)?),
                    other => return Err(format!("unknown field `{other}`")),
                }
                Ok(())
            })?;
            let (Some(dtype), Some(shape), Some(off)) = (dtype, shape, off) else {
                return Err(format!("`{name}` misses a field"));
            };
            let &[s, e] = off.as_slice() else {
                return Err(format!("`{name}`: data_offsets needs two numbers"));
            };
            let elements = shape
                .iter()
                .try_fold(1u64, |a, d| a.checked_mul(*d))
                .filter(|n| *n <= MAX_ELEMENTS)
                .ok_or_else(|| format!("`{name}` is too large"))?;
            let bytes = elements * dtype.size();
            let end_ok = base.checked_add(e).is_some_and(|x| x <= file_len);
            if e.checked_sub(s) != Some(bytes) || !end_ok {
                return Err(format!("`{name}`: offsets do not match shape and file"));
            }
            if tensors.iter().any(|t| t.name == name) {
                return Err(format!("`{name}` appears twice"));
            }
            tensors.push(StTensor {
                name,
                dtype,
                shape,
                start: base + s,
                elements,
            });
            Ok(())
        })?;
        if j.peek().is_some() {
            return Err("header JSON: trailing data".into());
        }
        Ok(Self { tensors })
    }

    pub fn tensor(&self, name: &str) -> Option<&StTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Reads one tensor as `f32` (exact for all three supported types).
    pub fn read_f32<R: Read + Seek>(&self, r: &mut R, t: &StTensor) -> Result<Vec<f32>, String> {
        let io = |e: std::io::Error| format!("I/O error: {:?}", e.kind());
        r.seek(SeekFrom::Start(t.start)).map_err(io)?;
        let mut raw = vec![0u8; (t.elements * t.dtype.size()) as usize];
        r.read_exact(&mut raw).map_err(io)?;
        let two = |b: &[u8; 2]| u16::from_le_bytes(*b);
        Ok(match t.dtype {
            Dtype::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
            Dtype::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f16_to_f32(two(b)))
                .collect(),
            Dtype::BF16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits(u32::from(two(b)) << 16))
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn file(header: &str, data: &[u8]) -> Cursor<Vec<u8>> {
        let mut v = (header.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(header.as_bytes());
        v.extend_from_slice(data);
        Cursor::new(v)
    }

    #[test]
    fn reads_the_three_float_types() {
        let mut data = 1.5f32.to_le_bytes().to_vec();
        data.extend_from_slice(&0x3E00u16.to_le_bytes()); // f16 1.5
        data.extend_from_slice(&0x3FC0u16.to_le_bytes()); // bf16 1.5
        let h = r#"{"__metadata__":{"format":"pt"},
            "a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},
            "b":{"dtype":"F16","shape":[1,1],"data_offsets":[4,6]},
            "c":{"dtype":"BF16","shape":[1],"data_offsets":[6,8]}}"#;
        let mut r = file(h, &data);
        let st = SafeTensors::read_header(&mut r).unwrap();
        assert_eq!(st.tensors.len(), 3);
        for t in &st.tensors {
            assert_eq!(st.read_f32(&mut r, t).unwrap(), vec![1.5], "{}", t.name);
        }
    }

    #[test]
    fn rejects_untrusted_sizes_and_malformed_headers() {
        let entry =
            |o: &str| format!(r#"{{"a":{{"dtype":"F32","shape":[2],"data_offsets":{o}}}}}"#);
        for bad in [
            entry("[0,4]"),                    // shorter than the shape
            entry("[8,16]"),                   // past the end of the file
            entry("[8,0]"),                    // reversed
            entry("[0]"),                      // one offset
            entry("[0,18446744073709551615]"), // huge
            entry("[0,99999999999999999999]"), // overflows u64
            r#"{"a":{"dtype":"I8","shape":[8],"data_offsets":[0,8]}}"#.into(),
            r#"{"a":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,8]}}"#.into(),
            r#"{"a":{"dtype":"F32","shape":[2]}}"#.into(),
            r#"{"a":1}"#.into(),
            r#"{"a"#.into(),
            String::new(),
        ] {
            assert!(
                SafeTensors::read_header(&mut file(&bad, &[0; 8])).is_err(),
                "{bad}"
            );
        }
        assert!(SafeTensors::read_header(&mut file(&entry("[0,8]"), &[0; 8])).is_ok());
        // A header length larger than the file or the cap is refused before allocating.
        for n in [9u64, MAX_HEADER_BYTES + 1, u64::MAX] {
            let mut v = n.to_le_bytes().to_vec();
            v.extend_from_slice(b"{}");
            assert!(SafeTensors::read_header(&mut Cursor::new(v)).is_err());
        }
    }
}
