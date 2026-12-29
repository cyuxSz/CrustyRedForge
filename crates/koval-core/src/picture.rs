#![forbid(unsafe_code)]

//! Compares two pictures by their pixels. Two files with the same pixels can be compressed in
//! different ways, and a change of rounding can move a color by one level.

use crate::oracle::sha256_hex;
use serde::{Deserialize, Serialize};
use std::io::Cursor;

/// Room for the pixels of one picture. A small file can ask for much more than its size.
const MAX_PIXEL_BYTES: usize = 256 * 1024 * 1024;

/// How far apart two pictures may be, in levels of 0 to 255 for each color of a pixel. Pictures of
/// 16 bits use the same scale, with fractions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PictureLimits {
    /// Largest difference in any color of any pixel.
    pub largest: f64,
    /// Largest average over all the pixels.
    pub average: Option<f64>,
}

/// How far apart two pictures are, in the same levels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct PictureDifference {
    pub largest: f64,
    pub average: f64,
}

impl PictureDifference {
    /// The larger of each measure.
    pub(crate) fn worst(self, other: Self) -> Self {
        Self {
            largest: self.largest.max(other.largest),
            average: self.average.max(other.average),
        }
    }
}

struct Picture {
    width: u32,
    height: u32,
    /// Colors of each pixel, counting transparency.
    channels: usize,
    /// The value of full brightness.
    full: u16,
    /// What changes how the same values look: gamma, color profile and orientation.
    meaning: String,
    /// One byte for each color, or two with the larger first when `full` needs them.
    samples: Vec<u8>,
}

fn read_png(file: &[u8]) -> Result<Picture, String> {
    // The limit of the library, 64 MB, covers the profile and the other notes of the file.
    let mut decoder = png::Decoder::new(Cursor::new(file));
    // Palettes become colors, and less than 8 bits become 8.
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().map_err(|e| e.to_string())?;
    let info = reader.info();
    // Even one frame can be another picture than the one that is read here.
    if info.animation_control.is_some() {
        return Err("it is an animation".into());
    }
    let (width, height) = (info.width, info.height);
    let bytes = reader
        .output_buffer_size()
        .filter(|&bytes| bytes <= MAX_PIXEL_BYTES)
        .ok_or("it is too large to compare")?;
    let mut samples = vec![0; bytes];
    let frame = reader.next_frame(&mut samples).map_err(|e| e.to_string())?;
    samples.truncate(frame.buffer_size());
    // The pixels may be complete in a file that is cut later.
    reader.finish().map_err(|e| e.to_string())?;
    // Some of this can come after the pixels.
    let info = reader.info();
    let digest = |bytes: &Option<std::borrow::Cow<[u8]>>| bytes.as_deref().map(sha256_hex);
    let meaning = format!(
        "{:?}",
        (
            &info.gama_chunk,
            &info.chrm_chunk,
            &info.srgb,
            &info.coding_independent_code_points,
            digest(&info.icc_profile),
            digest(&info.exif_metadata),
        )
    );
    Ok(Picture {
        width,
        height,
        channels: frame.color_type.samples(),
        full: match frame.bit_depth {
            png::BitDepth::Sixteen => u16::MAX,
            _ => 255,
        },
        meaning,
        samples,
    })
}

/// A binary PGM or PPM: `P6 width height full`, one space and the pixels.
fn read_pnm(file: &[u8], channels: usize) -> Option<Picture> {
    let mut at = 2;
    let mut number = || {
        loop {
            match file.get(at)? {
                b'#' => at += file[at..].iter().position(|b| *b == b'\n')?,
                b if b.is_ascii_whitespace() => at += 1,
                _ => break,
            }
        }
        let digits = file[at..].iter().take_while(|b| b.is_ascii_digit()).count();
        let text = std::str::from_utf8(&file[at..at + digits]).ok()?;
        at += digits;
        text.parse::<u32>().ok()
    };
    let (width, height, full) = (number()?, number()?, number()?);
    let full = u16::try_from(full).ok().filter(|full| *full > 0)?;
    file.get(at).filter(|b| b.is_ascii_whitespace())?;
    let samples = &file[at + 1..];
    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(channels * if full > 255 { 2 } else { 1 })?;
    let fits = if full > 255 {
        let (pairs, _) = samples.as_chunks::<2>();
        pairs.iter().all(|pair| u16::from_be_bytes(*pair) <= full)
    } else {
        samples.iter().all(|sample| u16::from(*sample) <= full)
    };
    (samples.len() == expected && fits).then(|| Picture {
        width,
        height,
        channels,
        full,
        meaning: String::new(),
        samples: samples.to_vec(),
    })
}

/// Whether the file says that it is one of the pictures this can read.
pub(crate) fn is_picture(file: &[u8]) -> bool {
    file.starts_with(b"\x89PNG") || file.starts_with(b"P5") || file.starts_with(b"P6")
}

/// Why a picture cannot be compared, if it cannot.
pub(crate) fn check_picture(file: &[u8]) -> Result<(), String> {
    read(file).map(|_| ())
}

fn read(file: &[u8]) -> Result<Picture, String> {
    let picture = match file {
        [0x89, b'P', b'N', b'G', ..] => read_png(file)?,
        [b'P', b'5', ..] => read_pnm(file, 1).ok_or("it is a damaged PGM")?,
        [b'P', b'6', ..] => read_pnm(file, 3).ok_or("it is a damaged PPM")?,
        _ => return Err("it is not a PNG, a PPM or a PGM".into()),
    };
    if picture.samples.is_empty() {
        return Err("it has no pixels".into());
    }
    Ok(picture)
}

impl Picture {
    fn difference(&self, other: &Self) -> Result<PictureDifference, String> {
        let shape = |p: &Self| (p.width, p.height, p.channels, p.full);
        if shape(self) != shape(other) || self.samples.len() != other.samples.len() {
            let words = |p: &Self| {
                format!(
                    "{}x{} with {} colors up to {}",
                    p.width, p.height, p.channels, p.full
                )
            };
            return Err(format!("{} became {}", words(self), words(other)));
        }
        if self.meaning != other.meaning {
            return Err("the gamma, the color profile or the orientation changed".into());
        }
        let (mut largest, mut sum) = (0, 0_u64);
        let mut add = |a: u16, b: u16| {
            let gap = a.abs_diff(b);
            largest = largest.max(gap);
            sum += u64::from(gap);
        };
        let count = if self.full > 255 {
            let (a, _) = self.samples.as_chunks::<2>();
            let (b, _) = other.samples.as_chunks::<2>();
            for (a, b) in a.iter().zip(b) {
                add(u16::from_be_bytes(*a), u16::from_be_bytes(*b));
            }
            a.len()
        } else {
            for (a, b) in self.samples.iter().zip(&other.samples) {
                add((*a).into(), (*b).into());
            }
            self.samples.len()
        };
        let full = f64::from(self.full);
        Ok(PictureDifference {
            largest: f64::from(largest) * 255.0 / full,
            average: sum as f64 * 255.0 / full / count as f64,
        })
    }
}

impl PictureLimits {
    pub(crate) fn check(&self) -> Result<(), String> {
        let valid = |limit: f64| (0.0..=255.0).contains(&limit);
        if valid(self.largest) && self.average.is_none_or(valid) {
            Ok(())
        } else {
            Err("the limits of a picture go from 0 to 255".into())
        }
    }

    /// How far apart two files are, or why they are not close enough.
    pub(crate) fn compare(
        &self,
        expected: &[u8],
        actual: &[u8],
    ) -> Result<PictureDifference, String> {
        let gap = read(expected)?.difference(&read(actual)?)?;
        if gap.largest > self.largest {
            return Err(format!(
                "a color is {:.2} levels away and the limit is {}",
                gap.largest, self.largest
            ));
        }
        match self.average {
            Some(limit) if gap.average > limit => Err(format!(
                "the colors are {:.4} levels away on average and the limit is {limit}",
                gap.average
            )),
            _ => Ok(gap),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(
        size: (u32, u32),
        pixels: &[u8],
        set: impl Fn(&mut png::Encoder<'_, &mut Vec<u8>>),
    ) -> Vec<u8> {
        let mut file = Vec::new();
        let mut encoder = png::Encoder::new(&mut file, size.0, size.1);
        encoder.set_color(png::ColorType::Rgb);
        set(&mut encoder);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(pixels).unwrap();
        writer.finish().unwrap();
        file
    }

    /// The same file with a note after the pixels that says which side is up.
    fn with_orientation(file: &[u8], side: u8) -> Vec<u8> {
        let exif = [
            &b"MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0"[..],
            &[side],
            &[0; 6],
        ]
        .concat();
        let mut end = Vec::new();
        let mut encoder = png::Encoder::new(&mut end, 1, 1);
        encoder.set_color(png::ColorType::Grayscale);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_chunk(png::chunk::ChunkType(*b"eXIf"), &exif)
            .unwrap();
        drop(writer);
        let at = end.windows(4).position(|name| name == b"eXIf").unwrap() - 4;
        let chunk = &end[at..at + 12 + exif.len()];
        let (body, tail) = file.split_at(file.len() - 12);
        [body, chunk, tail].concat()
    }

    const LIMITS: PictureLimits = PictureLimits {
        largest: 2.0,
        average: Some(0.5),
    };

    #[test]
    fn the_pixels_count_and_not_how_they_are_compressed() {
        let pixels: Vec<u8> = (0..=255).cycle().take(64 * 64 * 3).collect();
        let small = png((64, 64), &pixels, |e| {
            e.set_compression(png::Compression::High)
        });
        let quick = png((64, 64), &pixels, |e| {
            e.set_compression(png::Compression::NoCompression);
        });
        assert_ne!(small, quick);
        let exact = PictureLimits::default();
        assert_eq!(exact.compare(&small, &quick), Ok(Default::default()));
    }

    #[test]
    fn both_limits_have_to_hold() {
        let before = png((2, 1), &[10; 6], |_| {});
        let gap = |pixels: &[u8]| LIMITS.compare(&before, &png((2, 1), pixels, |_| {}));
        let near = gap(&[12, 10, 10, 10, 10, 9]).unwrap();
        assert_eq!((near.largest, near.average), (2.0, 0.5));
        assert!(gap(&[13, 10, 10, 10, 10, 10]).unwrap_err().contains("3.00"));
        assert!(
            gap(&[12, 9, 9, 10, 10, 10])
                .unwrap_err()
                .contains("average")
        );
    }

    #[test]
    fn another_shape_or_meaning_is_never_close() {
        let any = PictureLimits {
            largest: 255.0,
            average: None,
        };
        let before = png((2, 1), &[10; 6], |_| {});
        for other in [
            png((1, 2), &[10; 6], |_| {}),
            png((2, 1), &[10; 8], |e| e.set_color(png::ColorType::Rgba)),
            png((2, 1), &[10; 12], |e| e.set_depth(png::BitDepth::Sixteen)),
            png((2, 1), &[10; 6], |e| {
                e.set_source_gamma(png::ScaledFloat::new(1.0));
            }),
            before[..before.len() / 2].to_vec(),
            before[..before.len() - 12].to_vec(),
            b"P6 2 1 255\n0123456".to_vec(),
            b"text".to_vec(),
            png((2, 1), &[10; 6], |e| e.set_animated(1, 0).unwrap()),
            with_orientation(&before, 6),
        ] {
            assert!(any.compare(&before, &other).is_err(), "{other:02x?}");
        }
    }

    #[test]
    fn deep_and_plain_pictures_use_the_same_levels() {
        let deep = |value: u16| {
            let pixels: Vec<u8> = std::iter::repeat_n(value.to_be_bytes(), 3)
                .flatten()
                .collect();
            png((1, 1), &pixels, |e| e.set_depth(png::BitDepth::Sixteen))
        };
        let gap = LIMITS.compare(&deep(1000), &deep(1064)).unwrap();
        assert!((gap.largest - 64.0 / 257.0).abs() < 1e-9);
        assert!(LIMITS.compare(&deep(0), &deep(257 * 3)).is_err());

        let plain = LIMITS.compare(
            b"P5 # note\n4 1 255\n\x01\x02\x03\x04",
            b"P5 4 1 255\n\x01\x02\x03\x05",
        );
        assert_eq!(plain.unwrap().average, 0.25);
        let percent = LIMITS.compare(b"P5 1 1 100\n\x32", b"P5 1 1 100\n\x33");
        assert!(percent.unwrap_err().contains("2.55"));
        assert!(LIMITS.compare(b"P5 0 0 255\n", b"P5 0 0 255\n").is_err());
        assert!(
            check_picture(b"P5 1 1 100\n\x65").is_err(),
            "above its own maximum"
        );
        let turned = with_orientation(&deep(0), 6);
        assert!(LIMITS.compare(&turned, &turned).is_ok());
    }
}
