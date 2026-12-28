use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, RgbImage};
use std::{
    fs::{self, File},
    io::{Cursor, Read},
    path::Path,
};

const MAX_BYTES: u64 = 10 * 1024 * 1024;
const MAX_EDGE: u32 = 8192;
const MAX_PIXELS: u64 = 24_000_000;

pub struct Photo {
    bytes: Vec<u8>,
    pub format: ImageFormat,
}

fn check_path(path: &Path) -> Result<(), &'static str> {
    #[cfg(windows)]
    {
        use std::path::{Component, Prefix};
        for part in path.components() {
            match part {
                Component::Prefix(p) if !matches!(p.kind(), Prefix::Disk(_)) => {
                    return Err("not_local");
                }
                Component::Normal(name) if name.to_string_lossy().contains(':') => {
                    return Err("not_local");
                }
                _ => {}
            }
        }
    }
    for part in path.ancestors().filter(|p| !p.as_os_str().is_empty()) {
        let meta = fs::symlink_metadata(part).map_err(|_| "file_unavailable")?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if meta.file_attributes() & 0x400 != 0 {
                return Err("link_denied");
            }
        }
        if meta.is_symlink() {
            return Err("link_denied");
        }
        if part == path && !meta.is_file() {
            return Err("not_a_file");
        }
    }
    Ok(())
}

impl Photo {
    pub fn load(path: &Path) -> Result<Self, &'static str> {
        check_path(path)?;
        let file = File::open(path).map_err(|_| "file_unavailable")?;
        if file.metadata().map_err(|_| "file_unavailable")?.len() > MAX_BYTES {
            return Err("file_too_large");
        }
        // Snapshot the grant once. Later tool calls never reopen a path.
        let mut bytes = Vec::new();
        file.take(MAX_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "file_unavailable")?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err("file_too_large");
        }
        let format = image::guess_format(&bytes).map_err(|_| "invalid_image")?;
        if !matches!(
            format,
            ImageFormat::Jpeg | ImageFormat::Png | ImageFormat::WebP
        ) {
            return Err("unsupported_format");
        }
        if ImageFormat::from_path(path).ok() != Some(format) {
            return Err("format_mismatch");
        }
        Ok(Self { bytes, format })
    }

    pub fn decode(&self) -> Result<RgbImage, &'static str> {
        let mut limits = Limits::default();
        limits.max_image_width = Some(MAX_EDGE);
        limits.max_image_height = Some(MAX_EDGE);
        limits.max_alloc = Some(192 * 1024 * 1024);
        let mut reader = ImageReader::with_format(Cursor::new(&self.bytes), self.format);
        reader.limits(limits);
        let mut decoder = reader.into_decoder().map_err(decode_error)?;
        let (w, h) = decoder.dimensions();
        if w == 0 || h == 0 || u64::from(w) * u64::from(h) > MAX_PIXELS {
            return Err("invalid_dimensions");
        }
        let orientation = decoder.orientation().map_err(decode_error)?;
        let mut image = DynamicImage::from_decoder(decoder).map_err(decode_error)?;
        image.apply_orientation(orientation);
        Ok(image.into_rgb8())
    }
}

fn decode_error(error: image::ImageError) -> &'static str {
    match error {
        image::ImageError::Limits(_) => "image_too_large",
        _ => "invalid_image",
    }
}
