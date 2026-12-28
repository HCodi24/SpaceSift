use crate::regions::DepthMap;
use image::{
    ImageBuffer, Luma, RgbImage,
    imageops::{FilterType, resize},
};
use ort::{
    session::{RunOptions, Session},
    value::Tensor,
};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

pub const REVISION: &str = "4472b7362082ad9968fee890ca0f1e5aca36b93d";
pub const SHA: &str = "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d";

pub fn load(path: &Path) -> Result<Session, &'static str> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|_| "model_unavailable")?
        .take(27_258_802)
        .read_to_end(&mut bytes)
        .map_err(|_| "model_unavailable")?;
    if format!("{:x}", Sha256::digest(&bytes)) != SHA {
        return Err("model_checksum_mismatch");
    }
    Session::builder()
        .map_err(|_| "runtime_unavailable")?
        .with_intra_threads(4)
        .map_err(|_| "runtime_unavailable")?
        .commit_from_memory(&bytes)
        .map_err(|_| "model_load_failed")
}

// DPT chooses the scale closest to 1, then rounds both edges to a patch multiple.
// Cap pathological aspect ratios so attention tensors stay bounded.
pub fn input_size(w: u32, h: u32) -> Result<[u32; 2], &'static str> {
    let (x, y) = (518. / w as f64, 518. / h as f64);
    let scale = if (1. - x).abs() < (1. - y).abs() {
        x
    } else {
        y
    };
    let scale = scale.min(896. / w.max(h) as f64);
    let edge = |n: u32| (n as f64 * scale / 14.).round_ties_even() as u32 * 14;
    let size = [edge(w), edge(h)];
    if size.contains(&0) {
        return Err("unsupported_aspect_ratio");
    }
    Ok(size)
}

fn input(rgb: &RgbImage, size: [u32; 2]) -> Vec<f32> {
    let [w, h] = size;
    let resized = resize(rgb, w, h, FilterType::CatmullRom);
    let n = (w * h) as usize;
    let mut values = vec![0.; 3 * n];
    for (i, pixel) in resized.pixels().enumerate() {
        for c in 0..3 {
            values[c * n + i] =
                (pixel[c] as f32 / 255. - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c];
        }
    }
    values
}

pub fn infer(
    session: &mut Session,
    rgb: &RgbImage,
    options: &RunOptions,
) -> Result<DepthMap, &'static str> {
    let (width, height) = rgb.dimensions();
    let [w, h] = input_size(width, height)?;
    let tensor = Tensor::from_array(([1usize, 3, h as usize, w as usize], input(rgb, [w, h])))
        .map_err(|_| "invalid_tensor")?;
    let outputs = session
        .run_with_options(ort::inputs![tensor], options)
        .map_err(|_| "inference_failed")?;
    let (shape, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|_| "invalid_output")?;
    if **shape != [1, h as i64, w as i64] || data.iter().any(|v| !v.is_finite()) {
        return Err("invalid_output");
    }
    let min = data.iter().copied().fold(f32::INFINITY, f32::min);
    let max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max - min <= f32::EPSILON {
        return Err("flat_depth_map");
    }
    let normalized = data
        .iter()
        .map(|v| (v - min) / (max - min))
        .collect::<Vec<_>>();
    let map = ImageBuffer::<Luma<f32>, _>::from_raw(w, h, normalized).ok_or("invalid_output")?;
    let values = resize(&map, width, height, FilterType::Triangle).into_raw();
    Ok(DepthMap {
        width,
        height,
        values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dpt_dimensions_and_channels() {
        assert_eq!(input_size(416, 624), Ok([350, 518]));
        assert_eq!(input_size(624, 416), Ok([518, 350]));
        assert_eq!(input_size(8192, 1), Err("unsupported_aspect_ratio"));
        let rgb = RgbImage::from_pixel(2, 3, image::Rgb([255, 128, 0]));
        let data = input(&rgb, [14, 28]);
        for (channel, v) in data.chunks_exact(14 * 28).zip([2.24891, 0.20518, -1.80444]) {
            assert!(channel.iter().all(|x| (x - v).abs() < 0.0001));
        }
    }
}
