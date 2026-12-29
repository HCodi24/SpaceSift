use serde::Serialize;
use serde_json::{Value, json};

pub struct DepthMap {
    pub width: u32,
    pub height: u32,
    /// Inverse depth normalized over this image. Larger values are closer.
    pub values: Vec<f32>,
}

/// Oriented image coordinates, with exclusive right and bottom edges.
pub fn bounds(area: [f64; 4], width: u32, height: u32) -> Result<[u32; 4], &'static str> {
    let [l, t, r, b] = area;
    if width == 0
        || height == 0
        || l >= r
        || t >= b
        || !area.iter().all(|v| (0.0..=1.0).contains(v))
    {
        return Err("invalid_box");
    }
    // Undo division roundoff so a normalized 5x5 annotation stays exactly 5x5.
    let edge = |v: f64, n: u32| {
        let px = v * f64::from(n);
        if (px - px.round()).abs() < 1e-8 {
            px.round()
        } else {
            px
        }
    };
    let x = (edge(l, width).floor() as u32).min(width - 1);
    let y = (edge(t, height).floor() as u32).min(height - 1);
    Ok([
        x,
        y,
        (edge(r, width).ceil() as u32).max(x + 1),
        (edge(b, height).ceil() as u32).max(y + 1),
    ])
}

#[derive(Serialize)]
struct Region {
    bounds_px: [u32; 4],
    sampled: usize,
    valid: usize,
    median: Option<f32>,
    iqr: Option<f32>,
    warnings: Vec<&'static str>,
}

impl DepthMap {
    /// Row-major cell medians. Suppress areas mixing several depth layers.
    pub fn grid(&self) -> [[Option<u8>; 4]; 4] {
        std::array::from_fn(|y| std::array::from_fn(|x| {
            let l = x as f64 / 4.;
            let t = y as f64 / 4.;
            let cell = self.stats([l,t,l+0.25,t+0.25]).ok()?;
            if cell.iqr? > 0.12 { return None; }
            Some((cell.median? * 100.).round() as u8)
        }))
    }
    fn stats(&self, area: [f64; 4]) -> Result<Region, &'static str> {
        let [l, t, r, b] = bounds(area, self.width, self.height)?;
        if self.values.len() as u64 != u64::from(self.width) * u64::from(self.height) {
            return Err("invalid_depth_map");
        }
        // Sample cell centers. Small boxes include every pixel, even on thin parts.
        let (w, h) = (r - l, b - t);
        let (nx, ny) = (w.min(128), h.min(128));
        let sampled = (nx * ny) as usize;
        let mut values = Vec::with_capacity(sampled);
        for j in 0..ny {
            let y = t + (2 * j + 1) * h / (2 * ny);
            for i in 0..nx {
                let x = l + (2 * i + 1) * w / (2 * nx);
                let z = self.values[y as usize * self.width as usize + x as usize];
                if (0.0..=1.0).contains(&z) {
                    values.push(z);
                }
            }
        }
        values.sort_unstable_by(f32::total_cmp);
        let valid = values.len();
        let mut warnings = Vec::new();
        if valid < 5 || valid * 2 < sampled {
            warnings.push("insufficient_samples");
            return Ok(Region {
                bounds_px: [l, t, r, b],
                sampled,
                valid,
                median: None,
                iqr: None,
                warnings,
            });
        }
        let median = (values[(valid - 1) / 2] + values[valid / 2]) / 2.0;
        let q = (valid - 1) / 4;
        let iqr = values[valid - 1 - q] - values[q];
        if iqr > 0.12 {
            warnings.push("possible_mixed_depths");
        }
        if w == 1 || h == 1 {
            warnings.push("thin_region");
        }
        Ok(Region {
            bounds_px: [l, t, r, b],
            sampled,
            valid,
            median: Some(median),
            iqr: Some(iqr),
            warnings,
        })
    }

    pub fn inspect(&self, area: [f64; 4]) -> Result<Value, &'static str> {
        Ok(json!(self.stats(area)?))
    }

    pub fn compare(&self, a: [f64; 4], b: [f64; 4]) -> Result<Value, &'static str> {
        let a = self.stats(a)?;
        let b = self.stats(b)?;
        let [l, t, r, d] = a.bounds_px;
        let [x, y, u, v] = b.bounds_px;
        let overlap = l < u && x < r && t < v && y < d;
        let (closer, reason) = match (a.median, b.median, a.iqr, b.iqr) {
            _ if overlap => ("unknown", "overlapping_regions"),
            (Some(ma), Some(mb), Some(qa), Some(qb)) => {
                let gap = ma - mb;
                if qa.max(qb) > 0.28 {
                    ("unknown", "mixed_depths")
                } else if gap.abs() <= 0.045_f32.max((qa + qb) * 0.5) {
                    ("unknown", "indistinguishable_depths")
                } else {
                    (if gap > 0.0 { "a" } else { "b" }, "median_inverse_depth")
                }
            }
            _ => ("unknown", "insufficient_samples"),
        };
        let summary = match closer {
            "a" => "Region A appears closer to the camera than B.",
            "b" => "Region B appears closer to the camera than A.",
            _ => "The depth order cannot be determined reliably.",
        };
        Ok(json!({"closer":closer, "reason":reason, "summary":summary, "a":a, "b":b}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEFT: [f64; 4] = [0.0, 0.0, 0.5, 1.0];
    const RIGHT: [f64; 4] = [0.5, 0.0, 1.0, 1.0];

    fn split(a: f32, b: f32) -> DepthMap {
        DepthMap {
            width: 10,
            height: 5,
            values: (0..50).map(|i| if i % 10 < 5 { a } else { b }).collect(),
        }
    }

    #[test]
    fn pixel_bounds_preserve_borders_and_reject_invalid_boxes() {
        for (w, h) in [(437, 624), (624, 437)] {
            let (x, y) = (f64::from(w), f64::from(h));
            assert_eq!(
                bounds([29. / x, 58. / y, 34. / x, 63. / y], w, h).unwrap(),
                [29, 58, 34, 63]
            );
            assert_eq!(
                bounds([1. - 5. / x, 0., 1., 5. / y], w, h).unwrap(),
                [w - 5, 0, w, 5]
            );
        }
        for area in [
            [-0.1, 0., 1., 1.],
            [0., 0., 1., 1.1],
            [0.4, 0., 0.4, 1.],
            [0., 0., f64::NAN, 1.],
        ] {
            assert_eq!(bounds(area, 20, 30), Err("invalid_box"));
        }
    }

    #[test]
    fn median_resists_outliers_and_order_reverses() {
        let mut map = split(0.9, 0.1);
        map.values[0] = 0.0;
        map.values[1] = f32::NAN;
        let result = map.compare(LEFT, RIGHT).unwrap();
        assert_eq!(result["closer"], "a");
        assert_eq!(result["a"]["valid"], 24);
        assert_eq!(result["a"]["iqr"], 0.0);
        assert_eq!(map.compare(RIGHT, LEFT).unwrap()["closer"], "b");
        assert_eq!(map.compare(LEFT, RIGHT).unwrap(), result);
    }

    #[test]
    fn abstains_on_mixed_sparse_overlapping_and_nearly_equal_depths() {
        let map = split(0.1, 0.9);
        let mixed = [0., 0., 0.7, 1.];
        let side = [0.7, 0., 1., 1.];
        assert_eq!(
            map.inspect(mixed).unwrap()["warnings"][0],
            "possible_mixed_depths"
        );
        assert_eq!(map.compare(mixed, side).unwrap()["reason"], "mixed_depths");
        assert_eq!(
            map.compare(mixed, RIGHT).unwrap()["reason"],
            "overlapping_regions"
        );
        assert_eq!(map.compare(LEFT, LEFT).unwrap()["closer"], "unknown");
        let tiny = [0., 0., 0.1, 0.2];
        assert_eq!(
            map.compare(tiny, RIGHT).unwrap()["reason"],
            "insufficient_samples"
        );
        for value in [0.5, 0.501, f32::NAN] {
            let flat = split(value, 0.5);
            assert_eq!(flat.compare(LEFT, RIGHT).unwrap()["closer"], "unknown");
            assert_eq!(flat.compare(RIGHT, LEFT).unwrap()["closer"], "unknown");
        }
    }
}
