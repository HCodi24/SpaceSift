use image::{RgbImage, imageops};
use serde_json::{Value, json};

pub struct Outline {
    aspect: f64,
    bounds: [u32; 4],
    // Left and right edges by horizontal band, in percent of the detected span.
    bands: [[i32; 2]; 8],
    vertical: Vec<u32>,
    horizontal: Vec<u32>,
}

fn peaks(counts: &[usize], min: usize) -> Vec<u32> {
    let mut indices: Vec<_> = (0..counts.len()).filter(|&i| counts[i] >= min).collect();
    indices.sort_by_key(|&i| std::cmp::Reverse(counts[i]));
    let mut result = Vec::new();
    for i in indices {
        let p = (100 * i / counts.len()) as u32;
        if result.iter().all(|&q| p.abs_diff(q) > 3) {
            result.push(p);
            if result.len() == 5 {
                break;
            }
        }
    }
    result.sort();
    result
}

pub fn extract(rgb: &RgbImage) -> Option<Outline> {
    if rgb.width().min(rgb.height()) < 16 {
        return None;
    }
    let img = imageops::thumbnail(rgb, 160, 160);
    let gray = imageops::grayscale(&img);
    let mut rows = vec![0; 160];
    let mut cols = vec![0; 160];
    let mut points = Vec::new();
    let pixel = |x, y| gray.get_pixel(x, y)[0];
    for y in 1..159 {
        for x in 1..159 {
            let dx = pixel(x - 1, y).abs_diff(pixel(x + 1, y));
            let dy = pixel(x, y - 1).abs_diff(pixel(x, y + 1));
            if dx.max(dy) < 28 {
                continue;
            }
            if dx > dy {
                cols[x as usize] += 1;
            } else {
                rows[y as usize] += 1;
            }
            points.push((x, y));
        }
    }
    if points.len() < 64 || points.len() > 12000 {
        return None;
    }
    let trim = points.len() / 100;
    points.sort_unstable_by_key(|p| p.0);
    let (l, r) = (points[trim].0, points[points.len() - 1 - trim].0);
    points.sort_unstable_by_key(|p| p.1);
    let (t, b) = (points[trim].1, points[points.len() - 1 - trim].1);
    if r - l < 12 || b - t < 12 {
        return None;
    }
    let mut bands = [[100, 0]; 8];
    for (x, y) in points {
        if x < l || x > r || y < t || y > b {
            continue;
        }
        let span = &mut bands[((y - t) * 8 / (b - t + 1)) as usize];
        let p = ((x - l) * 100 / (r - l)) as i32;
        span[0] = span[0].min(p);
        span[1] = span[1].max(p);
    }
    if bands.iter().any(|s| s[0] > s[1]) {
        return None;
    }
    let aspect = (r - l) as f64 * rgb.width() as f64 / ((b - t) as f64 * rgb.height() as f64);
    Some(Outline {
        aspect,
        bounds: [l, t, r, b],
        bands,
        vertical: peaks(&cols, 20),
        horizontal: peaks(&rows, 20),
    })
}

pub type Views = [Option<Outline>; 4];

pub fn views(img: RgbImage) -> Option<Views> {
    let size = img.width() / 2;
    if img.width() != img.height() || size < 16 || size * 2 != img.width() {
        return None;
    }
    Some(std::array::from_fn(|i| {
        let tile = imageops::crop_imm(&img, i as u32 % 2 * size, i as u32 / 2 * size, size, size)
            .to_image();
        extract(&tile)
    }))
}

pub fn report(outline: Option<&Outline>, views: Option<&Views>) -> Value {
    let Some(o) = outline else {
        return Value::Null;
    };
    let mut result = o.summary();
    if let Some(views) = views {
        let mut review = json!({});
        for (name, view) in ["front_oblique", "front", "right", "rear_oblique"]
            .into_iter()
            .zip(views)
        {
            let Some(v) = view else {
                review[name] = Value::Null;
                continue;
            };
            let gaps = o
                .bands
                .iter()
                .zip(v.bands)
                .map(|(a, b)| (a[0] - b[0]).abs() + (a[1] - b[1]).abs());
            let (worst, _) = gaps.clone().enumerate().max_by_key(|&(_, g)| g).unwrap();
            let total = gaps.sum::<i32>();
            review[name] = json!({"aspect_delta_pct":((v.aspect/o.aspect-1.)*100.).round() as i32,
                "mean_edge_gap_pct":(total as f64*10./16.).round()/10.,"worst_band_1_to_8":(total>0).then_some(worst+1)});
        }
        result["review_2d"] = review;
    }
    result
}

impl Outline {
    pub fn summary(&self) -> Value {
        json!({"edge_box_pct":self.bounds.map(|n|(100*n+80)/160),
               "vertical_x_pct":self.vertical,"horizontal_y_pct":self.horizontal,
               "band_width_pct":self.bands.map(|[l,r]|r-l)})
    }
}

#[test]
fn rectangle_and_blank() {
    let mut image = RgbImage::new(320, 320);
    assert!(extract(&image).is_none());
    for y in 40..280 {
        for x in 80..240 {
            image.put_pixel(x, y, image::Rgb([255; 3]));
        }
    }
    let shape = extract(&image).unwrap();
    // One sample either side of the boundary can have the largest gradient.
    for (actual, expected) in [(&shape.vertical, [25, 75]), (&shape.horizontal, [12, 87])] {
        assert_eq!(actual.len(), 2);
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(&a, b)| a.abs_diff(b) <= 1)
        );
    }
    assert_eq!(shape.bands, [[0, 100]; 8]);
    let mut sheet = RgbImage::new(640, 640);
    imageops::replace(&mut sheet, &image, 320, 0);
    let wide = imageops::resize(&image, 240, 160, imageops::FilterType::Nearest);
    imageops::replace(&mut sheet, &wide, 40, 80);
    let data = report(Some(&shape), views(sheet).as_ref());
    assert_eq!(data["review_2d"]["front"]["mean_edge_gap_pct"], 0.0);
    assert!(
        data["review_2d"]["front_oblique"]["aspect_delta_pct"]
            .as_i64()
            .unwrap()
            > 40
    );
    assert!(data["review_2d"]["right"].is_null());
}
