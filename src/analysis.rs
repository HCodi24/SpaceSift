use crate::{
    depth,
    photo::Photo,
    regions::{self, DepthMap},
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{DynamicImage, GrayImage, ImageFormat, RgbImage};
use ort::session::{RunOptions, Session};
use rmcp::model::{CallToolResult, Content};
use serde_json::json;
use std::{collections::VecDeque, io::Cursor, path::PathBuf};
use uuid::Uuid;

pub type Reply = Result<CallToolResult, &'static str>;

#[derive(Default)]
pub struct Engine {
    pub views: Option<crate::geometry::Views>,
    pub model: Option<PathBuf>,
    session: Option<Session>,
    entries: VecDeque<Analysis>,
}

pub struct Analysis {
    outline: serde_json::Value,
    id: String,
    image_id: String,
    rgb: RgbImage,
    depth: DepthMap,
}

fn picture(mut result: CallToolResult, image: DynamicImage) -> Reply {
    let mut png = Cursor::new(Vec::new());
    image
        .thumbnail(384, 384)
        .write_to(&mut png, ImageFormat::Png)
        .map_err(|_| "preview_failed")?;
    result.content.push(Content::image(
        STANDARD.encode(png.into_inner()),
        "image/png",
    ));
    Ok(result)
}

impl Analysis {
    pub fn compact(&self, a: [f64; 4], b: [f64; 4]) -> serde_json::Value {
        match self.depth.compare(a, b) {
            Ok(v) => json!({"closer":v["closer"],"reason":v["reason"]}),
            Err(code) => json!({"error":code}),
        }
    }

    pub fn inspect(&self, area: [f64; 4]) -> Reply {
        let [x, y, r, b] = regions::bounds(area, self.depth.width, self.depth.height)?;
        let crop = image::imageops::crop_imm(&self.rgb, x, y, r - x, b - y).to_image();
        let mut stats = self.depth.inspect(area)?;
        stats["depth_type"] = json!("relative_inverse");
        stats["analysis_id"] = json!(self.id);
        picture(CallToolResult::structured(stats), crop.into())
    }

    pub fn compare(&self, a: [f64; 4], b: [f64; 4]) -> Reply {
        let mut data = self.depth.compare(a, b)?;
        data["analysis_id"] = json!(self.id);
        Ok(CallToolResult::structured(data))
    }

    fn describe(&self, photo: &Photo, preview: bool, detail: bool, cached: bool) -> Reply {
        let (width, height) = self.rgb.dimensions();
        let [w, h] = depth::input_size(width, height)?;
        let (evidence, overlay) = crate::evidence::extract(&self.rgb, Some(&self.depth), detail);
        let mut result = CallToolResult::structured(json!({
            "evidence_2d":evidence,
            "image_id":self.image_id,"analysis_id":self.id,"width":width,"height":height,
            "format":photo.format.to_mime_type(),"color":"RGB8","cached":cached,
            "model":"depth-anything-v2-small-quantized","revision":depth::REVISION,
            "depth_status":"ready","depth_type":"relative_inverse",
            "edges_2d":self.outline,
            "near_pct_grid":self.depth.grid(),
            "warnings":["Relative to this image only. Higher and brighter means closer. Not metric."],
            "transform":{"input_wh":[w,h],"scale_xy":[w as f64/width as f64,h as f64/height as f64],"padding_ltrb":[0,0,0,0]}
        }));
        if let Some(img) = overlay {
            result=picture(result,img.into())?;
        }
        if !preview {
            return Ok(result);
        }
        let gray = GrayImage::from_fn(width, height, |x, y| {
            image::Luma([(self.depth.values[(y * width + x) as usize] * 255.).round() as u8])
        });
        picture(result, gray.into())
    }
}

impl Engine {
    pub fn new(model: Option<PathBuf>) -> Self {
        Self {
            model,
            ..Default::default()
        }
    }

    pub fn find(&self, id: &str) -> Result<&Analysis, &'static str> {
        self.entries
            .iter()
            .find(|entry| entry.id == id)
            .ok_or("analysis_not_found")
    }

    pub fn analyze(
        &mut self,
        photo: &Photo,
        image_id: String,
        preview: bool,
        detail: bool,
        options: &RunOptions,
    ) -> Reply {
        if let Some(entry) = self.entries.iter().find(|e| e.image_id == image_id) {
            return entry.describe(photo, preview, detail, true);
        }
        let rgb = photo.decode()?;
        let outline =
            crate::geometry::report(crate::geometry::extract(&rgb).as_ref(), self.views.as_ref());
        let Some(path) = &self.model else {
            let mut metadata = json!({
                "image_id":image_id,"format":photo.format.to_mime_type(),
                "width":rgb.width(),"height":rgb.height(),"color":"RGB8","depth_status":"model_unavailable"
            });
            if !outline.is_null() {
                metadata["edges_2d"] = outline;
            }
            let (evidence,overlay)=crate::evidence::extract(&rgb,None,detail);
            if rgb.width().min(rgb.height()) >= 10 {
                metadata["evidence_2d"]=evidence;
            }
            let result=CallToolResult::structured(metadata);
            return match overlay {
                Some(img)=>picture(result,img.into()),
                None=>Ok(result),
            };
        };
        let session = match self.session.as_mut() {
            Some(s) => s,
            None => self.session.insert(depth::load(path)?),
        };
        let map = depth::infer(session, &rgb, options)?;
        let entry = Analysis {
            outline,
            id: Uuid::new_v4().to_string(),
            image_id,
            rgb,
            depth: map,
        };
        let result = entry.describe(photo, preview, detail, false)?;
        // Bound the combined RGB and f32 depth cache to 24 million source pixels.
        while self
            .entries
            .iter()
            .map(|a| a.depth.values.len())
            .sum::<usize>()
            + entry.depth.values.len()
            > 24_000_000
        {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
        Ok(result)
    }
}
