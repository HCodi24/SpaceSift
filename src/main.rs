mod analysis;
use analysis::{Engine, Reply};
use ort::session::RunOptions;
use rmcp::{RoleServer, service::RequestContext};
use std::{path::PathBuf, time::Duration};
use tokio::sync::Mutex;
mod depth;
mod geometry;
mod evidence;
mod photo;
mod regions;
mod multiview;

use rmcp::{
    ServerHandler, ServiceExt,
    handler::server::wrapper::Parameters,
    model::{CallToolResult, Implementation, ServerCapabilities, ServerInfo},
    schemars, tool, tool_handler, tool_router,
    transport::stdio,
};
use serde_json::json;
use std::{collections::HashMap, env, path::Path, sync::Arc};

const USAGE: &str = "spacesift --version | spacesift serve [--model <onnx>] [--review <sheet>] [--image <id> <local-file>]...";
const MAX_FILES: usize = 5;

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Analyze {
    /// A case-sensitive ID assigned by the host for this session, never a path or URL.
    image_id: String,
    /// Include a grayscale depth thumbnail. Brighter pixels are closer.
    #[serde(default)]
    preview: bool,
    /// Include an RGB preview shaded by relative depth with local edges emphasized.
    #[serde(default)]
    detail_preview: bool,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Views {
    image_ids: Vec<String>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Inspect {
    analysis_id: String,
    #[serde(rename = "box")]
    area: [f64; 4],
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct Compare {
    analysis_id: String,
    a: [f64; 4],
    b: [f64; 4],
    /// Up to seven additional [a,b] pairs. Batch replies follow input order.
    #[serde(default)]
    extra: Vec<[[f64; 4]; 2]>,
}

struct SpaceSift {
    photos: HashMap<String, Result<Arc<photo::Photo>, &'static str>>,
    engine: Arc<Mutex<Engine>>,
}

impl SpaceSift {
    fn start(mut args: impl Iterator<Item = String>) -> Result<Self, &'static str> {
        let mut model = None;
        let mut review = None;
        let mut photos = HashMap::new();
        while let Some(flag) = args.next() {
            if flag == "--review" && review.is_none() {
                review = Some(args.next().ok_or(USAGE)?);
                continue;
            }
            if flag == "--model" && model.is_none() {
                model = Some(PathBuf::from(args.next().ok_or(USAGE)?));
                continue;
            }
            if flag != "--image" {
                return Err(USAGE);
            }
            let id = args.next().ok_or(USAGE)?;
            let path = args.next().ok_or(USAGE)?;
            if !(1..=64).contains(&id.len())
                || !id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            {
                return Err("Invalid image ID");
            }
            if photos.contains_key(&id) {
                return Err("Duplicate image ID");
            }
            if photos.len() == MAX_FILES {
                return Err("At most five images per session");
            }
            photos.insert(id, photo::Photo::load(Path::new(&path)).map(Arc::new));
        }
        let mut engine = Engine::new(model);
        // A review sheet is never granted an image ID or used for inference.
        engine.views = review
            .and_then(|path| photo::Photo::load(Path::new(&path)).ok()?.decode().ok())
            .and_then(geometry::views);
        Ok(Self {
            photos,
            engine: Arc::new(Mutex::new(engine)),
        })
    }
}

fn failed(code: &str) -> CallToolResult {
    CallToolResult::structured_error(json!({"error":code}))
}

// A dropped MCP request must also stop a running native inference.
struct Cancel(Arc<RunOptions>);
impl Drop for Cancel {
    fn drop(&mut self) {
        let _ = self.0.terminate();
    }
}

#[tool_router]
impl SpaceSift {
    #[tool(description = "Match 3 to 5 distinct granted views of one object. Returns sparse relative XYZ, supporting image indices and approximate cameras, never mm. Insufficient means use photos only. foreground detail_boxes are candidate image regions [left,top,right,bottom] in 0..1 for inspect_region, not part labels.",
        annotations(read_only_hint = true, destructive_hint = false, open_world_hint = false))]
    async fn reconstruct_views(&self, Parameters(args): Parameters<Views>, ctx: RequestContext<RoleServer>) -> Result<CallToolResult, rmcp::ErrorData> {
        let ids = args.image_ids;
        if !(3..=MAX_FILES).contains(&ids.len()) || ids.iter().enumerate().any(|(i,s)| ids[..i].contains(s)) {
            return Ok(failed("invalid_view_count"));
        }
        let mut frames = Vec::new();
        for id in &ids {
            match self.photos.get(id) {
                Some(Ok(photo)) => frames.push(photo.clone()),
                Some(Err(code)) => return Ok(failed(code)),
                None => return Ok(failed("image_not_granted")),
            }
        }
        let result = tokio::select! {
            _ = ctx.ct.cancelled() => return Ok(failed("cancelled")),
            value = tokio::time::timeout(Duration::from_secs(25), multiview::run(frames)) => value,
        };
        Ok(match result {
            Ok(Ok(mut data)) => {
                data["image_ids"] = json!(ids);
                CallToolResult::structured(data)
            },
            Ok(Err(code)) => failed(code),
            Err(_) => failed("analysis_timeout"),
        })
    }

    #[tool(
        description = "Analyze a granted image ID, returning oriented RGB dimensions and relative inverse depth if a model is configured. Optionally include a preview. Never infer millimetres.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    async fn analyze_image(
        &self,
        Parameters(args): Parameters<Analyze>,
        ctx: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, rmcp::ErrorData> {
        let photo = match self.photos.get(&args.image_id) {
            Some(Ok(photo)) => Arc::clone(photo),
            Some(Err(code)) => return Ok(failed(code)),
            None => return Ok(failed("image_not_granted")),
        };
        let mut engine = tokio::select! {
            _ = ctx.ct.cancelled() => return Ok(failed("cancelled")),
            lock = self.engine.clone().lock_owned() => lock,
        };
        let Ok(options) = RunOptions::new() else {
            return Ok(failed("runtime_unavailable"));
        };
        let cancel = Cancel(Arc::new(options));
        let run = cancel.0.clone();
        let task = tokio::task::spawn_blocking(move || {
            engine.analyze(&photo, args.image_id, args.preview, args.detail_preview, &run)
        });
        let reply = tokio::select! {
            _=ctx.ct.cancelled()=> Err("cancelled"),
            _=tokio::time::sleep(Duration::from_secs(60))=>Err("analysis_timeout"),
            result=task=>result.unwrap_or(Err("analysis_failed")),
        };
        Ok(reply.unwrap_or_else(failed))
    }

    #[tool(
        description = "Inspect a region using its analysis_id and box [left,top,right,bottom] in oriented image fractions 0..1. Returns RGB crop, relative inverse depth median and warnings.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    async fn inspect_region(
        &self,
        Parameters(args): Parameters<Inspect>,
    ) -> Result<CallToolResult, rmcp::ErrorData> {
        let engine = self.engine.clone().lock_owned().await;
        let reply = tokio::task::spawn_blocking(move || -> Reply {
            engine.find(&args.analysis_id)?.inspect(args.area)
        })
        .await
        .unwrap_or(Err("crop_failed"));
        Ok(reply.unwrap_or_else(failed))
    }

    #[tool(
        description = "Compare two boxes a,b [left,top,right,bottom], normalized 0..1 in the same oriented image. Reports which is closer to the camera, or unknown.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    async fn compare_regions(
        &self,
        Parameters(args): Parameters<Compare>,
    ) -> Result<CallToolResult, rmcp::ErrorData> {
        if args.extra.len() > 7 {
            return Ok(failed("too_many_pairs"));
        }
        let engine = self.engine.lock().await;
        if !args.extra.is_empty() {
            let result = engine.find(&args.analysis_id).map(|entry| {
                let pairs: Vec<_> = std::iter::once([args.a, args.b])
                    .chain(args.extra)
                    .map(|[a, b]| entry.compact(a, b))
                    .collect();
                CallToolResult::structured(json!({"pairs":pairs}))
            });
            return Ok(result.unwrap_or_else(failed));
        }
        Ok(engine
            .find(&args.analysis_id)
            .and_then(|entry| entry.compare(args.a, args.b))
            .unwrap_or_else(failed))
    }
}

#[tool_handler]
impl ServerHandler for SpaceSift {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("spacesift", env!("CARGO_PKG_VERSION")))
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("--version") if args.next().is_none() => {
            println!("spacesift {}", env!("CARGO_PKG_VERSION"))
        }
        Some("serve") => {
            SpaceSift::start(args)?
                .serve(stdio())
                .await?
                .waiting()
                .await?;
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}
