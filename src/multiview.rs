use crate::photo::Photo;
use std::{path::PathBuf, process::Stdio, sync::Arc};
use tokio::io::AsyncWriteExt;

static SLOT: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

pub async fn run(frames: Vec<Arc<Photo>>) -> Result<serde_json::Value, &'static str> {
    let _guard = SLOT.lock().await;
    let python = std::env::var_os("SPACESIFT_PYTHON").map(PathBuf::from)
        .filter(|p| p.is_absolute() && p.is_file()).ok_or("multiview_disabled")?;
    // Never pass paths or model-supplied strings to the worker. Use the same
    // bounded, EXIF-oriented pixels as analyze_image, including on Windows.
    let mut cmd = tokio::process::Command::new(python);
    #[cfg(windows)]
    cmd.creation_flags(0x08000000);
    let mut child = cmd.args(["-I","-B","-c",include_str!("spacesift_views.py"),"--frames"])
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null())
        .kill_on_drop(true).spawn().map_err(|_|"multiview_unavailable")?;
    let mut stdin = child.stdin.take().ok_or("worker_stdin")?;
    for photo in frames {
        let frame = tokio::task::spawn_blocking(move || {
            let rgb = photo.decode()?;
            if rgb.width().max(rgb.height()) <= 1600 { return Ok(rgb); }
            Ok::<_, &'static str>(image::imageops::thumbnail(&rgb,
                (1600*rgb.width()/rgb.width().max(rgb.height())).max(1),
                (1600*rgb.height()/rgb.width().max(rgb.height())).max(1)))
        }).await.map_err(|_|"decode_failed")??;
        for bytes in [&frame.width().to_le_bytes()[..], &frame.height().to_le_bytes()[..], frame.as_raw()] {
            stdin.write_all(bytes).await.map_err(|_|"multiview_unavailable")?;
        }
    }
    drop(stdin);
    let out = child.wait_with_output().await.map_err(|_|"worker_failed")?;
    if !out.status.success() || out.stdout.len()>32768 {return Err("worker_failed")}
    serde_json::from_slice(&out.stdout).map_err(|_|"worker_output")
}
