mod support;
use image::RgbImage;
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};
use support::Client;
const EXE: &str = env!("CARGO_BIN_EXE_spacesift");

#[test]
#[ignore = "requires local model and saved 203842 renders"]
fn shelf_review_and_queue() {
    for id in [
        "0c263fe0-91f5-4085-99e6-5bb6bce0fbe6",
        "24b7fab7-6a65-4757-a7cc-990c8b50bb9d",
    ] {
        let mut cmd = Command::new(EXE);
        cmd.args([
            "serve",
            "--review",
            &format!("reports/mscad-ab/artifacts/{id}/final.png"),
        ]);
        let mut client = Client::configured(
            cmd,
            Some(Path::new("models/model.onnx")),
            &[("original", Path::new("eval/images/203842.jpg"))],
        );
        let data = client.analyze("original");
        println!("{id} {}", data["edges_2d"]);
        assert!(
            data["edges_2d"]["review_2d"]["front"]["aspect_delta_pct"].is_number(),
            "{data}"
        );
        assert_eq!(client.analyze("render")["error"], "image_not_granted");
        let a = json!([0.2, 0.2, 0.3, 0.3]);
        let b = json!([0.6, 0.6, 0.7, 0.7]);
        let pair = client.call(
            "compare_regions",
            json!({"analysis_id":data["analysis_id"],"a":a,"b":b,"extra":[[b,a]]}),
        );
        assert_eq!(
            pair["structuredContent"]["pairs"].as_array().unwrap().len(),
            2
        );
        for n in 10..14 {
            client.send(json!({"jsonrpc":"2.0","id":n,"method":"tools/call","params":{"name":"inspect_region","arguments":{"analysis_id":data["analysis_id"],"box":a}}}));
        }
        for _ in 10..14 {
            let line = client
                .lines
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap();
            let reply: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(
                reply["result"]["structuredContent"]["analysis_id"],
                data["analysis_id"]
            );
        }
    }
}
impl Client {
    fn start(files: &[(&str, &Path)]) -> Self {
        Self::launch(Path::new(EXE), None, files)
    }
    fn analyze(&mut self, id: &str) -> Value {
        let result = self.call("analyze_image", json!({"image_id":id}));
        let data = &result["structuredContent"];
        assert_eq!(
            result["isError"] == true,
            data.get("error").is_some(),
            "{result}"
        );
        let text = result["content"][0]["text"].as_str().unwrap();
        assert_eq!(serde_json::from_str::<Value>(text).unwrap(), *data);
        data.clone()
    }
}

#[test]
fn probe_without_files_or_model() {
    let result = Command::new(EXE).arg("--version").output().unwrap();
    assert!(result.status.success());
    assert_eq!(
        String::from_utf8(result.stdout).unwrap().trim(),
        concat!("spacesift ", env!("CARGO_PKG_VERSION"))
    );
    let mut client = Client::start(&[]);
    let tools = client.request("tools/list", json!({}));
    let list = tools["result"]["tools"].as_array().unwrap();
    assert_eq!(list.len(), 4);
    for name in ["analyze_image", "inspect_region", "compare_regions", "reconstruct_views"] {
        let tool = list.iter().find(|t| t["name"] == name).unwrap();
        assert_eq!(tool["annotations"]["readOnlyHint"], true);
        if name == "analyze_image" {
            assert_eq!(tool["inputSchema"]["required"], json!(["image_id"]));
        }
    }
    assert_eq!(client.analyze("missing")["error"], "image_not_granted");
}

#[test]
fn five_images_and_no_ungranted_view() {
    let dir=tempfile::tempdir().unwrap();
    let file=dir.path().join("blank.png");
    RgbImage::new(120,100).save(&file).unwrap();
    let ids=["a","b","c","d","e"];
    let mut client=Client::start(&ids.map(|id|(id,file.as_path())));
    let detail=client.call("analyze_image",json!({"image_id":"a","detail_preview":true}));
    assert_eq!(detail["structuredContent"]["evidence_2d"]["edges"][0],"0000000000");
    assert!(detail["structuredContent"]["evidence_2d"]["near"].is_null());
    assert!(detail["content"].as_array().unwrap().iter().any(|v|v["type"]=="image"));
    for (images,code) in [(json!(["a","b","other"]),"image_not_granted"),(json!(["a","b","a"]),"invalid_view_count")] {
        let reply=client.call("reconstruct_views",json!({"image_ids":images}));
        assert_eq!(reply["structuredContent"]["error"],code);
    }
    let reply=client.call("reconstruct_views",json!({"image_ids":ids}));
    if std::env::var_os("SPACESIFT_PYTHON").is_some() {
        assert_eq!(reply["structuredContent"]["status"],"insufficient","{reply}");
        assert_eq!(reply["structuredContent"]["image_ids"],json!(ids));
    } else {
        assert_eq!(reply["structuredContent"]["error"],"multiview_disabled");
    }
}

#[test]
fn museum_photos_match_catalog_dimensions() {
    // Read only the fixed leading fields. No annotations go to MCP.
    let manifest = fs::read_to_string("eval/manifest.csv").unwrap();
    let mut count = 0;
    for row in manifest.lines().skip(1) {
        let fields: Vec<_> = row.splitn(7, ',').collect();
        let id = fields[0];
        assert!(id.bytes().all(|c| c.is_ascii_digit()));
        let file = Path::new("eval/images").join(format!("{id}.jpg"));
        let mut client = Client::start(&[("photo", &file)]);
        let result = client.analyze("photo");
        assert_eq!(result["width"], fields[4].parse::<u32>().unwrap(), "{id}");
        assert_eq!(result["height"], fields[5].parse::<u32>().unwrap(), "{id}");
        assert_eq!(result["depth_status"], "model_unavailable");
        count += 1;
    }
    assert_eq!(count, 30);
}

#[test]
fn formats_orientation_and_rgb() {
    let dir = tempfile::tempdir().unwrap();
    let files = ["ảnh xoay.JPG", "alpha.png", "rgb.webp"].map(|s| dir.path().join(s));
    let img = RgbImage::new(13, 7);
    img.save(&files[0]).unwrap();
    image::RgbaImage::new(13, 7).save(&files[1]).unwrap();
    img.save(&files[2]).unwrap();
    let mut jpeg = fs::read(&files[0]).unwrap();
    // EXIF APP1, little-endian TIFF, one Orientation SHORT with value 6 (90° CW).
    let exif=b"\xff\xe1\x00\x22Exif\0\0II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
    jpeg.splice(2..2, exif.iter().copied());
    fs::write(&files[0], jpeg).unwrap();
    let mut client = Client::start(&[("a", &files[0]), ("b", &files[1]), ("c", &files[2])]);
    for (id, format, w, h) in [
        ("a", "image/jpeg", 7, 13),
        ("b", "image/png", 13, 7),
        ("c", "image/webp", 13, 7),
    ] {
        assert_eq!(
            client.analyze(id),
            json!({"image_id":id,"format":format,"width":w,"height":h,"color":"RGB8","depth_status":"model_unavailable"})
        );
    }
}

#[test]
fn isolated_sessions_and_stable_grants() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("original.png");
    let b = dir.path().join("second.png");
    RgbImage::new(5, 8).save(&a).unwrap();
    RgbImage::new(11, 2).save(&b).unwrap();
    let mut first = Client::start(&[("allowed", &a)]);
    let mut second = Client::start(&[("other", &b)]);
    fs::copy(&b, &a).unwrap();
    for key in [
        "other",
        "../second.png",
        b.to_str().unwrap(),
        "https://example.org",
    ] {
        assert_eq!(first.analyze(key), json!({"error":"image_not_granted"}));
    }
    assert_eq!(second.analyze("allowed")["error"], "image_not_granted");
    let bad = first.request(
        "tools/call",
        json!({"name":"analyze_image","arguments":{"image_id":"allowed","path":b}}),
    );
    assert!(bad.get("error").is_some() || bad["result"]["isError"] == true);
    assert_eq!(first.analyze("allowed")["width"], 5);
    assert_eq!(second.analyze("other")["width"], 11);
}

#[test]
fn bad_input_does_not_stop_next_call() {
    let dir = tempfile::tempdir().unwrap();
    let [bad, fake, wide, good] =
        ["bad.jpg", "fake.jpg", "wide.png", "good.png"].map(|n| dir.path().join(n));
    fs::write(&bad, b"\xff\xd8\xff\xe1").unwrap();
    RgbImage::new(8193, 1).save(&wide).unwrap();
    RgbImage::new(23, 8).save(&good).unwrap();
    fs::copy(&good, &fake).unwrap();
    let mut client = Client::start(&[
        ("bad", &bad),
        ("fake", &fake),
        ("wide", &wide),
        ("good", &good),
    ]);
    assert_eq!(client.analyze("bad")["error"], "invalid_image");
    assert_eq!(client.analyze("fake")["error"], "format_mismatch");
    assert_eq!(client.analyze("wide")["error"], "image_too_large");
    assert_eq!(client.analyze("good")["height"], 8);
}

#[test]
fn oversized_file_and_invalid_grants() {
    let dir = tempfile::tempdir().unwrap();
    let big = dir.path().join("big.jpg");
    fs::File::create(&big)
        .unwrap()
        .set_len(10 * 1024 * 1024 + 1)
        .unwrap();
    let mut client = Client::start(&[("big", &big), ("folder", dir.path())]);
    assert_eq!(client.analyze("big")["error"], "file_too_large");
    assert_eq!(client.analyze("folder")["error"], "not_a_file");
    for args in [
        &["--image", "x", "a", "--image", "x", "b"][..],
        &["--image", "../x", "a"],
    ] {
        let output = Command::new(EXE).arg("serve").args(args).output().unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn directory_link_cannot_expand_access() {
    let dir = tempfile::tempdir().unwrap();
    let other = tempfile::tempdir().unwrap();
    let link = dir.path().join("redirect");
    RgbImage::new(4, 6)
        .save(other.path().join("private.png"))
        .unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(other.path(), &link).unwrap();
    #[cfg(windows)]
    junction::create(other.path(), &link).unwrap();
    let mut client = Client::start(&[("linked", &link.join("private.png"))]);
    assert_eq!(client.analyze("linked")["error"], "link_denied");
}

#[test]
fn missing_and_corrupt_models_are_not_used() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.onnx");
    for error in ["model_unavailable", "model_checksum_mismatch"] {
        let mut c = Client::launch(
            Path::new(EXE),
            Some(&path),
            &[("sample", Path::new("eval/images/14919.jpg"))],
        );
        assert_eq!(c.analyze("sample")["error"], error);
        assert_eq!(
            c.call(
                "inspect_region",
                json!({"analysis_id":"other","box":[0,0,1,1]})
            )["structuredContent"]["error"],
            "analysis_not_found"
        );
        fs::write(&path, b"not a model").unwrap();
    }
}
