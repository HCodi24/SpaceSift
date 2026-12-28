//! Start a fresh release server per image. Only the evaluator sees the labels.
#[path = "../tests/support/mod.rs"]
mod support;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use csv::StringRecord;
use serde_json::{Value, json};
use std::{env, fs, path::Path, time::Instant};
use support::Client;

fn rows(name: &str) -> Vec<StringRecord> {
    csv::Reader::from_path(format!("eval/{name}.csv"))
        .unwrap()
        .records()
        .map(Result::unwrap)
        .collect()
}

#[cfg(windows)]
fn peak(c: &Client) -> usize {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    let mut counters = PROCESS_MEMORY_COUNTERS::default();
    let size = std::mem::size_of_val(&counters) as u32;
    // The child is alive, and counters is a writable buffer of exactly size bytes.
    assert_ne!(
        unsafe { K32GetProcessMemoryInfo(c.child.as_raw_handle(), &mut counters, size) },
        0
    );
    counters.PeakWorkingSetSize
}
#[cfg(not(windows))]
fn peak(_: &Client) -> Option<usize> {
    None
}

fn call(c: &mut Client, name: &str, args: Value) -> Value {
    let reply = c.call(name, args);
    assert_ne!(reply["isError"], true, "{reply}");
    reply
}

// Exercise cancellation with actual weights, outside the measured split.
fn smoke(exe: &Path) {
    use std::time::Duration;
    let mut client = Client::launch(
        exe,
        Some(Path::new("models/model.onnx")),
        &[("photo", Path::new("eval/images/14919.jpg"))],
    );
    let args = json!({"image_id":"photo"});
    client.send(json!({"jsonrpc":"2.0","method":"tools/call","id":100,"params":{"name":"analyze_image","arguments":args}}));
    std::thread::sleep(Duration::from_millis(40));
    client.send(json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":100,"reason":"smoke"}}));
    // MCP permits omitting the reply for the cancelled ID. Wait for a fresh successful request.
    for seq in 101..201 {
        std::thread::sleep(Duration::from_millis(40));
        client.send(json!({"jsonrpc":"2.0","method":"tools/call","id":seq,"params":{"name":"analyze_image","arguments":args}}));
        let reply = loop {
            let raw = client.lines.recv_timeout(Duration::from_secs(65)).unwrap();
            let msg: Value = serde_json::from_str(&raw).unwrap();
            if msg["id"] == 100 {
                assert_ne!(msg["result"]["structuredContent"]["depth_status"], "ready");
                continue;
            }
            assert_eq!(msg["id"], seq);
            break msg["result"]["structuredContent"].clone();
        };
        if reply["error"] == "decoder_busy" {
            continue;
        }
        assert_eq!(reply["depth_status"], "ready", "{reply}");
        assert_eq!(reply["cached"], false, "Cancelled result was cached");
        let again = call(&mut client, "analyze_image", args);
        assert_eq!(again["structuredContent"]["cached"], true);
        println!("Cancellation, retry and cache OK: {reply}");
        return;
    }
    panic!("Worker remained busy after cancellation");
}

fn main() {
    let split = env::args().nth(1).expect("smoke, dev or test");

    let exe = env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join(format!("spacesift{}", env::consts::EXE_SUFFIX));
    if split == "smoke" {
        return smoke(&exe);
    }
    assert!(matches!(split.as_str(), "dev" | "test"));
    let annotations = rows("annotations");
    let pairs = rows("pairs");
    let mut cases = Vec::new();
    let (mut clear, mut correct, mut answered, mut ambiguous, mut overclaims) = (0, 0, 0, 0, 0);
    fs::create_dir_all("reports").unwrap();
    for line in rows("manifest").iter().filter(|row| row[1] == split) {
        let id = &line[0];
        assert!(id.bytes().all(|c| c.is_ascii_digit()));
        let photo = Path::new("eval/images").join(format!("{id}.jpg"));
        let start = Instant::now();
        let mut client = Client::launch(
            &exe,
            Some(Path::new("models/model.onnx")),
            &[("photo", &photo)],
        );
        let startup = start.elapsed().as_micros();
        let start = Instant::now();
        let first = call(
            &mut client,
            "analyze_image",
            json!({"image_id":"photo","preview":true}),
        );
        let first_us = start.elapsed().as_micros();
        let meta = &first["structuredContent"];
        assert_eq!(meta["depth_status"], "ready");
        let key = &meta["analysis_id"];
        assert_eq!(meta["cached"], false);
        let start = Instant::now();
        let repeat = call(&mut client, "analyze_image", json!({"image_id":"photo"}));
        let repeat_us = start.elapsed().as_micros();
        assert_eq!(repeat["structuredContent"]["cached"], true);
        assert_eq!(repeat["structuredContent"]["analysis_id"], *key);
        let sample = cases.is_empty() && split == "dev";
        let ann = annotations.iter().find(|r| &r[0] == id).unwrap();
        let (w, h) = (
            line[4].parse::<f64>().unwrap(),
            line[5].parse::<f64>().unwrap(),
        );
        let area = |region: &str| {
            let i = 4 + (region[1..].parse::<usize>().unwrap() - 1) * 2;
            let (x, y) = (
                ann[i].parse::<f64>().unwrap(),
                ann[i + 1].parse::<f64>().unwrap(),
            );
            [(x - 2.) / w, (y - 2.) / h, (x + 3.) / w, (y + 3.) / h]
        };
        let mut predictions = Vec::new();
        for pair in pairs.iter().filter(|r| &r[0] == id) {
            let (a, b) = (area(&pair[1]), area(&pair[2]));
            let answer = call(
                &mut client,
                "compare_regions",
                json!({"analysis_id":key,"a":a,"b":b}),
            );
            let data = &answer["structuredContent"];
            let got = data["closer"].as_str().unwrap();
            let expected = &pair[3];
            assert!(matches!(got, "a" | "b" | "unknown"));
            let swapped = call(
                &mut client,
                "compare_regions",
                json!({"analysis_id":key,"a":b,"b":a}),
            );
            assert_eq!(
                swapped["structuredContent"]["closer"],
                match got {
                    "a" => "b",
                    "b" => "a",
                    _ => "unknown",
                }
            );
            if expected == "unknown" {
                ambiguous += 1;
                overclaims += i32::from(got != "unknown");
            } else {
                clear += 1;
                answered += i32::from(got != "unknown");
                correct += i32::from(got == expected);
            }
            if sample && predictions.is_empty() {
                let crop = call(
                    &mut client,
                    "inspect_region",
                    json!({"analysis_id":key,"box":[0.25,0.25,0.75,0.75]}),
                );
                for (reply, name) in [(&first, "depth-preview"), (&crop, "depth-crop")] {
                    let bytes = STANDARD
                        .decode(reply["content"][1]["data"].as_str().unwrap())
                        .unwrap();
                    image::load_from_memory(&bytes).unwrap();
                    fs::write(format!("reports/{name}.png"), bytes).unwrap();
                }
                let example = json!({"id":id,"analyze":meta,"inspect":crop["structuredContent"],"compare":data});
                fs::write(
                    "reports/depth-example.json",
                    serde_json::to_vec_pretty(&example).unwrap(),
                )
                .unwrap();
            }
            predictions.push(json!({"a":&pair[1],"b":&pair[2],"expected":expected,"got":got,"reason":data["reason"],
                "medians":[data["a"]["median"],data["b"]["median"]],"iqr":[data["a"]["iqr"],data["b"]["iqr"]]}));
        }
        assert_eq!(predictions.len(), 7);
        cases.push(json!({"id":id,"startup_us":startup,"first_us":first_us,"repeat_us":repeat_us,"peak_bytes":peak(&client),"predictions":predictions}));
        eprintln!("{} {id} {:.1} ms", cases.len(), first_us as f64 / 1000.);
    }
    assert_eq!(cases.len(), if split == "dev" { 10 } else { 20 });
    let summary = json!({"split":split,"clear":clear,"correct":correct,"answered":answered,"ambiguous":ambiguous,"overclaims":overclaims});
    println!("{summary}");
    let results = json!({"summary":summary,"cases":cases});
    fs::write(
        format!("reports/depth-{split}.json"),
        serde_json::to_vec_pretty(&results).unwrap(),
    )
    .unwrap();
}
