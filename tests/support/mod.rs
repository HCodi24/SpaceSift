use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc::{self, Receiver},
    time::Duration,
};

pub struct Client {
    pub child: Child,
    pub lines: Receiver<String>,
    seq: u32,
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Client {
    pub fn launch(exe: &Path, model: Option<&Path>, files: &[(&str, &Path)]) -> Self {
        let mut cmd = Command::new(exe);
        cmd.arg("serve");
        Self::configured(cmd, model, files)
    }
    pub fn configured(mut cmd: Command, model: Option<&Path>, files: &[(&str, &Path)]) -> Self {
        if let Some(file) = model {
            cmd.arg("--model").arg(file);
        }
        for (id, file) in files {
            cmd.args(["--image", id]).arg(file);
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let output = BufReader::new(child.stdout.take().unwrap());
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in output.lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut client = Self {
            child,
            lines,
            seq: 0,
        };
        let init = client.request(
            "initialize",
            json!({
                "protocolVersion":"2024-11-05","capabilities":{},
                "clientInfo":{"name":"mutis","version":"1"}
            }),
        );
        let info = &init["result"]["serverInfo"];
        assert_eq!(info["name"], "spacesift");
        assert_eq!(info["version"], env!("CARGO_PKG_VERSION"));
        assert!(init["result"]["capabilities"]["tools"].is_object());
        client.send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
        client
    }

    pub fn send(&mut self, msg: Value) {
        writeln!(self.child.stdin.as_mut().unwrap(), "{msg}").unwrap();
    }

    pub fn request(&mut self, method: &str, params: Value) -> Value {
        self.seq += 1;
        self.send(json!({"jsonrpc":"2.0","id":self.seq,"method":method,"params":params}));
        let line = self
            .lines
            .recv_timeout(Duration::from_secs(65))
            .expect("MCP response");
        let msg: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(msg["id"], self.seq, "{msg}");
        msg
    }

    pub fn call(&mut self, name: &str, arguments: Value) -> Value {
        let response = self.request("tools/call", json!({"name":name,"arguments":arguments}));
        assert!(
            response["result"]["structuredContent"].is_object(),
            "{response}"
        );
        response["result"].clone()
    }
}
