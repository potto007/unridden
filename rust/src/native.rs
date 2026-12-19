use crate::{CAPABILITY, error::*};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{File, OpenOptions},
    io,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
};
use uuid::Uuid;

pub const MAX_LINE: usize = 4 * 1024 * 1024;
const REVISION: &str = "b29c606e28a01b1bc8c1351026a0fa6e616bf6c4";

#[derive(Clone, Debug)]
pub struct NativeConfig {
    pub manifest: PathBuf,
    pub worker: Option<PathBuf>,
    pub model: PathBuf,
    pub model_sha256: Option<String>,
    pub shard: Option<PathBuf>,
    pub gpu: bool,
    pub context_size: usize,
    pub batch_size: usize,
    pub ubatch_size: usize,
    pub threads: usize,
    pub max_questions: usize,
    pub batched: bool,
    pub batched_context: usize,
    pub share_prefix: bool,
    pub max_request_bytes: usize,
    pub max_response_bytes: usize,
    pub request_timeout: Duration,
    pub startup_timeout: Duration,
    pub calibration_table: Option<PathBuf>,
    pub gate_config: Option<PathBuf>,
    pub log: PathBuf,
}

impl Default for NativeConfig {
    fn default() -> Self {
        Self {
            manifest: "build/api-worker/build.json".into(),
            model: "models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf".into(),
            worker: None,
            model_sha256: None,
            shard: None,
            gpu: false,
            context_size: 2048,
            batch_size: 256,
            ubatch_size: 256,
            threads: 8,
            max_questions: 32,
            batched: false,
            batched_context: 8192,
            share_prefix: true,
            max_request_bytes: 1024 * 1024,
            max_response_bytes: MAX_LINE,
            request_timeout: Duration::from_secs(120),
            startup_timeout: Duration::from_secs(600),
            calibration_table: None,
            gate_config: None,
            log: "/tmp/llama-server.log".into(),
        }
    }
}

pub(crate) fn hash(data: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(data))
}

pub(crate) fn digest(path: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    io::copy(
        &mut File::open(path)
            .map_err(|e| config(format!("cannot open {}: {e}", path.display())))?,
        &mut digest,
    )
    .map_err(|_| config("cannot hash file"))?;
    Ok(format!("{:x}", digest.finalize()))
}

pub(crate) fn read(path: &Path) -> Result<Value> {
    serde_json::from_reader(
        File::open(path).map_err(|e| config(format!("cannot open {}: {e}", path.display())))?,
    )
    .map_err(|_| config("invalid JSON file"))
}

fn absolute(path: &Path) -> Result<PathBuf> {
    path.canonicalize()
        .map_err(|_| config(format!("cannot resolve {}", path.display())))
}

pub(crate) fn is_hash(v: &Value) -> bool {
    v.as_str().is_some_and(|s| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
    })
}

pub(crate) fn strict(v: &Value, keys: &str) -> Result<()> {
    check(v.as_object().is_some_and(|m| {
        m.keys()
            .all(|k| keys.split_ascii_whitespace().any(|key| key == k))
    }))
}

struct Install {
    worker: PathBuf,
    runtime: PathBuf,
    model_hash: String,
    runtime_hash: String,
    revision: String,
    prepared: bool,
    worker_hash: String,
}

fn verify(c: &NativeConfig, snapshot: Option<&str>) -> Result<Install> {
    if [
        c.context_size,
        c.batch_size,
        c.ubatch_size,
        c.threads,
        c.max_questions,
        c.batched_context,
        c.max_request_bytes,
        c.max_response_bytes,
    ]
    .contains(&0)
        || c.max_questions > 32
        || c.startup_timeout.is_zero()
        || c.request_timeout.is_zero()
        || (c.batched
            && !(c.context_size..=c.max_questions.saturating_mul(c.context_size))
                .contains(&c.batched_context))
    {
        return Err(config("invalid backend limits"));
    }
    if [
        "UNRIDDEN_GEMMA4_EXIT_LAYER",
        "GGML_CUDA_DISABLE_FUSION",
        "GGML_CUDA_DISABLE_GRAPHS",
    ]
    .iter()
    .any(|k| env::var_os(k).is_some())
    {
        return Err(config("incompatible worker environment"));
    }
    let manifest = absolute(&c.manifest)?;
    let root = manifest
        .parent()
        .ok_or_else(|| config("missing manifest directory"))?;
    let m = read(&manifest)?;
    let bad = || config("invalid worker manifest");
    let member = |key: &str| -> Result<PathBuf> {
        let raw = Path::new(m[key].as_str().filter(|s| !s.is_empty()).ok_or_else(bad)?);
        match m["schema_version"].as_u64() {
            Some(1) if raw.is_absolute() => absolute(raw),
            Some(2) if raw.is_relative() => absolute(&root.join(raw)).and_then(|p| {
                if p.starts_with(root) {
                    Ok(p)
                } else {
                    Err(bad())
                }
            }),
            _ => Err(bad()),
        }
    };
    let worker = member("executable")?;
    let runtime = member("runtime_dir")?;
    let revision = m["llama_revision"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(bad)?
        .to_owned();
    let worker_hash = digest(&worker)?;
    if let Some(path) = &c.worker
        && absolute(path)? != worker
    {
        return Err(config("worker path mismatch"));
    }
    if m["executable_sha256"] != worker_hash
        || m["generated_tokens"] != 0
        || m["callbacks_enabled"] != false
    {
        return Err(bad());
    }
    if let Some(profile) = snapshot {
        let mode = match profile {
            "split18-30-v1" => "split18-30",
            "full-v1" => "full",
            _ => return Err(bad()),
        };
        if m["protocol"] != "unridden-snapshot-v1"
            || !(m["profiles"][profile] == mode
                || (m["profiles"].is_null()
                    && m["profile"] == profile
                    && m["execution_mode"] == mode))
        {
            return Err(bad());
        }
    } else if m["execution_mode"] != "full" {
        return Err(bad());
    }
    let mut inventory = m["runtime_sha256"].clone();
    for (name, sum) in inventory
        .as_object()
        .filter(|m| !m.is_empty())
        .ok_or_else(bad)?
    {
        let path = absolute(&runtime.join(name))?;
        if !path.starts_with(&runtime)
            || Path::new(name).file_name() != Some(name.as_ref())
            || digest(&path)? != *sum
        {
            return Err(config("runtime file mismatch"));
        }
    }
    inventory.sort_all_objects();
    let runtime_hash = hash(inventory.to_string());
    if m["runtime_bundle_sha256"] != runtime_hash {
        return Err(config("runtime bundle mismatch"));
    }
    if c.shard.as_ref().is_some_and(|s| !s.is_file()) {
        return Err(config("missing model shard"));
    }
    let model_hash = digest(&c.model)?;
    if c.model_sha256
        .as_ref()
        .is_some_and(|pin| *pin != model_hash)
    {
        return Err(config("model hash mismatch"));
    }
    Ok(Install {
        worker,
        runtime,
        model_hash,
        runtime_hash,
        revision,
        worker_hash,
        prepared: snapshot.is_none() && !c.batched && m["prepared_capability"] == CAPABILITY,
    })
}

pub(crate) struct Worker {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    snapshot: bool,
    limit: usize,
    deadline: Duration,
    pub fingerprint: String,
    pub revision: String,
    pub tested: bool,
}

impl Worker {
    pub async fn start(
        c: &NativeConfig,
        snapshot: Option<&str>,
        extra: &[String],
    ) -> Result<(Self, Value)> {
        let copy = c.clone();
        let profile = snapshot.map(str::to_owned);
        let install = tokio::task::spawn_blocking(move || verify(&copy, profile.as_deref()))
            .await
            .map_err(|_| config("verification failed"))??;
        let mut cmd = Command::new(&install.worker);
        cmd.arg("--model")
            .arg(&c.model)
            .arg("--runtime-dir")
            .arg(&install.runtime)
            .args([
                "--model-sha256",
                &install.model_hash,
                "--runtime-sha256",
                &install.runtime_hash,
                "--context",
                &c.context_size.to_string(),
                "--batch",
                &c.batch_size.to_string(),
                "--ubatch",
                &c.ubatch_size.to_string(),
                "--threads",
                &c.threads.to_string(),
            ]);
        if let Some(profile) = snapshot {
            if profile != "split18-30-v1" {
                cmd.args(["--profile", profile]);
            }
            cmd.args(extra);
        } else {
            cmd.args(["--max-questions", &c.max_questions.to_string()]);
            if install.prepared {
                cmd.arg("--prepared-rubric");
            }
            if let Some(s) = &c.shard {
                cmd.arg("--shard").arg(s);
            }
            if c.batched {
                cmd.args([
                    "--batched",
                    "--batched-context",
                    &c.batched_context.to_string(),
                ]);
            }
        }
        if c.gpu {
            cmd.arg("--gpu");
        } else {
            cmd.env("CUDA_VISIBLE_DEVICES", "");
        }
        let var = if cfg!(target_os = "macos") {
            "DYLD_LIBRARY_PATH"
        } else {
            "LD_LIBRARY_PATH"
        };
        let mut search = vec![install.runtime];
        if let Some(existing) = env::var_os(var) {
            search.extend(env::split_paths(&existing));
        }
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&c.log)
            .map_err(|_| config("cannot open worker log"))?;
        let mut child = cmd
            .env(
                var,
                env::join_paths(search).map_err(|_| config("invalid runtime path"))?,
            )
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(log)
            .spawn()
            .map_err(|e| config(format!("cannot spawn worker: {e}")))?;
        let mut w = Self {
            input: child.stdin.take().ok_or_else(internal)?,
            output: BufReader::new(child.stdout.take().ok_or_else(internal)?),
            child,
            snapshot: snapshot.is_some(),
            limit: c.max_response_bytes.min(MAX_LINE),
            deadline: c.request_timeout,
            fingerprint: install.worker_hash,
            tested: install.revision == REVISION,
            revision: install.revision,
        };
        let hello = w
            .line()
            .await
            .map_err(|_| config("invalid worker handshake, check worker log"))?;
        if hello["model_sha256"] != install.model_hash
            || hello["runtime_sha256"] != install.runtime_hash
            || hello["context_size"] != c.context_size
            || hello["batch_size"] != c.batch_size
            || hello["ubatch_size"] != c.ubatch_size
            || hello["threads"] != c.threads
            || (hello.get("prepared_capability").is_some() && !install.prepared)
        {
            return Err(config("worker handshake differs from install"));
        }
        Ok((w, hello))
    }

    pub fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn transport_error(&self) -> Error {
        if self.snapshot {
            Error::new(529, "unavailable", "snapshot backend is unavailable").fatal()
        } else {
            internal()
        }
    }

    async fn line(&mut self) -> Result<Value> {
        let mut buf = Vec::new();
        (&mut self.output)
            .take(self.limit as u64 + 1)
            .read_until(b'\n', &mut buf)
            .await
            .map_err(|_| self.transport_error())?;
        if buf.is_empty() {
            return Err(self.transport_error());
        }
        check(buf.len() <= self.limit && buf.last() == Some(&b'\n'))?;
        serde_json::from_slice(&buf).map_err(|_| internal())
    }

    pub async fn call(&mut self, mut request: Value) -> Result<Value> {
        let id = Uuid::new_v4().simple().to_string();
        request["id"] = json!(id);
        let mut buf = serde_json::to_vec(&request).map_err(|_| budget())?;
        buf.push(b'\n');
        if buf.len() > self.limit {
            return Err(budget());
        }
        let reply = tokio::time::timeout(self.deadline, async {
            self.input
                .write_all(&buf)
                .await
                .map_err(|_| self.transport_error())?;
            self.line().await
        })
        .await
        .map_err(|_| timeout())??;
        check(reply["id"] == id)?;
        if reply["type"] == "error" {
            strict(&reply, "type id code reason message")?;
            check(
                ["reason", "message"]
                    .iter()
                    .all(|k| reply[k].is_null() || reply[k].is_string()),
            )?;
            if reply["code"] == "invalid_request" {
                return Err(match reply["reason"].as_str() {
                    Some("budget") => budget(),
                    Some("control_tokens") => control(),
                    Some("internal") => {
                        Error::new(500, "internal_error", "request failed internally")
                    }
                    _ => internal(),
                });
            }
        }
        Ok(reply)
    }

    pub async fn stop(mut self) {
        let _ = self.child.kill().await;
    }
}
