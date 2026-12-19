use super::*;
use crate::native::{digest, read};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

pub(super) fn new_id() -> String {
    format!("snap_{}", Uuid::new_v4().simple())
}

fn valid_id(s: &str) -> bool {
    s.len() == 37
        && s.starts_with("snap_")
        && s[5..]
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Record {
    schema_version: u8,
    owner: String,
    pub snapshot_id: String,
    pub completed_blocks: u64,
    pub boundary: String,
    pub parent: Option<String>,
    pub context_parent: Option<String>,
    pub promotion_of: Option<String>,
    pub messages: Value,
    pub answer_prefix: String,
    pub tokens: u64,
    pub persistence: String,
    pub prompt_sha256: String,
    model_sha256: Value,
    runtime_sha256: Value,
    profile: Value,
    n_embd: Value,
    created_at: f64,
    expires_at: f64,
    host_bytes: u64,
    layer_map: Value,
    dtype: String,
    prompt_version: String,
    files: Value,
    #[serde(skip)]
    resident: bool,
    #[serde(skip)]
    charge: u64,
    #[serde(skip)]
    tick: u64,
}
pub(super) struct Origin {
    pub messages: Value,
    pub answer: String,
    pub boundary: String,
    pub parent: Option<String>,
    pub context: Option<String>,
    pub promoted: bool,
    pub persistence: String,
    pub ttl: u64,
}

fn layers(p: &Value) -> Value {
    if p["split_block"].is_null() {
        json!({"lower": [0, p["n_layer"]]})
    } else {
        json!({"lower": [0, 18], "upper": [18, 30]})
    }
}

fn row_bytes(row: &Value) -> Result<u64> {
    strict(
        row,
        "snapshot_id completed_blocks parent tokens bytes kind prompt_sha256",
    )?;
    check(row["tokens"].as_u64().is_some_and(|x| x > 0) && is_hash(&row["prompt_sha256"]))?;
    let b = &row["bytes"];
    strict(b, "lower_kv upper_kv h18 h30")?;
    ["lower_kv", "upper_kv", "h18", "h30"]
        .iter()
        .try_fold(0u64, |n, k| {
            n.checked_add(b[k].as_u64().ok_or_else(internal)?)
                .ok_or_else(internal)
        })
}

impl Record {
    pub fn from_row(p: &Value, row: &Value, id: &str, depth: u64, o: Origin) -> Result<Self> {
        let host_bytes = row_bytes(row)?;
        check(
            row["snapshot_id"] == id
                && row["completed_blocks"] == depth
                && row.get("parent") == Some(&json!(o.parent))
                && row["kind"] == o.boundary
                && row["tokens"].as_u64() <= p["context_size"].as_u64(),
        )?;
        if p["split_block"] == depth {
            check(row["bytes"]["upper_kv"] == 0 && row["bytes"]["h30"] == 0)?;
        }
        let created_at = now();
        Ok(Self {
            schema_version: 2,
            owner: "local".into(),
            snapshot_id: id.into(),
            completed_blocks: depth,
            boundary: o.boundary,
            promotion_of: if o.promoted { o.parent.clone() } else { None },
            parent: o.parent,
            context_parent: o.context,
            messages: o.messages,
            answer_prefix: o.answer,
            tokens: row["tokens"].as_u64().unwrap(),
            persistence: o.persistence,
            prompt_sha256: row["prompt_sha256"].as_str().unwrap().into(),
            model_sha256: p["model_sha256"].clone(),
            runtime_sha256: p["runtime_sha256"].clone(),
            profile: p["profile"].clone(),
            n_embd: p["n_embd"].clone(),
            created_at,
            expires_at: created_at + o.ttl as f64,
            host_bytes,
            layer_map: layers(p),
            dtype: "f32".into(),
            prompt_version: CONTEXT.into(),
            files: Value::Null,
            resident: true,
            charge: host_bytes,
            tick: 0,
        })
    }

    pub fn public(&self, metadata: bool) -> Value {
        let caps = if self.profile == SPLIT && self.completed_blocks == 18 {
            json!(["continue", "promote", "inspect"])
        } else {
            json!(["continue", "inspect"])
        };
        let mut v = json!({
            "id": self.snapshot_id,
            "completed_blocks": self.completed_blocks,
            "boundary": self.boundary,
            "capabilities": caps
        });
        if let Some(p) = &self.parent {
            v["parent"] = json!(p)
        }
        if let Some(p) = &self.context_parent {
            v["context_parent"] = json!(p)
        }
        if metadata {
            v["resident"] = json!(self.resident);
            v["tokens"] = json!(self.tokens);
            v["created_at"] = json!(self.created_at);
            v["expires_at"] = json!(self.expires_at);
            v["persistence"] = json!(self.persistence)
        }
        v
    }

    fn refs(&self) -> impl Iterator<Item = &String> {
        self.parent.iter().chain(self.context_parent.iter())
    }

    pub fn branch(&self, text: &str) -> Result<Value> {
        let mut m = self.messages.clone();
        if self.boundary == "context" {
            m[0]["content"] =
                json!(m[0]["content"].as_str().ok_or_else(internal)?.to_owned() + text);
        } else {
            let a = m.as_array_mut().ok_or_else(internal)?;
            a.push(
                json!({"role": "assistant", "content": self.answer_prefix.trim_end_matches('\n')}),
            );
            a.push(json!({"role": "user", "content": text}));
        }
        Ok(m)
    }
}

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|_| internal())
}

async fn verify_files(dir: &Path, files: &Value) -> Result<(Value, u64)> {
    let dir = dir.to_owned();
    let files = files.clone();
    tokio::task::spawn_blocking(move || checked_files(&dir, &files, true))
        .await
        .map_err(|_| internal())?
}

fn checked_files(dir: &Path, files: &Value, verify: bool) -> Result<(Value, u64)> {
    let mut sums = json!({});
    let mut size = 0u64;
    for (name, entry) in files
        .as_object()
        .filter(|m| !m.is_empty())
        .ok_or_else(internal)?
    {
        strict(entry, "bytes sha256")?;
        check(
            Path::new(name).file_name() == Some(name.as_ref())
                && name != "manifest.json"
                && !name.contains('\\')
                && is_hash(&entry["sha256"]),
        )?;
        let file = dir.join(name);
        let meta = io(file.symlink_metadata())?;
        check(meta.is_file() && entry["bytes"] == meta.len())?;
        if verify {
            check(digest(&file).map_err(|_| internal())? == entry["sha256"])?;
        }
        if name != "native.json" {
            size = size.checked_add(meta.len()).ok_or_else(internal)?;
        }
        sums[name] = entry["sha256"].clone();
    }
    Ok((sums, size))
}

pub(super) struct Store {
    root: PathBuf,
    budget: u64,
    records: HashMap<String, Record>,
    tick: u64,
}

impl Store {
    pub fn open(c: &SnapshotConfig, p: &Value) -> Result<Self> {
        io(fs::create_dir_all(&c.store))?;
        let root = io(c.store.canonicalize())?;
        let mut records = HashMap::new();
        for item in io(fs::read_dir(&root))? {
            let item = io(item)?;
            let id = item.file_name().to_string_lossy().into_owned();
            if !valid_id(&id) || !io(item.file_type())?.is_dir() {
                continue;
            }
            let dir = item.path();
            let file = dir.join("manifest.json");
            check(!file.is_symlink())?;
            let r: Record = serde_json::from_value(read(&file)?).map_err(|_| internal())?;
            let messages = r
                .messages
                .as_array()
                .filter(|rows| !rows.is_empty())
                .ok_or_else(internal)?;
            for msg in messages {
                strict(msg, "role content")?;
                check(
                    matches!(msg["role"].as_str(), Some("user" | "assistant"))
                        && msg["content"].is_string(),
                )?;
            }
            if r.schema_version != 2
                || r.snapshot_id != id
                || r.owner != "local"
                || r.persistence != "disk"
                || r.model_sha256 != p["model_sha256"]
                || r.runtime_sha256 != p["runtime_sha256"]
                || r.profile != p["profile"]
                || r.n_embd != p["n_embd"]
                || r.layer_map != layers(p)
                || r.dtype != "f32"
                || r.prompt_version != CONTEXT
                || !is_hash(&json!(r.prompt_sha256))
                || r.tokens == 0
                || r.tokens > p["context_size"].as_u64().unwrap()
                || !(p["split_block"] == r.completed_blocks || p["n_layer"] == r.completed_blocks)
                || !matches!(r.boundary.as_str(), "context" | "readout")
                || r.host_bytes == 0
                || checked_files(&dir, &r.files, false).is_err()
            {
                return Err(crate::error::config("incompatible snapshot manifest"));
            }
            records.insert(id, r);
        }
        let mut accepted = HashMap::new();
        while let Some(key) = records
            .iter()
            .find(|(_, r)| r.refs().all(|id| accepted.contains_key(id)))
            .map(|(k, _)| k.clone())
        {
            let r = records.remove(&key).unwrap();
            if let Some(id) = &r.promotion_of {
                let parent: &Record = accepted.get(id).ok_or_else(internal)?;
                if r.parent.as_ref() != Some(id)
                    || p["split_block"] != parent.completed_blocks
                    || p["n_layer"] != r.completed_blocks
                    || parent.messages != r.messages
                    || parent.answer_prefix != r.answer_prefix
                    || parent.context_parent != r.context_parent
                    || parent.tokens != r.tokens
                    || parent.prompt_sha256 != r.prompt_sha256
                    || parent.boundary != r.boundary
                {
                    return Err(crate::error::config("invalid snapshot promotion"));
                }
            }
            accepted.insert(key, r);
        }
        if !records.is_empty() {
            return Err(crate::error::config("missing or cyclic snapshot parent"));
        }
        Ok(Self {
            root,
            budget: c.host_bytes,
            records: accepted,
            tick: 0,
        })
    }

    pub fn get(&mut self, id: &str) -> Result<Record> {
        let r = self
            .records
            .get_mut(id)
            .filter(|r| r.expires_at > now())
            .ok_or_else(missing)?;
        self.tick += 1;
        r.tick = self.tick;
        Ok(r.clone())
    }

    pub fn promotion(&self, id: &str) -> Option<String> {
        self.records
            .values()
            .filter(|r| r.promotion_of.as_deref() == Some(id) && r.expires_at > now())
            .max_by(|a, b| a.created_at.total_cmp(&b.created_at))
            .map(|r| r.snapshot_id.clone())
    }

    fn referenced(&self, id: &str) -> bool {
        self.records.values().any(|r| r.refs().any(|p| p == id))
    }

    pub async fn expire(&mut self, w: &mut Worker) -> Result<()> {
        while let Some(id) = self
            .records
            .values()
            .find(|r| r.expires_at <= now() && !self.referenced(&r.snapshot_id))
            .map(|r| r.snapshot_id.clone())
        {
            self.delete(w, &id).await?;
        }
        Ok(())
    }

    pub async fn delete(&mut self, w: &mut Worker, id: &str) -> Result<u64> {
        let r = self.records.get(id).ok_or_else(missing)?;
        if self.referenced(id) {
            return Err(Error::new(
                409,
                "snapshot_in_use",
                "snapshot is leased or still referenced",
            ));
        }
        let freed = if r.resident {
            drop_native(w, id).await?
        } else {
            0
        };
        if r.persistence == "disk" {
            io(fs::remove_dir_all(self.root.join(id)))?;
        }
        self.records.remove(id);
        Ok(freed)
    }

    async fn reserve(
        &mut self,
        w: &mut Worker,
        incoming: u64,
        mut pinned: HashSet<String>,
    ) -> Result<()> {
        let full = || {
            Error::new(
                507,
                "snapshot_store_full",
                "snapshot host budget is exhausted",
            )
        };
        let available = self.budget.checked_sub(incoming).ok_or_else(full)?;
        loop {
            let n = pinned.len();
            for r in self.records.values() {
                if pinned.contains(&r.snapshot_id) {
                    pinned.extend(r.refs().cloned())
                }
            }
            if pinned.len() == n {
                break;
            }
        }
        while self
            .records
            .values()
            .filter(|r| r.resident)
            .map(|r| r.charge)
            .sum::<u64>()
            > available
        {
            let victim = self
                .records
                .values()
                .filter(|r| {
                    r.resident
                        && !pinned.contains(&r.snapshot_id)
                        && (!self.referenced(&r.snapshot_id)
                            || r.persistence == "disk"
                                && !self.records.values().any(|other| {
                                    other.resident
                                        && other.parent.as_ref() == Some(&r.snapshot_id)
                                        && other.tokens == r.tokens
                                }))
                })
                .min_by_key(|r| r.tick)
                .ok_or_else(full)?
                .snapshot_id
                .clone();
            drop_native(w, &victim).await?;
            let r = self.records.get_mut(&victim).unwrap();
            if r.persistence == "disk" {
                r.resident = false
            } else {
                self.records.remove(&victim);
            }
        }
        Ok(())
    }

    async fn persist(&self, w: &mut Worker, r: &mut Record) -> Result<()> {
        let tmp = self.root.join(format!(".stage-{}", new_id()));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        io(builder.create(&tmp))?;
        let result = async {
            let saved = call(
                w,
                json!({"type": "save", "snapshot_id": r.snapshot_id, "directory": tmp}),
                "saved",
            )
            .await?;
            strict(&saved, "id type snapshot_id files")?;
            check(saved["snapshot_id"] == r.snapshot_id)?;
            r.files = saved["files"].clone();
            verify_files(&tmp, &r.files).await?;
            let file = io(File::create_new(tmp.join("manifest.json")))?;
            serde_json::to_writer(&file, &r).map_err(|_| internal())?;
            io(file.sync_all())?;
            io(io(File::open(&tmp))?.sync_all())?;
            io(fs::rename(&tmp, self.root.join(&r.snapshot_id)))?;
            io(io(File::open(&self.root))?.sync_all())
        }
        .await;
        if result.is_err() {
            let _ = fs::remove_dir_all(&tmp);
        }
        result
    }

    pub async fn register(&mut self, w: &mut Worker, mut rows: Vec<Record>) -> Result<()> {
        let mut pins = HashSet::new();
        let mut size = 0u64;
        for r in &rows {
            pins.extend(r.refs().cloned());
            size = size.checked_add(r.charge).ok_or_else(internal)?;
        }
        let result = async {
            self.reserve(w, size, pins).await?;
            for r in &mut rows {
                if r.persistence == "disk" {
                    self.persist(w, r).await?
                }
            }
            Ok(())
        }
        .await;
        if let Err(e) = result {
            for r in rows.iter().rev() {
                drop_native(w, &r.snapshot_id).await?;
                if r.persistence == "disk" {
                    let _ = fs::remove_dir_all(self.root.join(&r.snapshot_id));
                }
            }
            return Err(e);
        }
        for mut r in rows {
            self.tick += 1;
            r.tick = self.tick;
            self.records.insert(r.snapshot_id.clone(), r);
        }
        Ok(())
    }

    pub async fn restore(&mut self, w: &mut Worker, id: &str) -> Result<Record> {
        let r = self.get(id)?;
        if !r.resident {
            let dir = self.root.join(id);
            check(
                !dir.is_symlink()
                    && read(&dir.join("manifest.json")).map_err(|_| internal())? == json!(r),
            )?;
            let (files, bytes) = verify_files(&dir, &r.files).await?;
            let charge = bytes.max(r.host_bytes);
            self.reserve(w, charge, HashSet::from([id.to_owned()]))
                .await?;
            let mut reply = call(
                w,
                json!({"type": "load", "snapshot_id": id, "directory": dir, "files": files}),
                "loaded",
            )
            .await?;
            reply.as_object_mut().unwrap().remove("type");
            reply.as_object_mut().unwrap().remove("id");
            row_bytes(&reply)?;
            check(
                reply["snapshot_id"] == id
                    && reply["tokens"] == r.tokens
                    && reply["kind"] == r.boundary
                    && reply["completed_blocks"] == r.completed_blocks
                    && reply["prompt_sha256"] == r.prompt_sha256
                    && reply["parent"] == json!(r.parent),
            )?;
            let entry = self.records.get_mut(id).unwrap();
            entry.resident = true;
            entry.charge = charge;
        }
        Ok(r)
    }
}

async fn drop_native(w: &mut Worker, id: &str) -> Result<u64> {
    let r = call(w, json!({"type": "drop", "snapshot_id": id}), "dropped").await?;
    strict(&r, "type id snapshot_id freed_bytes")?;
    check(r["snapshot_id"] == id)?;
    r["freed_bytes"].as_u64().ok_or_else(internal)
}
