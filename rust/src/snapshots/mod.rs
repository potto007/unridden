mod state;
mod store;
use crate::{
    GEMMA, NativeConfig,
    compiler::*,
    error::*,
    mapping::{Raw, alphabet},
    native::{Worker, is_hash, strict},
};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use store::{Origin, Record, Store, new_id};
use tokio::sync::Mutex;
use uuid::Uuid;

const SPLIT: &str = "split18-30-v1";
const CONTEXT: &str = "unridden-gemma-context-v1";
const PREAMBLE: &str = "The following state is provided as reusable context. Read it carefully. A question or prompt about this state may follow.";

#[derive(Clone, Debug)]
pub struct SnapshotConfig {
    pub native: NativeConfig,
    pub store: PathBuf,
    pub host_bytes: u64,
    pub default_ttl: u64,
    pub profile: String,
    pub reference: bool,
}

impl Default for SnapshotConfig {
    fn default() -> Self {
        Self {
            native: NativeConfig {
                manifest: "build/api-snapshot-worker/build.json".into(),
                ..Default::default()
            },
            store: "build/snapshots".into(),
            host_bytes: 2 * 1024 * 1024 * 1024,
            default_ttl: 3600,
            profile: SPLIT.into(),
            reference: false,
        }
    }
}

struct Session {
    w: Worker,
    store: Store,
}

struct Slot {
    session: Option<Session>,
    retry: Option<Instant>,
}

#[derive(Clone)]
pub struct Snapshots {
    config: SnapshotConfig,
    p: Value,
    slot: Arc<Mutex<Slot>>,
    ready: Arc<AtomicBool>,
    depth: u64,
}

fn missing() -> Error {
    Error::new(404, "snapshot_not_found", "snapshot is unknown or expired")
}

fn down() -> Error {
    Error::new(529, "unavailable", "snapshot backend is unavailable")
}

fn followup() -> Error {
    Error::new(
        409,
        "followup_unsupported",
        "this snapshot cannot be continued",
    )
}

async fn call(w: &mut Worker, request: Value, expected: &str) -> Result<Value> {
    let r = w.call(request).await?;
    if r["type"] == "error" {
        return Err(match r["code"].as_str() {
            Some("snapshot_not_found") => missing(),
            Some("snapshot_exists") => {
                Error::new(409, "snapshot_exists", "snapshot id already exists")
            }
            Some("snapshot_prefix_mismatch") => Error::new(
                409,
                "snapshot_prefix_mismatch",
                "branch does not extend the frozen prefix",
            ),
            Some("followup_unsupported") => followup(),
            Some("integrity_error" | "execution_error") => {
                Error::new(500, "internal_error", "request failed internally")
            }
            Some("capability_unavailable") => {
                capability(r["message"].as_str().unwrap_or("capability unavailable"))
            }
            _ => internal(),
        });
    }
    check(r["type"] == expected)?;
    if matches!(expected, "created" | "promoted" | "result" | "state") {
        check(r["generated_tokens"] == 0)?;
    }
    Ok(r)
}

fn number(v: &Value) -> Result<f64> {
    v.as_f64().filter(|x| *x >= 0.).ok_or_else(internal)
}

fn count(v: &Value) -> Result<u64> {
    v.as_u64().ok_or_else(internal)
}

fn blocks(v: &Value) -> Result<(u64, u64)> {
    strict(v, "lower upper")?;
    Ok((count(&v["lower"])?, count(&v["upper"])?))
}

fn required<'a>(v: &'a Value, path: &str) -> Result<&'a str> {
    v.as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| invalid(path))
}

fn range(v: &Value, lo: u64, hi: u64, path: &str) -> Result<u64> {
    v.as_u64()
        .filter(|x| (lo..=hi).contains(x))
        .ok_or_else(|| invalid(path))
}

fn model(r: &Value) -> Result<()> {
    if let Some(id) = r.get("model") {
        if !id.is_string() {
            return Err(invalid("body.model"));
        }
        if id != GEMMA {
            return Err(unknown());
        }
    }
    Ok(())
}
pub(super) enum Operation<'a> {
    Create(Value),
    Decide(Value),
    State(Value),
    Ride(Value),
    Metadata(&'a str),
    Delete(&'a str),
    Vectors(&'a str, &'a str, u64, u64),
}

impl Snapshots {
    async fn launch(c: &SnapshotConfig) -> Result<(Session, Value)> {
        let mut args = vec![];
        if c.reference {
            args.push("--reference".into());
        }
        let (w, p) = tokio::time::timeout(
            c.native.startup_timeout,
            Worker::start(&c.native, Some(&c.profile), &args),
        )
        .await
        .map_err(|_| timeout())??;
        strict(
            &p,
            "type protocol profile model_id model_name model_sha256 runtime_sha256 labels label_token_ids context_size batch_size ubatch_size threads n_layer n_embd split_block reference_context context_prompt_version generated_tokens rider_mode early_head steering_mode callbacks_enabled",
        )?;
        alphabet(&p)?;
        check(
            p["type"] == "hello"
                && p["protocol"] == "unridden-snapshot-v1"
                && p["profile"] == c.profile
                && p["model_id"] == GEMMA
                && p["model_name"].as_str().is_some_and(|s| !s.is_empty())
                && p["reference_context"] == c.reference
                && p["context_prompt_version"] == CONTEXT
                && p["generated_tokens"] == 0
                && p["callbacks_enabled"] == false
                && count(&p["n_embd"])? > 0
                && (1..=256).contains(&count(&p["n_layer"])?)
                && (if c.profile == SPLIT {
                    p["split_block"] == 18 && p["n_layer"] == 30
                } else {
                    p.get("split_block") == Some(&Value::Null)
                        && !c.reference
                        && p["steering_mode"] != true
                })
                && ["rider_mode", "steering_mode"]
                    .iter()
                    .all(|k| p.get(k).is_none_or(Value::is_boolean))
                && p.get("early_head").is_none_or(|v| v == "none"),
        )?;
        let config = c.clone();
        let profile = p.clone();
        let store = tokio::task::spawn_blocking(move || Store::open(&config, &profile))
            .await
            .map_err(|_| internal())??;
        Ok((Session { w, store }, p))
    }

    pub async fn start(config: SnapshotConfig) -> Result<Self> {
        if config.host_bytes == 0
            || !(1..=86400).contains(&config.default_ttl)
            || config.native.shard.is_some()
            || config.native.batched
            || config.native.calibration_table.is_some()
            || config.native.gate_config.is_some()
        {
            return Err(crate::error::config("invalid snapshot configuration"));
        }
        let (s, p) = Self::launch(&config).await?;
        Ok(Self {
            depth: count(&p["n_layer"])?,
            config,
            p,
            ready: Arc::new(AtomicBool::new(true)),
            slot: Arc::new(Mutex::new(Slot {
                session: Some(s),
                retry: None,
            })),
        })
    }

    pub fn profile(&self) -> &Value {
        &self.p
    }

    pub fn max_request_bytes(&self) -> usize {
        self.config.native.max_request_bytes
    }

    fn split(&self) -> bool {
        self.config.profile == SPLIT
    }

    fn depths(&self) -> Vec<u64> {
        if self.split() {
            vec![18, self.depth]
        } else {
            vec![self.depth]
        }
    }

    fn mode(&self) -> &str {
        if self.split() { "split18-30" } else { "full" }
    }

    pub fn models(&self) -> Value {
        let (ops, vectors) = if self.split() {
            (
                json!(["continue", "promote", "inspect"]),
                json!(["h18", "h30", "last_normalized"]),
            )
        } else {
            (
                json!(["continue", "inspect"]),
                json!(["final", "last_normalized"]),
            )
        };
        json!({
            "models": [{
                "id": GEMMA,
                "profile": self.config.profile,
                "prompt_version": CONTEXT,
                "limits": {
                    "context_tokens": self.p["context_size"],
                    "checkpoints": self.depths(),
                    "questions": 32,
                    "vector_rows": 64,
                    "host_bytes": self.config.host_bytes
                },
                "capabilities": {
                    "operations": ops,
                    "generation": false,
                    "h18_steering": self.split()&&self.p["steering_mode"]==true,
                    "early_head": "none",
                    "readout_blocks": [self.depth],
                    "vectors": vectors
                }
            }]
        })
    }

    pub async fn close(&self) {
        let mut slot = self.slot.lock().await;
        self.ready.store(false, Ordering::Release);
        slot.retry = None;
        if let Some(s) = slot.session.take() {
            s.w.stop().await
        }
    }

    pub async fn health(&self) -> Result<Value> {
        if let Ok(mut slot) = self.slot.clone().try_lock_owned()
            && !slot.session.as_mut().is_some_and(|s| s.w.alive())
        {
            self.ready.store(false, Ordering::Release);
            if slot.session.is_some() || slot.retry.is_some_and(|t| t <= Instant::now()) {
                let engine = self.clone();
                tokio::spawn(async move {
                    let _ = engine.recover(&mut slot).await;
                });
            }
            return Err(unavailable());
        }
        if !self.ready.load(Ordering::Acquire) {
            return Err(unavailable());
        }
        Ok(json!({"status": "ok", "model": GEMMA}))
    }

    async fn recover(&self, slot: &mut Slot) -> Result<()> {
        if slot.session.as_mut().is_some_and(|s| s.w.alive()) {
            return Ok(());
        }
        if slot.session.is_none() && slot.retry.is_none_or(|i| i > Instant::now()) {
            return Err(down());
        }
        self.ready.store(false, Ordering::Release);
        slot.session = None;
        slot.retry = Some(Instant::now());
        let launched = Self::launch(&self.config).await;
        let Ok((s, p)) = launched else {
            slot.retry = Some(Instant::now() + Duration::from_secs(10));
            return Err(down());
        };
        if p != self.p {
            slot.retry = Some(Instant::now() + Duration::from_secs(10));
            return Err(down());
        }
        slot.session = Some(s);
        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    pub async fn create(&self, r: Value) -> Result<Value> {
        self.run(Operation::Create(r)).await
    }

    pub async fn decide(&self, r: Value) -> Result<Value> {
        self.run(Operation::Decide(r)).await
    }

    pub async fn state_eval(&self, r: Value) -> Result<Value> {
        self.run(Operation::State(r)).await
    }

    pub async fn ride(&self, r: Value) -> Result<Value> {
        self.run(Operation::Ride(r)).await
    }

    pub async fn metadata(&self, id: &str) -> Result<Value> {
        self.run(Operation::Metadata(id)).await
    }

    pub async fn delete(&self, id: &str) -> Result<Value> {
        self.run(Operation::Delete(id)).await
    }

    pub async fn vectors(&self, id: &str, which: &str, begin: u64, end: u64) -> Result<Value> {
        self.run(Operation::Vectors(id, which, begin, end)).await
    }

    async fn run(&self, op: Operation<'_>) -> Result<Value> {
        if let Operation::Create(v)
        | Operation::Decide(v)
        | Operation::State(v)
        | Operation::Ride(v) = &op
            && v.to_string().len() > self.max_request_bytes()
        {
            return Err(too_large());
        }
        let mut slot = self.slot.try_lock().map_err(|_| {
            Error::new(429, "busy", "the snapshot model is serving another request")
        })?;
        self.recover(&mut slot).await?;
        slot.retry = Some(Instant::now());
        let mut s = slot.session.take().ok_or_else(down)?;
        let result = self.execute(&mut s, op).await;
        if result.as_ref().is_err_and(|e| e.fatal) {
            self.ready.store(false, Ordering::Release);
            s.w.stop().await
        } else {
            slot.session = Some(s)
        }
        result
    }

    async fn execute(&self, s: &mut Session, op: Operation<'_>) -> Result<Value> {
        s.store.expire(&mut s.w).await?;
        match op {
            Operation::Metadata(id) => Ok(s.store.get(id)?.public(true)),
            Operation::Delete(id) => {
                s.store.get(id)?;
                let freed = s.store.delete(&mut s.w, id).await?;
                Ok(json!({"deleted": id, "freed_bytes": freed}))
            }
            Operation::Vectors(id, k, b, e) => self.export(s, id, k, b, e).await,
            Operation::Create(r) => self.capture(s, &r).await,
            Operation::Decide(r) => self.evaluate(s, &r).await,
            Operation::State(r) => self.prompt(s, &r, false).await,
            Operation::Ride(r) => self.prompt(s, &r, true).await,
        }
    }

    async fn capture(&self, s: &mut Session, r: &Value) -> Result<Value> {
        fields(r, "model input checkpoints persistence ttl_seconds", "body")?;
        model(r)?;
        let input = &r["input"];
        let kind = required(&input["kind"], "body.input")?;
        let path = format!("body.input.{kind}.state");
        let state = render(
            input.get("state").ok_or_else(|| invalid(&path))?,
            &path,
            false,
        )?;
        let ttl = range(&r["ttl_seconds"], 1, 86400, "body.ttl_seconds")?;
        let persistence = match r.get("persistence") {
            None => "memory",
            Some(v) => v
                .as_str()
                .filter(|s| matches!(*s, "memory" | "disk"))
                .ok_or_else(|| invalid("body.persistence"))?,
        };
        let mut depths: Vec<_> = r["checkpoints"]
            .as_array()
            .filter(|a| (1..=2).contains(&a.len()))
            .ok_or_else(|| invalid("body.checkpoints"))?
            .iter()
            .map(|v| range(v, 1, 256, "body.checkpoints"))
            .collect::<Result<_>>()?;
        depths.sort_unstable();
        if depths.len() == 2 && depths[0] == depths[1] {
            return Err(invalid("body.checkpoints"));
        }
        let allowed = self.depths();
        if depths.iter().any(|b| !allowed.contains(b)) {
            return Err(capability(format!(
                "profile {} offers checkpoints {allowed:?}",
                self.config.profile
            )));
        }
        let mut ids = json!({});
        for b in &depths {
            ids[b.to_string()] = json!(new_id())
        }
        let mut text = format!("{PREAMBLE}\n\nSTATE:\n{state}\n\n");
        let mut labels = Value::Null;
        let mut answer = "";
        let freeze = match kind {
            "context" => {
                fields(input, "kind state", "body.input.context")?;
                json!({"kind": "context", "content_bytes": text.len()})
            }
            "decision" => {
                fields(input, "kind state question", "body.input.decision")?;
                let q = Question::parse(
                    "",
                    &input["question"],
                    alphabet(&self.p)?,
                    "body.input.decision.question",
                )?;
                text.push_str(&q.full_block());
                answer = ANSWER;
                if depths.contains(&self.depth) {
                    labels = json!(q.labels)
                }
                json!({"kind": "readout"})
            }
            "prompt" => {
                fields(input, "kind state prompt", "body.input.prompt")?;
                let prompt = required(&input["prompt"], "body.input.prompt.prompt")?;
                clean(prompt)?;
                text.push_str(&format!("PROMPT:\n{prompt}"));
                json!({"kind": "readout"})
            }
            _ => return Err(invalid("body.input")),
        };
        let messages = json!([{"role":"user","content":text}]);
        let result = call(
            &mut s.w,
            json!({
                "type": "create",
                "messages": messages,
                "answer_prefix": answer,
                "freeze": freeze,
                "checkpoints": ids,
                "labels": labels,
                "top_logits": 0
            }),
            "created",
        )
        .await?;
        strict(
            &result,
            "type id prompt_sha256 tokens snapshots readout block_tokens timing_ms generated_tokens",
        )?;
        blocks(&result["block_tokens"])?;
        timings(&result["timing_ms"], "lower upper total")?;
        if !result["readout"].is_null() {
            state::readout(&result["readout"], &labels, &self.p)?;
        }
        let rows = result["snapshots"]
            .as_array()
            .filter(|a| a.len() == depths.len())
            .ok_or_else(internal)?;
        let mut records = vec![];
        for b in depths {
            let row = rows
                .iter()
                .find(|row| row["completed_blocks"] == b)
                .ok_or_else(internal)?;
            check(
                row["tokens"] == result["tokens"]
                    && row["prompt_sha256"] == result["prompt_sha256"],
            )?;
            let parent = if b == self.depth && self.split() {
                ids["18"].as_str().map(str::to_owned)
            } else {
                None
            };
            if parent.is_some() {
                check(row["bytes"]["h18"] == 0)?;
            }
            let origin = Origin {
                messages: messages.clone(),
                answer: answer.into(),
                boundary: freeze["kind"].as_str().unwrap().into(),
                context: None,
                parent,
                promoted: false,
                persistence: persistence.into(),
                ttl,
            };
            records.push(Record::from_row(
                &self.p,
                row,
                ids[b.to_string()].as_str().unwrap(),
                b,
                origin,
            )?);
        }
        let snapshots: Vec<_> = records.iter().map(|r| r.public(false)).collect();
        s.store.register(&mut s.w, records).await?;
        Ok(json!({"snapshots": snapshots, "usage": {"generated_tokens": 0}}))
    }

    async fn plan(&self, s: &mut Session, r: &Value) -> Result<(Record, &'static str, f64)> {
        let reference = &r["snapshot"];
        fields(reference, "id relationship", "body.snapshot")?;
        let id = required(&reference["id"], "body.snapshot.id")?;
        let replace = match reference["relationship"].as_str() {
            Some("followup") => false,
            Some("replace_question") => true,
            _ => return Err(invalid("body.snapshot.relationship")),
        };
        let mut rec = s.store.get(id)?;
        if replace {
            rec = s
                .store
                .get(rec.context_parent.as_deref().ok_or_else(followup)?)?;
        }
        if rec.completed_blocks == self.depth {
            return Ok((
                s.store.restore(&mut s.w, &rec.snapshot_id).await?,
                "none",
                0.,
            ));
        }
        if let Some(child) = s.store.promotion(&rec.snapshot_id) {
            return Ok((s.store.restore(&mut s.w, &child).await?, "reused", 0.));
        }
        s.store.restore(&mut s.w, &rec.snapshot_id).await?;
        let id = new_id();
        let v = call(
            &mut s.w,
            json!({"type": "promote", "snapshot_id": rec.snapshot_id, "new_id": id, "steering": null}),
            "promoted",
        )
        .await?;
        strict(
            &v,
            "type id snapshot block_tokens timing_ms generated_tokens",
        )?;
        timings(&v["timing_ms"], "upper total")?;
        check(
            blocks(&v["block_tokens"])?.0 == 0
                && v["snapshot"]["tokens"] == rec.tokens
                && v["snapshot"]["prompt_sha256"] == rec.prompt_sha256,
        )?;
        let origin = Origin {
            messages: rec.messages,
            answer: rec.answer_prefix,
            boundary: rec.boundary,
            parent: Some(rec.snapshot_id),
            context: rec.context_parent,
            promoted: true,
            persistence: rec.persistence,
            ttl: self.config.default_ttl,
        };
        let promoted = Record::from_row(&self.p, &v["snapshot"], &id, self.depth, origin)?;
        s.store.register(&mut s.w, vec![promoted.clone()]).await?;
        Ok((promoted, "performed", number(&v["timing_ms"]["total"])?))
    }

    fn child(
        &self,
        parent: &Record,
        row: &Value,
        id: &str,
        messages: Value,
        answer: &str,
    ) -> Result<Record> {
        let origin = Origin {
            messages,
            answer: answer.into(),
            boundary: "readout".into(),
            parent: Some(parent.snapshot_id.clone()),
            context: if parent.boundary == "context" {
                Some(parent.snapshot_id.clone())
            } else {
                parent.context_parent.clone()
            },
            promoted: false,
            persistence: parent.persistence.clone(),
            ttl: self.config.default_ttl,
        };
        Record::from_row(&self.p, row, id, self.depth, origin)
    }

    async fn evaluate(&self, s: &mut Session, r: &Value) -> Result<Value> {
        fields(
            r,
            "model snapshot questions readout save_result_snapshot steering",
            "body",
        )?;
        fields(&r["readout"], "completed_blocks", "body.readout")?;
        let qs = questions(&r["questions"], alphabet(&self.p)?, 32)?;
        let (steering, save) = self.readout_options(r)?;
        let (parent, promotion, ms) = self.plan(s, r).await?;
        let payload: Vec<Value> = qs
            .iter()
            .map(|q| {
                let messages = parent.branch(&q.full_block())?;
                Ok(json!({
                    "id": q.id,
                    "messages": messages,
                    "answer_prefix": ANSWER,
                    "labels": q.labels,
                    "prompt_version": CONTEXT,
                    "save_as": save.then(new_id)
                }))
            })
            .collect::<Result<_>>()?;
        let result = call(
            &mut s.w,
            json!({
                "type": "evaluate",
                "snapshot_id": parent.snapshot_id,
                "readout_blocks": self.depth,
                "questions": payload,
                "steering": steering
            }),
            "result",
        )
        .await?;
        strict(
            &result,
            "type id model_sha256 runtime_sha256 generated_tokens callbacks_enabled execution_mode questions",
        )?;
        check(
            result["callbacks_enabled"] == false
                && result["model_sha256"] == self.p["model_sha256"]
                && result["runtime_sha256"] == self.p["runtime_sha256"]
                && result["execution_mode"] == self.mode(),
        )?;
        let rows = result["questions"]
            .as_array()
            .filter(|a| a.len() == qs.len())
            .ok_or_else(internal)?;
        let mut answers = json!({});
        let mut usage = json!({
            "requested_parent": r["snapshot"]["id"],
            "effective_parent": parent.snapshot_id,
            "promotion": promotion,
            "profile": self.config.profile,
            "reused_prefix_tokens": parent.tokens
        });
        let mut children = vec![];
        let (mut lower, mut upper, mut restored, mut processed) = (0u64, 0u64, 0u64, 0u64);
        let (mut restore, mut inference) = (0., 0.);
        for ((q, v), sent) in qs.iter().zip(rows).zip(&payload) {
            let mut row = v.clone();
            let b = row
                .as_object_mut()
                .and_then(|m| m.remove("snapshot"))
                .ok_or_else(internal)?;
            strict(
                &b,
                "parent suffix_tokens block_tokens restore restored_bytes restore_ms inference_ms readout_source child",
            )?;
            let raw: Raw = serde_json::from_value(row).map_err(|_| internal())?;
            let source = if self.split() { "final_30" } else { "full" };
            check(
                raw.reused_tokens == parent.tokens
                    && raw.evaluation_mode == "sequential"
                    && raw.batch_sequences == 1
                    && b["suffix_tokens"] == raw.processed_tokens
                    && b.get("readout_source").is_none_or(|v| v == source),
            )?;
            validate_branch(&b, &parent, sent["save_as"].as_str())?;
            answers[&q.id] = raw.answer(q, &self.p)?;
            usage["suffix_tokens"][&q.id] = json!(raw.processed_tokens);
            usage["readout_source"][&q.id] = json!(source);
            let (l, u) = blocks(&b["block_tokens"])?;
            lower = lower.checked_add(l).ok_or_else(internal)?;
            upper = upper.checked_add(u).ok_or_else(internal)?;
            restored = restored
                .checked_add(count(&b["restored_bytes"])?)
                .ok_or_else(internal)?;
            processed = processed
                .checked_add(raw.processed_tokens)
                .ok_or_else(internal)?;
            restore += number(&b["restore_ms"])?;
            inference += number(&b["inference_ms"])?;
            if let Some(id) = sent["save_as"].as_str() {
                children.push(self.child(
                    &parent,
                    &b["child"],
                    id,
                    sent["messages"].clone(),
                    ANSWER,
                )?);
                usage["child"][&q.id] = json!(id);
            }
        }
        check(restore.is_finite() && inference.is_finite())?;
        s.store.register(&mut s.w, children).await?;
        usage["block_tokens"] = json!({"lower": lower, "upper": upper});
        usage["timing"] =
            json!({"restore_ms": restore, "promotion_ms": ms, "inference_ms": inference});
        usage["restored_bytes"] = json!(restored);
        Ok(json!({
            "model": GEMMA,
            "answers": answers,
            "usage": {
                "input_tokens": processed,
                "output_tokens": 0
            },
            "snapshot_usage": usage
        }))
    }
}

fn timings(v: &Value, keys: &str) -> Result<()> {
    strict(v, keys)?;
    for k in keys.split_whitespace() {
        number(&v[k])?;
    }
    Ok(())
}

fn validate_branch(b: &Value, parent: &Record, save: Option<&str>) -> Result<()> {
    let suffix = count(&b["suffix_tokens"])?;
    check(
        b["parent"] == parent.snapshot_id
            && suffix > 0
            && matches!(b["restore"].as_str(), Some("resident" | "host"))
            && (b["restore"] != "resident" || b["restored_bytes"] == 0)
            && save.is_some() != b["child"].is_null(),
    )?;
    if save.is_some() {
        check(b["child"]["tokens"] == parent.tokens.checked_add(suffix).ok_or_else(internal)?)?;
    }
    Ok(())
}
