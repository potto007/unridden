#![forbid(unsafe_code)]
#![recursion_limit = "256"]
mod calibration;
mod compiler;
mod error;
#[cfg(feature = "server")]
mod gateway;
#[cfg(feature = "server")]
mod http;
mod mapping;
mod native;
pub mod snapshots;

pub use compiler::{PREPARED_VERSION, PROMPT_VERSION};
pub use error::{Error, Result};
#[cfg(feature = "server")]
pub use gateway::gateway_router;
#[cfg(feature = "server")]
pub use http::{router, snapshot_router};
pub use native::NativeConfig;

use calibration::Calibration;
use compiler::*;
use error::*;
use mapping::*;
use native::{Worker, hash, strict};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::{Mutex, MutexGuard};
use uuid::Uuid;

pub const CAPABILITY: &str = "rubric-prefix-v1";
pub const GEMMA: &str = "local-gemma-unridden-v1";
pub const GLIMMER: &str = "local-muse-glimmer-unridden-v1";
pub const QWEN4: &str = "local-qwen4-unridden-v1";

#[derive(Default, Clone, Copy, Debug)]
pub struct Options {
    pub diagnostics: bool,
    pub probe: bool,
}

pub struct PreparedDecision {
    generation: Uuid,
    identity: String,
    question: Question,
    header: String,
    valid: AtomicBool,
}

impl PreparedDecision {
    pub fn identity(&self) -> &str {
        &self.identity
    }
}

struct Session {
    worker: Worker,
    resident: Option<(String, u64)>,
}

pub struct Engine {
    config: NativeConfig,
    profile: Value,
    session: Mutex<Option<Session>>,
    generation: Uuid,
    calibration: Option<Calibration>,
    fingerprint: String,
}

impl Engine {
    pub async fn start(config: NativeConfig) -> Result<Self> {
        let calibration = Calibration::load(&config)?;
        let (worker, mut p) =
            tokio::time::timeout(config.startup_timeout, Worker::start(&config, None, &[]))
                .await
                .map_err(|_| timeout())??;
        strict(
            &p,
            "type protocol_version model_id model_name model_sha256 runtime_sha256 labels label_token_ids context_size batch_size ubatch_size threads max_questions batched_mode batched_context generated_tokens callbacks_enabled execution_mode prepared_capability",
        )?;
        alphabet(&p)?;
        check(
            p["type"] == "hello"
                && p["protocol_version"] == 3
                && matches!(p["model_id"].as_str(), Some(GEMMA | GLIMMER | QWEN4))
                && p["model_name"].is_string()
                && p["max_questions"] == config.max_questions
                && p["batched_mode"] == config.batched
                && p["batched_context"]
                    == if config.batched {
                        config.batched_context
                    } else {
                        0
                    }
                && p["execution_mode"] == "full"
                && p["generated_tokens"] == 0
                && p["callbacks_enabled"] == false
                && (p.get("prepared_capability").is_none()
                    || (p["prepared_capability"] == CAPABILITY
                        && p["model_id"] == GLIMMER
                        && !config.batched)),
        )?;
        p["llama_revision"] = json!(worker.revision);
        p["tested_revision"] = json!(worker.tested);
        if let Some(cal) = &calibration {
            cal.bind(&p)?;
        }
        let fingerprint = worker.fingerprint.clone();
        Ok(Self {
            profile: p,
            config,
            generation: Uuid::new_v4(),
            session: Mutex::new(Some(Session {
                worker,
                resident: None,
            })),
            calibration,
            fingerprint,
        })
    }

    pub fn profile(&self) -> &Value {
        &self.profile
    }

    pub fn health(&self) -> Result<Value> {
        if let Ok(mut slot) = self.session.try_lock()
            && !slot.as_mut().is_some_and(|s| s.worker.alive())
        {
            return Err(unavailable());
        }
        Ok(json!({"status": "ok", "model": self.profile["model_id"]}))
    }

    pub async fn close(&self) {
        if let Some(s) = self.session.lock().await.take() {
            s.worker.stop().await
        }
    }

    pub fn models(&self) -> Value {
        let p = &self.profile;
        let cal = self.calibration.as_ref();
        json!({
            "models": [{
                "id": p["model_id"],
                "limits": {
                    "protocol_choice_options": 255,
                    "backend_options": p["labels"].as_array().unwrap().len(),
                    "score_levels": 10,
                    "context_tokens": p["context_size"],
                    "questions": p["max_questions"],
                    "request_bytes": self.config.max_request_bytes,
                    "concurrency": 1
                },
                "capabilities": {
                    "primitives": ["choice", "score", "noul"],
                    "execution": "full_only",
                    "generation": false,
                    "confidence": "max_probability_v1",
                    "score": "zero_based_expected_value",
                    "probabilities": "conditional_on_allowed_single_token_labels",
                    "calibrated_confidence": cal.map(|_|calibration::FORMULA),
                    "escalation_gate": cal.is_some(),
                    "permutation_probe": cal.is_some()
                },
                "calibration": cal.map(Calibration::binding),
                "runtime": {
                    "context": p["context_size"],
                    "batch": p["batch_size"],
                    "ubatch": p["ubatch_size"],
                    "threads": p["threads"],
                    "batched": p["batched_mode"],
                    "batched_context": p["batched_context"],
                    "generated_tokens": 0,
                    "callbacks_enabled": false,
                    "llama_revision": p["llama_revision"],
                    "tested_revision": p["tested_revision"]
                }
            }]
        })
    }

    pub fn prepared_capability(&self) -> Option<&'static str> {
        (self.profile["prepared_capability"] == CAPABILITY
            && self.calibration.is_none()
            && self.config.share_prefix
            && self.health().is_ok())
        .then_some(CAPABILITY)
    }

    pub fn prepare(&self, owner: &str, question: Value) -> Result<PreparedDecision> {
        if owner.is_empty() {
            return Err(invalid("owner"));
        }
        if self.prepared_capability().is_none() {
            return Err(capability("prepared rubric is unavailable"));
        }
        self.bounds(&question)?;
        let q = Question::parse("", &question, alphabet(&self.profile)?, "question")?;
        let header = q.rubric();
        let identity = hash(
            json!([
                CAPABILITY,
                PREPARED_VERSION,
                owner,
                self.generation.to_string(),
                Uuid::new_v4().to_string(),
                self.profile,
                self.fingerprint,
                question,
                header
            ])
            .to_string(),
        );
        Ok(PreparedDecision {
            identity,
            generation: self.generation,
            question: q,
            header,
            valid: AtomicBool::new(true),
        })
    }

    fn slot(&self) -> Result<MutexGuard<'_, Option<Session>>> {
        self.session
            .try_lock()
            .map_err(|_| Error::new(429, "busy", "the model is serving another request"))
    }

    fn validate(&self, h: &PreparedDecision) -> Result<()> {
        if self.generation != h.generation || !h.valid.load(Ordering::Acquire) {
            Err(Error::new(
                409,
                "stale_prepared",
                "prepared handle is invalid",
            ))
        } else {
            Ok(())
        }
    }

    pub async fn invalidate(&self, h: &PreparedDecision) -> Result<()> {
        let mut slot = self.slot()?;
        self.validate(h)?;
        let mut s = slot.take().ok_or_else(unavailable)?;
        h.valid.store(false, Ordering::Release);
        if s.resident.as_ref().is_some_and(|(id, _)| *id == h.identity) {
            let r = s
                .worker
                .call(json!({"type": "invalidate", "prepared_id": h.identity}))
                .await?;
            strict(&r, "type id prepared_id")?;
            check(r["type"] == "invalidated" && r["prepared_id"] == h.identity)?;
            s.resident = None;
        }
        *slot = Some(s);
        Ok(())
    }

    fn bounds(&self, v: &Value) -> Result<()> {
        if v.to_string().len() > self.config.max_request_bytes {
            Err(too_large())
        } else {
            Ok(())
        }
    }

    pub async fn decide_prepared(
        &self,
        h: &PreparedDecision,
        id: &str,
        state: Value,
        options: Options,
    ) -> Result<Value> {
        if id.is_empty() {
            return Err(invalid("body.questions"));
        }
        self.bounds(&state)?;
        if id.len() > self.config.max_request_bytes {
            return Err(too_large());
        }
        let state = render(&state, "body.state", false)?;
        let mut q = h.question.clone();
        q.id = id.to_owned();
        self.run(&[q], &state, options, Some(h)).await
    }

    pub async fn decide(&self, request: Value, options: Options) -> Result<Value> {
        self.bounds(&request)?;
        fields(&request, "model state questions", "body")?;
        let state = render(
            request.get("state").ok_or_else(|| invalid("body.state"))?,
            "body.state",
            false,
        )?;
        let qs = questions(
            &request["questions"],
            alphabet(&self.profile)?,
            self.config.max_questions,
        )?;
        if let Some(model) = request.get("model") {
            if !model.is_string() {
                return Err(invalid("body.model"));
            }
            if model != &self.profile["model_id"] {
                return Err(unknown());
            }
        }
        self.run(&qs, &state, options, None).await
    }

    async fn run(
        &self,
        qs: &[Question],
        state: &str,
        options: Options,
        h: Option<&PreparedDecision>,
    ) -> Result<Value> {
        if options.probe && !options.diagnostics {
            return Err(Error::new(
                422,
                "invalid_request",
                "probe=true requires diagnostics=true",
            )
            .at("probe"));
        }
        if options.probe && self.calibration.is_none() {
            return Err(
                capability("probe=true needs a calibration table loaded on the server").at("probe"),
            );
        }
        let mut slot = self.slot()?;
        if let Some(handle) = h {
            self.validate(handle)?
        }
        let mut s = slot.take().ok_or_else(unavailable)?;
        let outcome = self.evaluate(&mut s, qs, state, options, h).await;
        if !outcome.as_ref().is_err_and(|e| e.fatal) {
            *slot = Some(s)
        } else {
            s.worker.stop().await
        }
        outcome
    }

    async fn evaluate(
        &self,
        s: &mut Session,
        qs: &[Question],
        state: &str,
        options: Options,
        h: Option<&PreparedDecision>,
    ) -> Result<Value> {
        let (mut body, raw) = self.pass(s, qs, state, options.diagnostics, h).await?;
        if options.diagnostics
            && let Some(cal) = &self.calibration
        {
            let mut probes = vec![];
            for (i, (q, row)) in qs.iter().zip(&raw).enumerate() {
                let d = &mut body["diagnostics"][&q.id];
                if cal.annotate(q, row, d)? && options.probe {
                    probes.push((i, q.reversed()?))
                }
            }
            if !probes.is_empty() {
                let (indices, reversed): (Vec<_>, Vec<_>) = probes.into_iter().unzip();
                let (probe, rows) = self.pass(s, &reversed, state, true, None).await?;
                body["usage"]["input_tokens"] = json!(
                    body["usage"]["input_tokens"]
                        .as_u64()
                        .unwrap()
                        .checked_add(probe["usage"]["input_tokens"].as_u64().unwrap())
                        .ok_or_else(internal)?
                );
                for ((i, row), rev) in indices.into_iter().zip(&rows).zip(&reversed) {
                    let q = &qs[i];
                    cal.probe(q, &raw[i], rev, row, &mut body["diagnostics"][&q.id])?;
                }
            }
        }
        Ok(body)
    }

    async fn pass(
        &self,
        s: &mut Session,
        qs: &[Question],
        state: &str,
        diagnostics: bool,
        h: Option<&PreparedDecision>,
    ) -> Result<(Value, Vec<Raw>)> {
        let rows: Vec<_> = qs
            .iter()
            .map(|q| {
                q.payload(
                    state,
                    self.config.share_prefix,
                    h.map(|a| a.header.as_str()),
                )
            })
            .collect();
        let mut req = json!({"type": "evaluate", "questions": rows});
        if let Some(handle) = h {
            req["prepared_id"] = json!(handle.identity)
        }
        let r = s.worker.call(req).await?;
        strict(
            &r,
            "type id model_sha256 runtime_sha256 generated_tokens callbacks_enabled execution_mode batched_fallback questions prepared_id prefix_tokens",
        )?;
        let p = &self.profile;
        check(
            r["type"] == "result"
                && r["model_sha256"] == p["model_sha256"]
                && r["runtime_sha256"] == p["runtime_sha256"]
                && r["generated_tokens"] == 0
                && r["callbacks_enabled"] == false
                && r["execution_mode"] == "full",
        )?;
        let fallback = r.get("batched_fallback").ok_or_else(internal)?;
        check(fallback.is_null() || self.config.batched && fallback == "context")?;
        let batch = self.config.batched && fallback.is_null();
        let mode = if batch { "batched" } else { "sequential" };
        let raw: Vec<Raw> =
            serde_json::from_value(r["questions"].clone()).map_err(|_| internal())?;
        check(raw.len() == qs.len())?;
        let first = &raw[0];
        if let Some(handle) = h {
            let n = r["prefix_tokens"].as_u64().ok_or_else(internal)?;
            check(
                r["prepared_id"] == handle.identity
                    && n < first.prompt_tokens
                    && (first.reused_tokens == 0
                        || first.reused_tokens == n
                            && s.resident
                                .as_ref()
                                .is_some_and(|(id, len)| *id == handle.identity && *len == n)),
            )?;
            s.resident = (n > 0).then(|| (handle.identity.clone(), n));
        } else {
            check(
                first.reused_tokens == 0
                    && r.get("prepared_id").is_none()
                    && r.get("prefix_tokens").is_none(),
            )?;
            s.resident = None;
        }
        let mut body =
            json!({"model": p["model_id"], "answers": {}, "usage": {"output_tokens": 0}});
        let mut tokens = 0u64;
        for (q, row) in qs.iter().zip(&raw) {
            check(
                row.evaluation_mode == mode
                    && row.batch_sequences == if batch { qs.len() } else { 1 }
                    && (self.config.share_prefix || row.reused_tokens == 0),
            )?;
            body["answers"][&q.id] = row.answer(q, p)?;
            tokens = tokens
                .checked_add(row.processed_tokens)
                .ok_or_else(internal)?;
            if diagnostics {
                body["diagnostics"][&q.id] = row.diagnostics(
                    q,
                    p,
                    if h.is_some() {
                        PREPARED_VERSION
                    } else {
                        PROMPT_VERSION
                    },
                );
            }
        }
        body["usage"]["input_tokens"] = json!(tokens);
        if self.config.batched {
            body["evaluation"] = json!({"mode": mode});
            if !fallback.is_null() {
                body["evaluation"]["fallback"] = fallback.clone();
            }
        }
        Ok((body, raw))
    }
}
