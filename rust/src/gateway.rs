use crate::{
    GEMMA,
    compiler::{fields, questions, render},
    error::*,
    http::body,
    mapping::alphabet,
    native::hash,
    snapshots::Snapshots,
};
use axum::{
    Json, Router,
    extract::{Path, Request, State},
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::{
    sync::{Mutex, Semaphore},
    time::timeout,
};
use uuid::Uuid;

const MAX_CONTEXTS: usize = 64;
const MAX_WAITING: usize = 16;
const QUEUE: Duration = Duration::from_secs(5);
const DEADLINE: Duration = Duration::from_secs(180);
const TTL: u64 = 600;

struct Entry {
    info: Value,
    snapshot: String,
    deadline: Instant,
    used: Instant,
    automatic: bool,
    retired: bool,
}

#[derive(Default)]
struct Registry {
    entries: HashMap<String, Entry>,
}

struct Gateway {
    engine: Arc<Snapshots>,
    registry: Mutex<Registry>,
    capacity: Semaphore,
}
type Shared = Arc<Gateway>;

fn bad() -> Error {
    Error::new(422, "invalid_request", "request schema is invalid")
}

fn unknown_context() -> Error {
    Error::new(404, "context_not_found", "context is unknown")
}

fn handle(id: &str) -> Result<&str> {
    if id.len() == 52
        && id.starts_with("ctx_")
        && id[4..]
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        Ok(id)
    } else {
        Err(bad())
    }
}

fn upstream(e: Error) -> Error {
    match e.status {
        408 => Error::new(504, "backend_timeout", "backend request timed out"),
        422 if e.code == "budget_error" => Error::new(
            422,
            "budget_error",
            "request exceeds the backend context budget",
        ),
        422 => Error::new(
            422,
            "backend_rejected",
            "backend rejected the content or model limits",
        ),
        429 => Error::new(429, "backend_busy", "backend is busy"),
        507 => Error::new(
            507,
            "backend_capacity",
            "backend snapshot capacity is exhausted",
        ),
        529 => {
            let mut err = Error::new(503, "backend_unavailable", "backend is unavailable");
            err.retryable = true;
            err
        }
        _ => Error::new(502, "backend_error", "backend request failed"),
    }
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

fn context(r: &Value) -> Result<Value> {
    render(&r["state"], "state", false).map_err(|e| {
        if e.code == "unsupported_content" {
            upstream(e)
        } else {
            bad()
        }
    })?;
    if r["instructions"].is_null() {
        return Ok(r["state"].clone());
    }
    if r["instructions"].as_str().is_none_or(str::is_empty) {
        return Err(bad());
    }
    Ok(json!({"invariant_instructions": r["instructions"], "state": r["state"]}))
}

struct Capture {
    state: Value,
    fingerprint: String,
    automatic: bool,
    ttl: u64,
}

impl Capture {
    fn new(engine: &Snapshots, r: &Value, automatic: bool) -> Result<Self> {
        let state = context(r)?;
        let ttl = if automatic {
            TTL
        } else {
            r.get("ttl_seconds").map_or(Ok(TTL), |v| {
                v.as_u64()
                    .filter(|n| (1..=86400).contains(n))
                    .ok_or_else(bad)
            })?
        };
        let p = engine.profile();
        let identity = json!({
            "version": "explicit-context-v1",
            "state": state,
            "backend": "embedded",
            "backend_uds": null,
            "model": GEMMA,
            "profile": p["profile"],
            "prompt_version": p["context_prompt_version"],
            "checkpoint": p["n_layer"]
        });
        let fingerprint = hash(render(&identity, "state", false).map_err(upstream)?);
        Ok(Self {
            state,
            fingerprint,
            ttl,
            automatic,
        })
    }
}
enum RequestKind {
    Create(Value),
    Delete(String),
    Ask(Value, Option<String>),
}

impl Registry {
    fn get(&self, id: &str) -> Result<&Entry> {
        let entry = self.entries.get(handle(id)?).ok_or_else(unknown_context)?;
        if entry.retired || entry.deadline <= Instant::now() {
            return Err(Error::new(
                410,
                "context_expired",
                "context is expired or deleted; create a new one",
            ));
        }
        Ok(entry)
    }

    async fn retire(&mut self, engine: &Snapshots, id: &str) -> Result<()> {
        let entry = self.entries.get_mut(id).ok_or_else(unknown_context)?;
        entry.retired = true;
        if let Err(e) = engine.delete(&entry.snapshot).await
            && e.code != "snapshot_not_found"
        {
            return Err(upstream(e));
        }
        self.entries.remove(id);
        Ok(())
    }

    async fn sweep(&mut self, engine: &Snapshots) {
        let expired: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, e)| e.retired || e.deadline <= Instant::now())
            .map(|(id, _)| id.clone())
            .collect();
        for id in expired {
            if self.retire(engine, &id).await.is_err() {
                break;
            }
        }
    }

    async fn capture(&mut self, engine: &Snapshots, c: &Capture) -> Result<String> {
        self.sweep(engine).await;
        if c.automatic
            && self.entries.len() >= MAX_CONTEXTS
            && let Some(id) = self
                .entries
                .iter()
                .filter(|(_, e)| e.automatic && !e.retired)
                .min_by_key(|(_, e)| e.used)
                .map(|(id, _)| id.clone())
        {
            self.retire(engine, &id).await?
        }
        if self.entries.len() >= MAX_CONTEXTS {
            return Err(Error::new(
                507,
                "context_capacity",
                "harness context capacity is exhausted",
            ));
        }
        let p = engine.profile();
        let started = Instant::now();
        let expires = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64()
            + c.ttl as f64;
        let snapshot = engine
            .create(json!({
                "input": {
                    "kind": "context",
                    "state": c.state
                },
                "checkpoints": [p["n_layer"]],
                "ttl_seconds": c.ttl
            }))
            .await
            .map_err(upstream)?;
        let key = format!(
            "ctx_{}{:.16}",
            Uuid::new_v4().simple(),
            Uuid::new_v4().simple().to_string()
        );
        let info = json!({
            "context_id": key,
            "input_sha256": c.fingerprint,
            "model": GEMMA,
            "profile": p["profile"],
            "prompt_version": p["context_prompt_version"],
            "completed_blocks": p["n_layer"],
            "expires_at": expires,
            "capture_ms": ms(started),
            "successful_decisions": 0
        });
        let snapshot = snapshot["snapshots"][0]["id"]
            .as_str()
            .ok_or_else(internal)?
            .to_owned();
        self.entries.insert(
            key.clone(),
            Entry {
                info,
                snapshot,
                deadline: started + Duration::from_secs(c.ttl),
                used: started,
                automatic: c.automatic,
                retired: false,
            },
        );
        self.get(&key)?;
        Ok(key)
    }

    async fn ask(&mut self, engine: &Snapshots, id: &str, batches: &[Value]) -> Result<Value> {
        let sid = self.get(id)?.snapshot.clone();
        let mut result = Value::Null;
        for (i, qs) in batches.iter().enumerate() {
            let input = json!({
                "snapshot": {
                    "id": sid,
                    "relationship": "followup"
                },
                "questions": qs,
                "readout": {
                    "completed_blocks": engine.profile()["n_layer"]
                }
            });
            let response = match engine.decide(input).await {
                Ok(v) => v,
                Err(e) if e.code == "snapshot_not_found" => {
                    self.entries.remove(id);
                    return Err(Error::new(
                        410,
                        if i == 0 {
                            "context_lost"
                        } else {
                            "context_lost_after_progress"
                        },
                        "backend snapshot was lost; no complete answer bundle returned",
                    ));
                }
                Err(e) => {
                    let mut err = upstream(e);
                    if i > 0 {
                        err.retryable = false
                    }
                    return Err(err);
                }
            };
            if i == 0 {
                result = response;
            } else {
                merge(&mut result, response)?;
            }
        }
        let entry = self.entries.get_mut(id).ok_or_else(unknown_context)?;
        entry.used = Instant::now();
        let n = entry.info["successful_decisions"].as_u64().unwrap() + 1;
        entry.info["successful_decisions"] = json!(n);
        let capture = entry.info["capture_ms"].as_f64().unwrap();
        result["context_usage"] = json!({
            "successful_decisions": n,
            "capture_ms": capture,
            "amortized_capture_ms": capture/n as f64,
            "capture_ms_this_request": 0.0,
            "mode": "immutable_context",
            "context_id": id
        });
        result["execution"] = json!({"decision_batches": batches.len(), "busy_retries": 0});
        Ok(result)
    }

    async fn decide(
        &mut self,
        engine: &Snapshots,
        r: Value,
        cookie: Option<String>,
    ) -> Result<(Value, Option<String>)> {
        let manual = r.get("context_id").is_some();
        fields(
            &r,
            if manual {
                "context_id questions"
            } else {
                "model state questions instructions"
            },
            "body",
        )
        .map_err(|_| bad())?;
        let qs = r["questions"]
            .as_object()
            .filter(|m| (1..=64).contains(&m.len()))
            .ok_or_else(bad)?;
        let mut batches = vec![];
        let mut entries = qs.iter();
        while let Some((k, v)) = entries.next() {
            let batch = Value::Object(
                std::iter::once((k, v))
                    .chain(entries.by_ref().take(31))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            );
            questions(&batch, alphabet(engine.profile())?, 32).map_err(|e| {
                if e.code == "invalid_request" {
                    bad()
                } else {
                    upstream(e)
                }
            })?;
            batches.push(batch);
        }
        if manual {
            let id = r["context_id"].as_str().ok_or_else(bad)?;
            return Ok((self.ask(engine, id, &batches).await?, None));
        }
        if let Some(m) = r.get("model")
            && m != GEMMA
        {
            return Err(if m.is_string() {
                Error::new(404, "unknown_model", "requested model is unavailable")
            } else {
                bad()
            });
        }
        let capture = Capture::new(engine, &r, true)?;
        let mut reason = if cookie.is_none() {
            "new_session"
        } else {
            "expired_or_evicted"
        };
        let mut hit = false;
        if let Some(id) = &cookie
            && let Some(entry) = self.entries.get(id)
            && entry.automatic
        {
            if entry.retired || entry.deadline <= Instant::now() {
                self.retire(engine, id).await?;
            } else if entry.info["input_sha256"] != capture.fingerprint {
                reason = "state_or_profile_changed";
                self.retire(engine, id).await?;
            } else {
                hit = true;
                reason = "same_stable_context";
            }
        }
        let mut id = if hit {
            cookie.unwrap()
        } else {
            self.capture(engine, &capture).await?
        };
        let mut cost = if hit {
            0.
        } else {
            self.entries[&id].info["capture_ms"].as_f64().unwrap()
        };
        let mut answer = self.ask(engine, &id, &batches).await;
        if answer.as_ref().is_err_and(|e| e.code == "context_lost") {
            hit = false;
            reason = "backend_lost";
            id = self.capture(engine, &capture).await?;
            cost += self.entries[&id].info["capture_ms"].as_f64().unwrap();
            answer = self.ask(engine, &id, &batches).await;
        }
        if answer.is_err() && !hit {
            let _ = self.retire(engine, &id).await;
        }
        let mut result = answer?;
        let entry = &self.entries[&id];
        let usage = &mut result["context_usage"];
        usage.as_object_mut().unwrap().remove("context_id");
        usage["mode"] = json!("automatic_context");
        usage["cache"] = json!(if hit { "hit" } else { "miss" });
        usage["capture_reason"] = json!(reason);
        usage["capture_ms_this_request"] = json!(cost);
        usage["expires_at"] = entry.info["expires_at"].clone();
        usage["session_transport"] = json!("cookie");
        let age = entry
            .deadline
            .saturating_duration_since(Instant::now())
            .as_secs()
            .max(1);
        Ok((
            result,
            Some(format!(
                "unridden_context={id}; HttpOnly; Max-Age={age}; Path=/v1; SameSite=strict"
            )),
        ))
    }
}

fn merge(a: &mut Value, b: Value) -> Result<()> {
    for path in [
        "/answers",
        "/snapshot_usage/suffix_tokens",
        "/snapshot_usage/readout_source",
    ] {
        a.pointer_mut(path)
            .and_then(Value::as_object_mut)
            .ok_or_else(internal)?
            .extend(
                b.pointer(path)
                    .and_then(Value::as_object)
                    .ok_or_else(internal)?
                    .clone(),
            )
    }
    for path in [
        "/usage/input_tokens",
        "/snapshot_usage/block_tokens/lower",
        "/snapshot_usage/block_tokens/upper",
        "/snapshot_usage/reused_prefix_tokens",
        "/snapshot_usage/restored_bytes",
    ] {
        let x = a.pointer_mut(path).ok_or_else(internal)?;
        *x = json!(
            x.as_u64()
                .unwrap()
                .checked_add(
                    b.pointer(path)
                        .and_then(Value::as_u64)
                        .ok_or_else(internal)?
                )
                .ok_or_else(internal)?
        );
    }
    for k in ["restore_ms", "promotion_ms", "inference_ms"] {
        let x = &mut a["snapshot_usage"]["timing"][k];
        *x = json!(
            x.as_f64().ok_or_else(internal)?
                + b["snapshot_usage"]["timing"][k]
                    .as_f64()
                    .ok_or_else(internal)?
        );
    }
    Ok(())
}

impl Gateway {
    async fn run(&self, kind: RequestKind) -> Result<Response> {
        let start = Instant::now();
        let _permit = self
            .capacity
            .try_acquire()
            .map_err(|_| Error::new(429, "busy", "harness capacity is busy"))?;
        let mut registry = timeout(QUEUE, self.registry.lock())
            .await
            .map_err(|_| Error::new(429, "busy", "harness wait budget was exhausted"))?;
        let queue = ms(start);
        let (status, mut value, cookie) = timeout(DEADLINE, async {
            match kind {
                RequestKind::Create(r) => {
                    fields(&r, "state instructions ttl_seconds", "body").map_err(|_| bad())?;
                    let c = Capture::new(&self.engine, &r, false)?;
                    let id = registry.capture(&self.engine, &c).await?;
                    Ok((
                        StatusCode::CREATED,
                        registry.entries[&id].info.clone(),
                        None,
                    ))
                }
                RequestKind::Delete(id) => {
                    registry.retire(&self.engine, handle(&id)?).await?;
                    Ok((StatusCode::OK, json!({"deleted": id}), None))
                }
                RequestKind::Ask(r, cookie) => {
                    let (v, c) = registry.decide(&self.engine, r, cookie).await?;
                    Ok::<_, Error>((StatusCode::OK, v, c))
                }
            }
        })
        .await
        .map_err(|_| {
            Error::new(
                504,
                "request_timeout",
                "operation exceeded its time budget; its outcome may be incomplete",
            )
        })??;
        if value.get("deleted").is_none() {
            let elapsed = ms(start);
            value["timing"] = json!({
                "orchestration_ms": elapsed,
                "backend_http_ms": 0.0,
                "queue_ms": queue,
                "backoff_ms": 0.0,
                "local_ms": (elapsed-queue).max(0.)
            });
        }
        let mut response = (status, Json(value)).into_response();
        if let Some(c) = cookie {
            response.headers_mut().insert(
                header::SET_COOKIE,
                HeaderValue::from_str(&c).map_err(|_| internal())?,
            );
        }
        Ok(response)
    }

    fn models(&self) -> Value {
        let mut model = self.engine.models()["models"][0].clone();
        model["limits"]
            .as_object_mut()
            .unwrap()
            .retain(|k, _| matches!(k.as_str(), "checkpoints" | "context_tokens" | "questions"));
        model["capabilities"]
            .as_object_mut()
            .unwrap()
            .retain(|k, _| matches!(k.as_str(), "operations" | "readout_blocks" | "generation"));
        json!({
            "models": [model],
            "harness": {
                "version": "decision-gateway-v1",
                "concurrency": 1,
                "max_waiting": MAX_WAITING,
                "request_timeout_seconds": DEADLINE.as_secs(),
                "queue_timeout_seconds": QUEUE.as_secs(),
                "backend_busy_timeout_seconds": 5.0,
                "max_questions": 64,
                "backend_questions_per_batch": 32,
                "max_contexts": MAX_CONTEXTS,
                "max_request_bytes": self.engine.max_request_bytes(),
                "max_ttl_seconds": 86400,
                "persistent_handles": false,
                "automatic_recapture": true,
                "explicit_context_recapture": false,
                "snapshot_policy": "auto",
                "automatic_sessions": "cookie_scoped_latest_context",
                "automatic_ttl_seconds": TTL,
                "automatic_lost_snapshot_recaptures": 1
            }
        })
    }
}

pub fn gateway_router(engine: Arc<Snapshots>) -> Router {
    let state = Arc::new(Gateway {
        engine,
        registry: Mutex::default(),
        capacity: Semaphore::new(MAX_WAITING + 1),
    });
    let weak = Arc::downgrade(&state);
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_secs(5)).await;
            let Some(g) = weak.upgrade() else { break };
            if let Ok(mut r) = g.registry.try_lock() {
                r.sweep(&g.engine).await;
            }
        }
    });
    Router::new()
        .route(
            "/health",
            get(|State(g): State<Shared>| async move {
                g.engine.health().await.map_err(upstream)?;
                Ok::<_, Error>(Json(json!({"status": "ok", "backend": "ok"})))
            }),
        )
        .route(
            "/v1/models",
            get(|State(g): State<Shared>| async move { Json(g.models()) }),
        )
        .route(
            "/v1/contexts",
            post(|State(g): State<Shared>, req: Request| async move {
                let r = body(req, g.engine.max_request_bytes()).await?;
                g.run(RequestKind::Create(r)).await
            }),
        )
        .route(
            "/v1/contexts/{id}",
            get(
                |State(g): State<Shared>, Path(id): Path<String>| async move {
                    g.registry
                        .lock()
                        .await
                        .get(&id)
                        .map(|e| Json(e.info.clone()))
                },
            )
            .delete(
                |State(g): State<Shared>, Path(id): Path<String>| async move {
                    g.run(RequestKind::Delete(id)).await
                },
            ),
        )
        .route(
            "/v1/decisions",
            post(|State(g): State<Shared>, req: Request| async move {
                let secure = req.uri().scheme_str() == Some("https");
                let cookie = req
                    .headers()
                    .get(header::COOKIE)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| {
                        s.split(';')
                            .find_map(|c| c.trim().strip_prefix("unridden_context="))
                    })
                    .map(str::to_owned);
                let r = body(req, g.engine.max_request_bytes()).await?;
                let mut result = g.run(RequestKind::Ask(r, cookie)).await?;
                if secure && let Some(v) = result.headers_mut().get_mut(header::SET_COOKIE) {
                    *v =
                        HeaderValue::from_str(&format!("{}; Secure", v.to_str().unwrap())).unwrap();
                }
                Ok::<_, Error>(result)
            }),
        )
        .layer(axum::middleware::map_response(
            |mut res: Response| async move {
                res.headers_mut()
                    .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                res
            },
        ))
        .with_state(state)
}
