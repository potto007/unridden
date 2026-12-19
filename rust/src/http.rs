use crate::{Engine, Options, error::*, snapshots::Snapshots};
use axum::{
    Json, Router,
    body::to_bytes,
    extract::{Path, Query, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

impl IntoResponse for Error {
    fn into_response(self) -> Response {
        (
            StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            Json(self.body()),
        )
            .into_response()
    }
}

pub(crate) async fn body(req: Request, limit: usize) -> Result<Value> {
    let headers = req.headers();
    if !headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split(';').next())
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("application/json"))
    {
        return Err(Error::new(
            415,
            "unsupported_media_type",
            "content-type must be application/json",
        ));
    }
    if let Some(length) = headers.get("content-length") {
        let n = length
            .to_str()
            .ok()
            .and_then(|x| x.parse::<usize>().ok())
            .ok_or_else(|| Error::new(400, "invalid_content_length", "invalid content-length"))?;
        if n > limit {
            return Err(too_large());
        }
    }
    let bytes = to_bytes(req.into_body(), limit)
        .await
        .map_err(|_| too_large())?;
    if bytes.is_empty() {
        return Err(invalid("body"));
    }
    serde_json::from_slice(&bytes).map_err(|error| {
        let token = bytes
            .split(|b| *b == b'\n')
            .nth(error.line().saturating_sub(1))
            .and_then(|line| line.get(error.column().saturating_sub(1)..))
            .unwrap_or_default()
            .split(|b| b.is_ascii_whitespace() || matches!(*b, b',' | b']' | b'}'))
            .next()
            .unwrap_or_default();
        if matches!(token, b"NaN" | b"Infinity" | b"-Infinity")
            || error.to_string().starts_with("number out of range")
        {
            invalid("body")
        } else {
            Error::new(400, "malformed_json", "request body is not valid JSON")
        }
    })
}

fn flag(query: &HashMap<String, String>, key: &str) -> Result<bool> {
    let Some(value) = query.get(key) else {
        return Ok(false);
    };
    match value.to_ascii_lowercase().as_str() {
        "true" | "1" | "on" | "y" | "yes" | "t" => Ok(true),
        "false" | "0" | "off" | "n" | "no" | "f" => Ok(false),
        _ => Err(invalid(format!("query.{key}"))),
    }
}

async fn decide(
    State(e): State<Arc<Engine>>,
    Query(q): Query<HashMap<String, String>>,
    req: Request,
) -> Result<Json<Value>> {
    let r = body(req, e.config.max_request_bytes).await?;
    e.decide(
        r,
        Options {
            diagnostics: flag(&q, "diagnostics")?,
            probe: flag(&q, "probe")?,
        },
    )
    .await
    .map(Json)
}

pub fn router(engine: Arc<Engine>) -> Router {
    v1_routes(engine.clone()).route(
        "/health",
        get(move || async move { engine.health().map(Json) }),
    )
}

fn v1_routes<S: Clone + Send + Sync + 'static>(engine: Arc<Engine>) -> Router<S> {
    Router::new()
        .route(
            "/v1/models",
            get(|State(e): State<Arc<Engine>>| async move { Json(e.models()) }),
        )
        .route("/v1/decisions", post(decide))
        .route("/v1/systemone", post(decide))
        .with_state(engine)
}

async fn disabled_v1(
    State(s): State<Arc<Snapshots>>,
    Query(q): Query<HashMap<String, String>>,
    req: Request,
) -> Result<Json<Value>> {
    let r = body(req, s.max_request_bytes()).await?;
    flag(&q, "diagnostics")?;
    flag(&q, "probe")?;
    if let Err(err) = crate::compiler::decision(&r, crate::mapping::alphabet(s.profile())?, 32)
        && err.code == "invalid_request"
    {
        return Err(err);
    }
    Err(unavailable())
}

pub fn snapshot_router(v1: Option<Arc<Engine>>, snap: Arc<Snapshots>) -> Router {
    let primary = v1.clone();
    let backend = snap.clone();
    let health = get(move || async move {
        let status = backend.health().await?;
        primary
            .as_ref()
            .map_or(Ok(status), |e| e.health())
            .map(Json)
    });
    let app = if let Some(engine) = v1 {
        v1_routes(engine)
    } else {
        let disabled = post(disabled_v1);
        Router::new()
            .route("/v1/models", get(|| async { Json(json!({"models": []})) }))
            .route("/v1/decisions", disabled.clone())
            .route("/v1/systemone", disabled)
    };
    app.route("/health", health)
        .route(
            "/v2/models",
            get(|State(s): State<Arc<Snapshots>>| async move { Json(s.models()) }),
        )
        .route(
            "/v2/snapshots",
            post(|State(s): State<Arc<Snapshots>>, req: Request| async move {
                s.create(body(req, s.max_request_bytes()).await?)
                    .await
                    .map(Json)
            }),
        )
        .route(
            "/v2/decisions",
            post(|State(s): State<Arc<Snapshots>>, req: Request| async move {
                s.decide(body(req, s.max_request_bytes()).await?)
                    .await
                    .map(Json)
            }),
        )
        .route(
            "/v2/state-evaluations",
            post(|State(s): State<Arc<Snapshots>>, req: Request| async move {
                s.state_eval(body(req, s.max_request_bytes()).await?)
                    .await
                    .map(Json)
            }),
        )
        .route(
            "/v2/rider",
            post(|State(s): State<Arc<Snapshots>>, req: Request| async move {
                s.ride(body(req, s.max_request_bytes()).await?)
                    .await
                    .map(Json)
            }),
        )
        .route(
            "/v2/snapshots/{id}",
            get(
                |State(s): State<Arc<Snapshots>>, Path(id): Path<String>| async move {
                    s.metadata(&id).await.map(Json)
                },
            )
            .delete(
                |State(s): State<Arc<Snapshots>>, Path(id): Path<String>| async move {
                    s.delete(&id).await.map(Json)
                },
            ),
        )
        .route("/v2/snapshots/{id}/vectors", get(vectors))
        .with_state(snap)
}

async fn vectors(
    State(s): State<Arc<Snapshots>>,
    Path(id): Path<String>,
    Query(params): Query<HashMap<String, String>>,
) -> Result<Json<Value>> {
    let which = params.get("which").ok_or_else(|| invalid("query.which"))?;
    let begin = params
        .get("row_begin")
        .map_or(Ok(0), |x| x.parse().map_err(|_| invalid("query.row_begin")))?;
    let end = params
        .get("row_end")
        .and_then(|x| x.parse().ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| invalid("query.row_end"))?;
    s.vectors(&id, which, begin, end).await.map(Json)
}
