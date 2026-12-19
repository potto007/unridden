use crate::{Engine, Options, error::*};
use axum::{
    Json, Router,
    body::to_bytes,
    extract::{RawQuery, Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::Value;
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
    serde_json::from_slice(&bytes)
        .map_err(|_| Error::new(400, "malformed_json", "request body is not valid JSON"))
}
fn flag(query: &Option<String>, key: &str) -> Result<bool> {
    let value = query
        .as_deref()
        .unwrap_or("")
        .split('&')
        .rev()
        .filter_map(|s| s.split_once('='))
        .find(|(k, _)| *k == key)
        .map(|(_, v)| v)
        .unwrap_or("false");
    match value.to_ascii_lowercase().as_str() {
        "true" | "1" | "on" | "y" | "yes" | "t" => Ok(true),
        "false" | "0" | "off" | "n" | "no" | "f" => Ok(false),
        _ => Err(invalid(format!("query.{key}"))),
    }
}
async fn decide(
    State(e): State<Arc<Engine>>,
    RawQuery(q): RawQuery,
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
    Router::new()
        .route(
            "/health",
            get(|State(e): State<Arc<Engine>>| async move { e.health().map(Json) }),
        )
        .route(
            "/v1/models",
            get(|State(e): State<Arc<Engine>>| async move { Json(e.models()) }),
        )
        .route("/v1/decisions", post(decide))
        .route("/v1/systemone", post(decide))
        .with_state(engine)
}
