use serde_json::{Value, json};
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone)]
pub struct Error {
    pub status: u16,
    pub code: &'static str,
    pub message: String,
    pub field: Option<String>,
    pub retryable: bool,
    pub(crate) fatal: bool,
}

impl Error {
    pub(crate) fn new(status: u16, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
            field: None,
            retryable: matches!(status, 408 | 429 | 507 | 529),
            fatal: false,
        }
    }

    pub(crate) fn at(mut self, path: impl Into<String>) -> Self {
        self.field = Some(path.into());
        self
    }

    pub fn body(&self) -> Value {
        let mut body = json!({
            "error": {
                "code": self.code,
                "message": self.message,
                "retryable": self.retryable
            }
        });
        if let Some(field) = &self.field {
            body["error"]["field"] = json!(field)
        }
        body
    }

    pub(crate) fn fatal(mut self) -> Self {
        self.fatal = true;
        self
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for Error {}

pub(crate) fn invalid(field: impl Into<String>) -> Error {
    Error::new(422, "invalid_request", "request schema is invalid").at(field)
}

pub(crate) fn budget() -> Error {
    Error::new(422, "budget_error", "request exceeds model limits")
}

pub(crate) fn control() -> Error {
    Error::new(
        422,
        "unsupported_content",
        "state or question text contains model control tokens",
    )
}

pub(crate) fn unavailable() -> Error {
    Error::new(529, "unavailable", "model backend is unavailable")
}

pub(crate) fn internal() -> Error {
    Error::new(500, "internal_error", "request failed internally").fatal()
}

pub(crate) fn timeout() -> Error {
    Error::new(408, "timeout", "request timed out").fatal()
}

pub(crate) fn unknown() -> Error {
    Error::new(404, "unknown_model", "requested model is not available")
}

pub(crate) fn check(ok: bool) -> Result<()> {
    if ok { Ok(()) } else { Err(internal()) }
}

pub(crate) fn config(message: impl Into<String>) -> Error {
    Error::new(529, "unavailable", message)
}

pub(crate) fn capability(message: impl Into<String>) -> Error {
    Error::new(422, "capability_unavailable", message)
}

pub(crate) fn too_large() -> Error {
    Error::new(413, "request_too_large", "request body is too large")
}
