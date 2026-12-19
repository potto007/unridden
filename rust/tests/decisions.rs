#![cfg(unix)]
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::PathBuf,
    sync::{Arc, OnceLock},
    time::Duration,
};
use tempfile::{TempDir, tempdir};
use unridden::{CAPABILITY, Engine, GLIMMER, NativeConfig, Options};

fn hash(v: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(v))
}

const SCRIPT: &[u8] = include_bytes!("worker.py");

fn shared_worker() -> &'static PathBuf {
    static WORKER: OnceLock<(TempDir, PathBuf)> = OnceLock::new();
    &WORKER
        .get_or_init(|| {
            let dir = tempdir().unwrap();
            let path = dir.path().join("worker");
            fs::write(&path, SCRIPT).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
            (dir, path)
        })
        .1
}

fn fixture(prepared: bool) -> (TempDir, NativeConfig) {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let worker = root.join("worker");
    let script = SCRIPT;
    fs::hard_link(shared_worker(), &worker).unwrap();
    let model = root.join("model");
    fs::write(&model, GLIMMER).unwrap();
    let inventory = json!({"lib": hash(b"fixture")});
    fs::create_dir(root.join("runtime")).unwrap();
    fs::write(root.join("runtime/lib"), b"fixture").unwrap();
    let mut m = json!({
        "schema_version": 2,
        "executable": "worker",
        "executable_sha256": hash(script),
        "runtime_dir": "runtime",
        "runtime_sha256": inventory,
        "runtime_bundle_sha256": hash(inventory.to_string()),
        "execution_mode": "full",
        "generated_tokens": 0,
        "callbacks_enabled": false,
        "llama_revision": "fixture"
    });
    if prepared {
        m["prepared_capability"] = json!(CAPABILITY)
    }
    let manifest = root.join("build.json");
    fs::write(&manifest, m.to_string()).unwrap();
    let config = NativeConfig {
        manifest,
        model,
        log: root.join("fixture.log"),
        model_sha256: Some(hash(GLIMMER)),
        ..Default::default()
    };
    (dir, config)
}
const DIAG: Options = Options {
    diagnostics: true,
    probe: false,
};

fn question() -> Value {
    json!({"type": "choice", "criteria": {"z": "One", "a": "Two"}})
}

fn request(id: &str) -> Value {
    json!({"state": "note", "questions": {(id):question()}})
}
#[tokio::test]
async fn prepared_cold_warm_reverse_and_eviction() {
    let (_dir, c) = fixture(true);
    let e = Engine::start(c.clone()).await.unwrap();
    assert_eq!(e.prepared_capability(), Some(CAPABILITY));
    let h = e.prepare("a", question()).unwrap();
    let other = e.prepare("b", question()).unwrap();
    let reversed = e
        .prepare(
            "a",
            json!({"type": "choice", "criteria": {"a": "Two", "z": "One"}}),
        )
        .unwrap();
    let mut changed = question();
    changed["criteria"]["z"] = json!("Changed");
    let edited = e.prepare("a", changed).unwrap();
    assert_ne!(h.identity(), edited.identity());
    assert_ne!(h.identity(), other.identity());
    assert_ne!(h.identity(), reversed.identity());
    let mut cold = vec![];
    for state in ["α", "β", "α"] {
        let result = e
            .decide_prepared(&h, "q", json!(state), DIAG)
            .await
            .unwrap();
        let d = &result["diagnostics"]["q"];
        assert_eq!(d["cache_cleared"], cold.is_empty());
        assert_eq!(d["prompt_version"], unridden::PREPARED_VERSION);
        assert_eq!(result["usage"]["output_tokens"], 0);
        cold.push((d["prompt_sha256"].clone(), d["raw_label_logits"].clone()));
    }
    assert_eq!(cold[0], cold[2]);
    assert_ne!(cold[0].0, cold[1].0);
    for handle in [&other, &reversed, &edited, &h] {
        let out = e
            .decide_prepared(handle, "q", json!("β"), DIAG)
            .await
            .unwrap();
        let d = &out["diagnostics"]["q"];
        assert_eq!(d["reused_tokens"], 0);
        assert_eq!(
            cold[1].0 == d["prompt_sha256"],
            handle.identity() != reversed.identity() && handle.identity() != edited.identity()
        );
    }
    for (i, state) in ["β", "α"].iter().enumerate() {
        let result = e
            .decide_prepared(&h, "changed-id", json!(state), DIAG)
            .await
            .unwrap();
        let d = &result["diagnostics"]["changed-id"];
        assert_eq!(d["raw_label_logits"], cold[1 - i].1);
        assert_eq!(d["prompt_sha256"], cold[1 - i].0);
    }
    let normal = e.decide(request("q"), DIAG).await.unwrap();
    assert_eq!(normal["diagnostics"]["q"]["reused_tokens"], 0);
    let out = e.decide_prepared(&h, "q", json!("α"), DIAG).await.unwrap();
    assert_eq!(out["diagnostics"]["q"]["reused_tokens"], 0);
    e.invalidate(&h).await.unwrap();
    assert_eq!(
        e.decide_prepared(&h, "q", json!("α"), DIAG)
            .await
            .unwrap_err()
            .status,
        409
    );
    e.close().await;
    let e = Engine::start(c).await.unwrap();
    assert_eq!(
        e.decide_prepared(&other, "q", json!("α"), DIAG)
            .await
            .unwrap_err()
            .status,
        409
    );
}
#[tokio::test]
async fn fails_closed_on_ambiguous_stream_and_generation() {
    for fault in [
        "corrupt", "mixed", "wrong", "leak", "overflow", "junk", "crash", "hang",
    ] {
        let (_dir, mut c) = fixture(true);
        c.max_response_bytes = 3000;
        c.request_timeout = Duration::from_millis(300);
        let e = Engine::start(c).await.unwrap();
        let err = e.decide(request(fault), DIAG).await.unwrap_err();
        assert_eq!(
            err.status,
            if fault == "hang" { 408 } else { 500 },
            "{fault}"
        );
        assert_eq!(e.health().unwrap_err().status, 529);
        assert_eq!(e.prepared_capability(), None);
    }
}
#[tokio::test]
async fn cancellation_and_admission() {
    let (_dir, c) = fixture(false);
    let e = Arc::new(Engine::start(c).await.unwrap());
    let mut future = Box::pin(e.decide(request("hang"), DIAG));
    tokio::select! {_= &mut future=>panic!(),_=tokio::time::sleep(Duration::from_millis(20))=>{}}
    assert_eq!(e.decide(request("q"), DIAG).await.unwrap_err().status, 429);
    drop(future);
    assert_eq!(e.health().unwrap_err().status, 529);
}
#[tokio::test]
async fn pins_fallback_and_recoverable_errors() {
    let (dir, c) = fixture(false);
    let e = Engine::start(c.clone()).await.unwrap();
    assert_eq!(e.prepared_capability(), None);
    assert!(e.prepare("a", question()).is_err());
    assert_eq!(
        e.decide(request("budget"), DIAG).await.unwrap_err().code,
        "budget_error"
    );
    let result = e.decide(request("q"), Options::default()).await.unwrap();
    assert!(result.get("diagnostics").is_none());
    assert_eq!(
        result["answers"]["q"]["probabilities"]
            .as_object()
            .unwrap()
            .keys()
            .collect::<Vec<_>>(),
        vec!["z", "a"]
    );
    e.close().await;
    let table = dir.path().join("table");
    fs::write(&table, "{}").unwrap();
    assert!(
        Engine::start(NativeConfig {
            calibration_table: Some(table.clone()),
            ..c.clone()
        })
        .await
        .is_err()
    );
    fs::write(
        &table,
        json!({
            "model_sha256": hash(GLIMMER),
            "runtime_sha256": e.profile()["runtime_sha256"],
            "prompt_version": unridden::PREPARED_VERSION
        })
        .to_string(),
    )
    .unwrap();
    assert!(
        Engine::start(NativeConfig {
            calibration_table: Some(table),
            ..c.clone()
        })
        .await
        .is_err()
    );
    fs::write(dir.path().join("runtime/lib"), "different").unwrap();
    assert!(Engine::start(c).await.is_err());
}

#[tokio::test]
async fn reject_wrong_provenance_and_cross_rubric_replies() {
    let (dir, mut cfg) = fixture(true);
    let e = Engine::start(cfg.clone()).await.unwrap();
    let h = e.prepare("owner", question()).unwrap();
    for mark in [
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|thought>",
        "<thought|>",
    ] {
        let mut q = question();
        q["criteria"]["z"] = json!({"nested": [mark]});
        assert!(e.prepare("owner", q).is_err());
        assert_eq!(
            e.decide_prepared(&h, "id", json!([mark]), DIAG)
                .await
                .unwrap_err()
                .code,
            "unsupported_content"
        );
    }
    assert_eq!(
        e.decide_prepared(&h, "wrong-rubric", json!("state"), DIAG)
            .await
            .unwrap_err()
            .status,
        500
    );
    assert_eq!(e.prepared_capability(), None);
    let path = dir.path().join("calibration.json");
    let binding = json!({
        "model_sha256": hash(GLIMMER),
        "runtime_sha256": e.profile()["runtime_sha256"],
        "prompt_version": unridden::PROMPT_VERSION
    });
    cfg.calibration_table = Some(path.clone());
    for dimension in ["model_sha256", "runtime_sha256", "prompt_version"] {
        let mut bad = binding.clone();
        bad[dimension] = json!(hash("different"));
        fs::write(&path, bad.to_string()).unwrap();
        assert!(Engine::start(cfg.clone()).await.is_err());
    }
    fs::write(&path, binding.to_string()).unwrap();
    let calibrated = Engine::start(cfg.clone()).await.unwrap();
    assert_eq!(calibrated.prepared_capability(), None);
    assert!(calibrated.prepare("owner", question()).is_err());
    let fallback = calibrated.decide(request("q"), DIAG).await.unwrap();
    assert_eq!(
        fallback["diagnostics"]["q"]["prompt_version"],
        unridden::PROMPT_VERSION
    );
    assert!(fallback["diagnostics"]["q"]["calibration"].is_object());
    calibrated.close().await;
    cfg.model_sha256 = Some(hash("wrong pin"));
    assert!(Engine::start(cfg).await.is_err());
}

#[tokio::test]
async fn unprepared_fallback_requires_no_model_side_reuse() {
    let (dir, c) = fixture(true);
    for config in [
        NativeConfig {
            share_prefix: false,
            ..c.clone()
        },
        NativeConfig {
            batched: true,
            ..c.clone()
        },
        {
            let model = dir.path().join("other");
            fs::write(&model, unridden::GEMMA).unwrap();
            NativeConfig {
                model,
                model_sha256: Some(hash(unridden::GEMMA)),
                ..c
            }
        },
    ] {
        let e = Engine::start(config).await.unwrap();
        assert_eq!(e.prepared_capability(), None);
        assert!(e.prepare("owner", question()).is_err());
        for _ in 0..2 {
            let v = e.decide(request("id"), DIAG).await.unwrap();
            let d = &v["diagnostics"]["id"];
            assert_eq!(d["prompt_version"], unridden::PROMPT_VERSION);
            assert_eq!(d["reused_tokens"], 0);
            assert_eq!(v["usage"]["output_tokens"], 0);
        }
        e.close().await;
    }
}
