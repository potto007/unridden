use serde::Deserialize;
use serde_json::{Value, json};
use std::{io, path::PathBuf};
use unridden::{Engine, NativeConfig, Options};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    manifest: PathBuf,
    model: PathBuf,
    model_sha256: String,
    requests: Vec<Value>,
    question: Value,
    states: Vec<Value>,
}
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input: Input = serde_json::from_reader(io::stdin().lock())?;
    let engine = Engine::start(NativeConfig {
        manifest: input.manifest,
        model: input.model,
        model_sha256: Some(input.model_sha256),
        gpu: std::env::args().nth(1).as_deref() == Some("--allow-gpu"),
        ..Default::default()
    })
    .await?;
    let options = Options {
        diagnostics: true,
        probe: false,
    };
    let mut ordinary = vec![];
    for request in input.requests {
        ordinary.push(engine.decide(request, options).await?);
    }
    let mut cold = vec![];
    let mut warm = vec![];
    for state in &input.states {
        let h = engine.prepare("parity", input.question.clone())?;
        cold.push(
            engine
                .decide_prepared(&h, "topic", state.clone(), options)
                .await?,
        );
        engine.invalidate(&h).await?;
    }
    let h = engine.prepare("parity", input.question)?;
    for state in input.states.iter().chain(input.states.iter().rev()) {
        warm.push(
            engine
                .decide_prepared(&h, "topic", state.clone(), options)
                .await?,
        );
    }
    engine.invalidate(&h).await?;
    engine.close().await;
    println!(
        "{}",
        json!({"ordinary": ordinary, "cold": cold, "warm": warm})
    );
    Ok(())
}
