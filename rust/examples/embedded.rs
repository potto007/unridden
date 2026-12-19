use serde_json::json;
use unridden::{Engine, NativeConfig, Options};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let engine = Engine::start(NativeConfig {
        manifest: args.next().ok_or("missing manifest")?.into(),
        model: args.next().ok_or("missing model")?.into(),
        ..Default::default()
    })
    .await?;
    let question = json!({
        "type": "choice",
        "instructions": "Which topic best fits?",
        "criteria": {
            "garden": "Plants",
            "food": "Cooking"
        }
    });
    let handle = engine
        .prepared_capability()
        .map(|_| engine.prepare("example", question.clone()))
        .transpose()?;
    for state in ["Potting a fern", "Making soup"] {
        let options = Options {
            diagnostics: true,
            probe: false,
        };
        let result = match &handle {
            Some(h) => {
                engine
                    .decide_prepared(h, "topic", json!(state), options)
                    .await?
            }
            None => {
                engine
                    .decide(
                        json!({"state": state, "questions": {"topic": question}}),
                        options,
                    )
                    .await?
            }
        };
        println!("{result}");
    }
    if let Some(h) = handle {
        engine.invalidate(&h).await?;
    }
    engine.close().await;
    Ok(())
}
