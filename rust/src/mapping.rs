use crate::{
    compiler::*,
    error::*,
    native::{is_hash, strict},
};
use serde::Deserialize;
use serde_json::{Value, json};

pub(crate) fn alphabet(p: &Value) -> Result<&[Value]> {
    let labels = p["labels"].as_array().ok_or_else(internal)?;
    let ids = p["label_token_ids"].as_array().ok_or_else(internal)?;
    check(
        (2..=26).contains(&labels.len())
            && labels.len() == ids.len()
            && labels.iter().enumerate().all(|(i, v)| {
                v == &(char::from(b'A' + i as u8)).to_string()
                    && ids[i].is_u64()
                    && !ids[..i].contains(&ids[i])
            }),
    )?;
    Ok(labels)
}

pub(crate) fn margin(p: &[f64]) -> f64 {
    let mut sorted = p.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    sorted[0] - sorted[1]
}

pub(crate) fn entropy(p: &[f64]) -> f64 {
    (-p.iter()
        .filter(|x| **x > 0.)
        .map(|x| x * x.ln())
        .sum::<f64>()
        / (p.len() as f64).ln())
    .clamp(0., 1.)
}

pub(crate) fn best(p: &[f64]) -> usize {
    (1..p.len()).fold(0, |i, j| if p[j] > p[i] { j } else { i })
}

pub(crate) fn softmax(logits: &[f64], temp: f64) -> Vec<f64> {
    let max = logits[best(logits)] / temp;
    let mut probs: Vec<_> = logits.iter().map(|x| (x / temp - max).exp()).collect();
    let sum: f64 = probs.iter().sum();
    for p in &mut probs {
        *p /= sum
    }
    probs
}

pub(crate) fn keyed(keys: &[String], p: &[f64]) -> Value {
    Value::Object(
        keys.iter()
            .cloned()
            .zip(p.iter().map(|x| json!(x)))
            .collect(),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Raw {
    pub id: String,
    pub label_logits: Vec<f64>,
    pub label_token_ids: Vec<u32>,
    pub allowed_label_mass: f64,
    pub full_vocabulary_argmax: Value,
    pub prompt_sha256: String,
    pub prompt_tokens: u64,
    pub processed_tokens: u64,
    pub reused_tokens: u64,
    pub cache_cleared: bool,
    pub evaluation_mode: String,
    pub batch_sequences: usize,
    pub timing_ms: f64,
}

impl Raw {
    pub fn answer(&self, q: &Question, profile: &Value) -> Result<Value> {
        let n = q.keys.len();
        let arg = &self.full_vocabulary_argmax;
        strict(arg, "token_id logit")?;
        check(
            self.id == q.id
                && self.label_logits.len() == n
                && self.label_token_ids.len() == n
                && self
                    .label_token_ids
                    .iter()
                    .enumerate()
                    .all(|(i, t)| profile["label_token_ids"][i] == *t)
                && (0.0..=1.0).contains(&self.allowed_label_mass)
                && arg["token_id"].is_u64()
                && arg["logit"].is_number()
                && is_hash(&json!(self.prompt_sha256))
                && self.processed_tokens > 0
                && self.processed_tokens.checked_add(self.reused_tokens)
                    == Some(self.prompt_tokens)
                && self.cache_cleared == (self.reused_tokens == 0)
                && self.timing_ms >= 0.
                && margin(&self.label_logits).is_finite(),
        )?;
        let p = softmax(&self.label_logits, 1.);
        let i = best(&p);
        Ok(match q.kind {
            "choice" => {
                json!({
                    "type": "choice",
                    "choice": q.keys[i],
                    "probabilities": keyed(&q.keys, &p),
                    "confidence": p[i]
                })
            }
            "score" => {
                let legend = Value::Object(q.keys.iter().cloned().zip(q.entries.clone()).collect());
                let score: f64 = p.iter().enumerate().map(|(i, x)| i as f64 * x).sum();
                json!({
                    "type": "score",
                    "score": score,
                    "legend": legend,
                    "probabilities": keyed(&q.keys, &p),
                    "confidence": p[i]
                })
            }
            _ => json!({"type": "noul", "noul": p[0]}),
        })
    }

    pub fn diagnostics(&self, q: &Question, profile: &Value, version: &str) -> Value {
        let p = softmax(&self.label_logits, 1.);
        let tokens = Value::Object(
            q.labels
                .iter()
                .zip(&self.label_token_ids)
                .map(|(l, t)| (l.as_str().unwrap().to_owned(), json!(t)))
                .collect(),
        );
        json!({
            "raw_label_logits": self.label_logits,
            "logit_margin": margin(&self.label_logits),
            "probability_margin": margin(&p),
            "normalized_entropy": entropy(&p),
            "token_mapping": tokens,
            "coverage": self.allowed_label_mass,
            "full_vocabulary_argmax": self.full_vocabulary_argmax,
            "conditional_score_semantics": "softmax_over_allowed_single_token_labels_v1",
            "confidence_formula": "max_probability_v1",
            "prompt_sha256": self.prompt_sha256,
            "prompt_version": version,
            "cache_cleared": self.cache_cleared,
            "prompt_tokens": self.prompt_tokens,
            "processed_tokens": self.processed_tokens,
            "reused_tokens": self.reused_tokens,
            "evaluation_mode": self.evaluation_mode,
            "batch_sequences": self.batch_sequences,
            "timing_ms": self.timing_ms,
            "model_sha256": profile["model_sha256"],
            "runtime_sha256": profile["runtime_sha256"],
            "execution_mode": "full",
            "generated_tokens": 0,
            "callbacks_enabled": false
        })
    }
}
