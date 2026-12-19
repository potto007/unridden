use crate::{
    NativeConfig,
    compiler::*,
    error::*,
    mapping::*,
    native::{read, strict},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const FORMULA: &str = "temperature_scaled_max_probability_v1";

#[derive(Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Gate {
    high_margin_threshold: f64,
    low_margin_threshold: f64,
    min_coverage: f64,
    max_tvd_threshold: f64,
    post_probe_margin_threshold: f64,
    probe_before_escalate_on_low_margin: bool,
}

impl Default for Gate {
    fn default() -> Self {
        Self {
            high_margin_threshold: 0.6,
            low_margin_threshold: 0.2,
            min_coverage: 0.1,
            max_tvd_threshold: 0.25,
            post_probe_margin_threshold: 0.35,
            probe_before_escalate_on_low_margin: false,
        }
    }
}
pub(crate) struct Calibration {
    table: Value,
    gate: Gate,
    binding: Value,
}

fn temp(v: &Value) -> bool {
    v.as_f64().is_some_and(|x| (0.5..=5.).contains(&x))
}

fn kind(k: &str) -> bool {
    matches!(k, "choice" | "score" | "noul")
}

impl Calibration {
    pub fn load(c: &NativeConfig) -> Result<Option<Self>> {
        let Some(path) = &c.calibration_table else {
            if c.gate_config.is_some() {
                return Err(config("gate config needs calibration"));
            }
            return Ok(None);
        };
        let bad = || config("invalid calibration table or gate config");
        let gate: Gate = match &c.gate_config {
            Some(p) => serde_json::from_value(read(p)?).map_err(|_| bad())?,
            None => Gate::default(),
        };
        if gate.low_margin_threshold > gate.high_margin_threshold
            || [
                gate.high_margin_threshold,
                gate.low_margin_threshold,
                gate.min_coverage,
                gate.max_tvd_threshold,
                gate.post_probe_margin_threshold,
            ]
            .iter()
            .any(|v| !(0.0..=1.).contains(v))
        {
            return Err(bad());
        }
        let mut table = read(path)?;
        strict(&table,"status model_sha256 runtime_sha256 prompt_version min_bucket_samples default_temperature buckets type_fallbacks warnings").map_err(|_|bad())?;
        let defaults = json!({
            "status": "fitted_requires_held_out_validation",
            "default_temperature": 1.0,
            "min_bucket_samples": 10,
            "buckets": {
            },
            "type_fallbacks": {
            },
            "warnings": []
        });
        for (key, value) in defaults.as_object().unwrap() {
            if table.get(key).is_none() {
                table[key] = value.clone();
            }
        }
        let buckets = table["buckets"].as_object().ok_or_else(bad)?;
        let warnings = table["warnings"].as_array().ok_or_else(bad)?;
        if !matches!(
            table["status"].as_str(),
            Some("fitted_requires_held_out_validation" | "validated_on_held_out")
        ) || !temp(&table["default_temperature"])
            || table["min_bucket_samples"].as_u64().unwrap_or(0) == 0
            || warnings.iter().any(|w| !w.is_string())
            || table["type_fallbacks"]
                .as_object()
                .ok_or_else(bad)?
                .iter()
                .any(|(k, v)| !kind(k) || !temp(v))
        {
            return Err(bad());
        }
        for (key, b) in buckets {
            strict(b,"question_type option_count sample_count raw_temperature temperature clamped warning raw_nll calibrated_nll").map_err(|_|bad())?;
            let k = b["question_type"].as_str().ok_or_else(bad)?;
            let n = b["option_count"].as_u64().ok_or_else(bad)?;
            if !kind(k)
                || !(2..=255).contains(&n)
                || *key != format!("{k}:{n}")
                || !temp(&b["temperature"])
                || !b["clamped"].is_boolean()
                || b["sample_count"].as_u64().unwrap_or(0) == 0
                || b["raw_temperature"].as_f64().unwrap_or(0.) <= 0.
                || b["raw_nll"].as_f64().unwrap_or(-1.) < 0.
                || b["calibrated_nll"].as_f64().unwrap_or(-1.) < 0.
                || !(b["warning"].is_null() || b["warning"].is_string())
            {
                return Err(bad());
            }
        }
        let binding = json!({
            "status": table["status"],
            "path": path,
            "buckets": buckets.len(),
            "model_sha256": table["model_sha256"],
            "runtime_sha256": table["runtime_sha256"],
            "prompt_version": table["prompt_version"],
            "gate": gate,
            "warnings": warnings.len()
        });
        Ok(Some(Self {
            table,
            gate,
            binding,
        }))
    }

    pub fn bind(&self, p: &Value) -> Result<()> {
        if self.table["model_sha256"] != p["model_sha256"]
            || self.table["runtime_sha256"] != p["runtime_sha256"]
            || self.table["prompt_version"] != PROMPT_VERSION
        {
            return Err(config("calibration provenance mismatch"));
        }
        Ok(())
    }

    pub fn binding(&self) -> &Value {
        &self.binding
    }

    pub fn annotate(&self, q: &Question, row: &Raw, d: &mut Value) -> Result<bool> {
        let key = format!("{}:{}", q.kind, q.keys.len());
        let (t, source) = if let Some(b) = self.table["buckets"].get(&key) {
            (&b["temperature"], "bucket")
        } else if let Some(t) = self.table["type_fallbacks"].get(q.kind) {
            (t, "type_fallback")
        } else {
            (&self.table["default_temperature"], "default")
        };
        let t = t.as_f64().ok_or_else(internal)?;
        let p = softmax(&row.label_logits, t);
        let m = margin(&p);
        let scaled = margin(&row.label_logits) / t;
        check(scaled.is_finite() && p.iter().all(|x| x.is_finite()))?;
        d["calibration"] = json!({
            "confidence_formula": FORMULA,
            "table_status": self.table["status"],
            "bucket": key,
            "temperature": t,
            "temperature_source": source,
            "calibrated_probabilities": keyed(&q.keys, &p),
            "calibrated_confidence": p[best(&p)],
            "calibrated_probability_margin": m,
            "scaled_logit_margin": scaled,
            "calibrated_normalized_entropy": entropy(&p)
        });
        let gate = &self.gate;
        let (action, reason) = if row.allowed_label_mass < gate.min_coverage {
            ("escalate", "low_coverage")
        } else if m >= gate.high_margin_threshold {
            ("accept_primary", "high_calibrated_margin")
        } else if q.kind == "noul"
            || m < gate.low_margin_threshold && !gate.probe_before_escalate_on_low_margin
        {
            ("escalate", "low_calibrated_margin")
        } else {
            ("run_permutation_probe", "borderline_margin")
        };
        d["gate"] = json!({"action": action, "reason": reason});
        Ok(action == "run_permutation_probe")
    }

    pub fn probe(
        &self,
        q: &Question,
        primary: &Raw,
        rev: &Question,
        row: &Raw,
        d: &mut Value,
    ) -> Result<()> {
        let p = softmax(&primary.label_logits, 1.);
        let mut r = softmax(&row.label_logits, 1.);
        let winner = best(&r);
        check(
            q.entries.iter().rev().eq(&rev.entries)
                && (q.kind == "score" || q.keys.iter().rev().eq(&rev.keys)),
        )?;
        if q.kind == "choice" || q.entries != rev.entries {
            r.reverse()
        }
        let perm = if q.kind == "choice" {
            &rev.keys[winner]
        } else {
            &q.keys[best(&r)]
        };
        let flipped = *perm != q.keys[best(&p)];
        let delta: Vec<_> = p.iter().zip(&r).map(|(a, b)| (a - b).abs()).collect();
        let mean: Vec<_> = p.iter().zip(&r).map(|(a, b)| (a + b) * 0.5).collect();
        let tvd = (delta.iter().sum::<f64>() * 0.5).min(1.);
        let m = margin(&mean);
        let (action, reason) = if flipped {
            ("escalate", "permutation_flip")
        } else if tvd > self.gate.max_tvd_threshold {
            ("escalate", "permutation_tvd")
        } else if m < self.gate.post_probe_margin_threshold {
            ("escalate", "low_post_probe_margin")
        } else {
            ("accept_primary", "permutation_stable")
        };
        d["gate"] = json!({
            "action": action,
            "reason": reason,
            "probe": {
                "flipped": flipped,
                "permuted_top1": perm,
                "max_probability_delta": delta[best(&delta)],
                "total_variation_distance": tvd,
                "post_probe_margin": m,
                "post_probe_entropy": entropy(&mean),
                "realigned_probabilities": keyed(&q.keys, &r),
                "prompt_sha256": row.prompt_sha256,
                "processed_tokens": row.processed_tokens,
                "generated_tokens": 0
            }
        });
        Ok(())
    }
}
