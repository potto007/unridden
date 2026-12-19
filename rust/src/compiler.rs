use crate::error::*;
use serde_json::{Map, Value, json};

pub const PROMPT_VERSION: &str = "unridden-gemma-choice-v1";
pub const PREPARED_VERSION: &str = "unridden-rubric-first-v1";
const SYSTEM: &str = "Use the supplied state to answer one finite decision question. Select exactly one listed label. Do not explain or produce other text.";
const REPLY: &str = "\n\nReply with one option label only.";
pub const ANSWER: &str = "Answer:\n";

pub(crate) fn fields<'a>(
    value: &'a Value,
    allowed: &str,
    path: &str,
) -> Result<&'a Map<String, Value>> {
    let m = value.as_object().ok_or_else(|| invalid(path))?;
    if let Some(k) = m
        .keys()
        .find(|&k| !allowed.split_ascii_whitespace().any(|a| a == k))
    {
        return Err(invalid(format!("{path}.{k}")));
    }
    Ok(m)
}

fn canonical(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut keys = m.keys().collect::<Vec<_>>();
            keys.sort_unstable();
            format!(
                "{{{}}}",
                keys.into_iter()
                    .map(|k| format!("{}:{}", json!(k), canonical(&m[k])))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(canonical).collect::<Vec<_>>().join(",")
        ),
        Value::Number(n) if n.is_f64() => {
            let s = format!("{:?}", n.as_f64().unwrap());
            if let Some((a, b)) = s.split_once('e') {
                format!("{a}e{:+03}", b.parse::<i32>().unwrap())
            } else {
                s
            }
        }
        _ => v.to_string(),
    }
}

pub(crate) fn clean(s: &str) -> Result<()> {
    if [
        "<|turn>",
        "<turn|>",
        "<|channel>",
        "<channel|>",
        "<|thought>",
        "<thought|>",
    ]
    .iter()
    .any(|mark| s.contains(mark))
    {
        Err(control())
    } else {
        Ok(())
    }
}

pub(crate) fn render(v: &Value, path: &str, nullable: bool) -> Result<String> {
    let s = match v {
        Value::String(s) => s.clone(),
        Value::Object(_) | Value::Array(_) => canonical(v),
        Value::Null if nullable => String::new(),
        _ => return Err(invalid(format!("{path}.str"))),
    };
    clean(&s)?;
    Ok(s)
}

#[derive(Clone)]
pub(crate) struct Question {
    pub id: String,
    pub kind: &'static str,
    pub keys: Vec<String>,
    pub entries: Vec<Value>,
    pub labels: Vec<Value>,
    pub block: String,
    pub instructions: String,
}

impl Question {
    pub fn parse(id: &str, q: &Value, labels: &[Value], path: &str) -> Result<Self> {
        let (kind, heading) = match q["type"].as_str() {
            Some("choice") => ("choice", "Choose the single best option for the state."),
            Some("score") => ("score", "Choose one ordered level, from lowest to highest."),
            Some("noul") => (
                "noul",
                "Decide whether the stated condition is true or false.",
            ),
            _ => return Err(invalid(path)),
        };
        let path = format!("{path}.{kind}");
        fields(q, "type instructions criteria", &path)?;
        let instructions = render(&q["instructions"], &format!("{path}.instructions"), true)?;
        let c = &q["criteria"];
        let cp = format!("{path}.criteria");
        let (keys, entries): (Vec<String>, Vec<Value>) = match kind {
            "choice" => {
                let m = c
                    .as_object()
                    .filter(|m| (2..=255).contains(&m.len()) && !m.contains_key(""))
                    .ok_or_else(|| invalid(&cp))?;
                (m.keys().cloned().collect(), m.values().cloned().collect())
            }
            "score" => {
                let a = c
                    .as_array()
                    .filter(|a| (2..=10).contains(&a.len()))
                    .ok_or_else(|| invalid(&cp))?;
                ((0..a.len()).map(|i| i.to_string()).collect(), a.clone())
            }
            _ => {
                if !c.is_null() {
                    fields(c, "true false", &cp)?;
                }
                if q["instructions"].is_null() && c["true"].is_null() && c["false"].is_null() {
                    return Err(invalid(path));
                }
                (
                    vec!["true".into(), "false".into()],
                    vec![c["true"].clone(), c["false"].clone()],
                )
            }
        };
        let chosen = labels.get(..keys.len()).ok_or_else(budget)?.to_vec();
        let mut block = format!("QUESTION:\n{heading}");
        if !instructions.is_empty() {
            block.push_str(&format!("\n\nINSTRUCTIONS:\n{instructions}"))
        }
        block.push_str("\n\nOPTIONS:");
        for ((key, value), label) in keys.iter().zip(&entries).zip(&chosen) {
            clean(key)?;
            let text = render(value, &format!("{cp}.{key}"), kind != "score")?;
            block.push_str(&format!(
                "\n{}: {key}",
                label.as_str().ok_or_else(internal)?
            ));
            if !text.is_empty() {
                block.push_str(" - ");
                block.push_str(&text)
            }
        }
        Ok(Self {
            id: id.to_owned(),
            kind,
            keys,
            entries,
            labels: chosen,
            block,
            instructions,
        })
    }

    pub fn reversed(&self) -> Result<Self> {
        let mut c = self.entries.clone();
        c.reverse();
        let criteria = if self.kind == "choice" {
            Value::Object(self.keys.iter().rev().cloned().zip(c).collect())
        } else {
            Value::Array(c)
        };
        let q = Self::parse(
            &self.id,
            &json!({"type": self.kind, "instructions": self.instructions, "criteria": criteria}),
            &self.labels,
            "probe",
        )?;
        check(
            self.entries.iter().rev().eq(&q.entries)
                && (self.kind == "score" || self.keys.iter().rev().eq(&q.keys)),
        )?;
        Ok(q)
    }

    pub fn full_block(&self) -> String {
        format!("{}{REPLY}", self.block)
    }

    pub fn rubric(&self) -> String {
        format!("{SYSTEM}\n\n{}\n\nSTATE:", self.block)
    }

    pub fn payload(&self, state: &str, share: bool, rubric: Option<&str>) -> Value {
        let (content, bytes, version) = if let Some(h) = rubric {
            (format!("{h}\n{state}{REPLY}"), h.len(), PREPARED_VERSION)
        } else {
            let prefix = format!("{SYSTEM}\n\nSTATE:\n{state}\n\n");
            let n = if share {
                prefix.len() + "QUESTION:\n".len()
            } else {
                0
            };
            (prefix + &self.full_block(), n, PROMPT_VERSION)
        };
        json!({
            "id": self.id,
            "messages": [{
                "role": "user",
                "content": content
            }],
            "answer_prefix": ANSWER,
            "labels": self.labels,
            "prompt_version": version,
            "shared_prefix_bytes": bytes
        })
    }
}

pub(crate) fn questions(v: &Value, labels: &[Value], limit: usize) -> Result<Vec<Question>> {
    let m = v
        .as_object()
        .filter(|m| (1..=32).contains(&m.len()) && !m.contains_key(""))
        .ok_or_else(|| invalid("body.questions"))?;
    if m.len() > limit {
        return Err(budget());
    }
    m.iter()
        .map(|(id, q)| Question::parse(id, q, labels, &format!("body.questions.{id}")))
        .collect()
}

pub(crate) fn decision(
    request: &Value,
    labels: &[Value],
    limit: usize,
) -> Result<(String, Vec<Question>)> {
    fields(request, "model state questions", "body")?;
    if request.get("model").is_some_and(|v| !v.is_string()) {
        return Err(invalid("body.model"));
    }
    let state = render(
        request.get("state").ok_or_else(|| invalid("body.state"))?,
        "body.state",
        false,
    )?;
    Ok((state, questions(&request["questions"], labels, limit)?))
}
