use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};

fn tensor(v: &Value, tag: Option<&str>) -> Result<u64> {
    strict(
        v,
        if tag.is_some() {
            "dtype byte_order shape base64 representation"
        } else {
            "dtype byte_order shape base64"
        },
    )?;
    check(
        v["dtype"] == "f32"
            && v["byte_order"] == "little"
            && tag.is_none_or(|t| v["representation"] == t),
    )?;
    let dims = v["shape"].as_array().ok_or_else(internal)?;
    let rows = match dims.len() {
        1 => 1,
        2 if tag.is_some() => count(&dims[0])?,
        _ => return Err(internal()),
    };
    let width = count(dims.last().unwrap())?;
    let size = rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(internal)?;
    let bytes = STANDARD
        .decode(v["base64"].as_str().ok_or_else(internal)?)
        .map_err(|_| internal())?;
    check((1..=64).contains(&rows) && width > 0 && size == bytes.len() as u64)?;
    let mut nonzero = false;
    for chunk in bytes.chunks_exact(4) {
        let x = f32::from_le_bytes(chunk.try_into().unwrap());
        check(x.is_finite())?;
        nonzero |= x != 0.;
    }
    check(tag.is_some() || nonzero)?;
    Ok(rows)
}

fn top(v: &Value, max: u64) -> Result<()> {
    for x in v
        .as_array()
        .filter(|a| a.len() <= max as usize)
        .ok_or_else(internal)?
    {
        strict(x, "token_id logit")?;
        check(x["token_id"].is_u64() && x["logit"].is_number())?;
    }
    Ok(())
}

pub(super) fn readout(v: &Value, labels: &Value, p: &Value) -> Result<()> {
    strict(
        v,
        "label_logits label_token_ids allowed_label_mass full_vocabulary_argmax top_logits",
    )?;
    let n = labels.as_array().ok_or_else(internal)?.len();
    let logits = v["label_logits"].as_array().ok_or_else(internal)?;
    check(
        logits.len() == n
            && logits.iter().all(Value::is_number)
            && number(&v["allowed_label_mass"])? <= 1.
            && v["label_token_ids"] == json!(&p["label_token_ids"].as_array().unwrap()[..n]),
    )?;
    top(&json!([v["full_vocabulary_argmax"]]), 1)?;
    if let Some(t) = v.get("top_logits") {
        top(t, 64)?;
    }
    Ok(())
}

impl Snapshots {
    fn representation(&self, kind: &str) -> &str {
        match kind {
            "last_normalized" => "post_final_norm_head_input",
            "h18" => "raw_residual_after_block_18",
            _ if self.split() => "raw_residual_after_block_30",
            _ => "raw_residual_after_final_block",
        }
    }

    pub(super) fn readout_options(&self, r: &Value) -> Result<(Value, bool)> {
        model(r)?;
        let depth = range(
            &r["readout"]["completed_blocks"],
            1,
            256,
            "body.readout.completed_blocks",
        )?;
        if depth != self.depth {
            return Err(capability(format!(
                "no registered early head for a {depth} readout"
            )));
        }
        let save = r.get("save_result_snapshot").map_or(Ok(false), |v| {
            v.as_bool()
                .ok_or_else(|| invalid("body.save_result_snapshot"))
        })?;
        let mut steering = r["steering"].clone();
        if !steering.is_null() {
            fields(&steering, "alpha scope vector", "body.steering")?;
            if !steering["alpha"].is_number() {
                return Err(invalid("body.steering.alpha"));
            }
            if steering.get("scope").is_none() {
                steering["scope"] = json!("all")
            }
            if !matches!(steering["scope"].as_str(), Some("all" | "last")) {
                return Err(invalid("body.steering.scope"));
            }
            let v = &mut steering["vector"];
            if !v.is_object() {
                return Err(invalid("body.steering.vector"));
            }
            if v.get("byte_order").is_none() {
                v["byte_order"] = json!("little")
            }
            tensor(v, None).map_err(|_| invalid("body.steering.vector"))?;
            if !self.split() || self.p["steering_mode"] != true {
                return Err(capability(
                    "H18 steering needs a split-profile worker with steering mode",
                ));
            }
            if v["shape"][0] != self.p["n_embd"] {
                return Err(budget());
            }
        }
        Ok((steering, save))
    }

    pub(super) async fn export(
        &self,
        s: &mut Session,
        id: &str,
        k: &str,
        begin: u64,
        end: u64,
    ) -> Result<Value> {
        if begin >= end || end - begin > 64 {
            return Err(budget());
        }
        let slot = match k {
            "last_normalized" => k,
            "h18" | "h30" if self.split() => k,
            "final" if !self.split() => "h30",
            _ => return Err(budget()),
        };
        s.store.restore(&mut s.w, id).await?;
        let r = call(
            &mut s.w,
            json!({
                "type": "vectors",
                "snapshot_id": id,
                "which": slot,
                "row_begin": begin,
                "row_end": end
            }),
            "vectors",
        )
        .await?;
        strict(
            &r,
            "type id snapshot_id which rows row_begin row_end tensor",
        )?;
        check(
            r["snapshot_id"] == id
                && r["which"] == slot
                && r["row_begin"] == begin
                && r["row_end"] == end
                && count(&r["rows"])? >= end
                && tensor(&r["tensor"], Some(self.representation(k)))? == end - begin,
        )?;
        Ok(r["tensor"].clone())
    }

    pub(super) async fn prompt(&self, s: &mut Session, r: &Value, ride: bool) -> Result<Value> {
        let prompt = required(&r["prompt"], "body.prompt")?;
        clean(prompt)?;
        if ride {
            return self.generate(s, r, prompt).await;
        }
        fields(
            r,
            "model snapshot prompt readout save_result_snapshot steering",
            "body",
        )?;
        let readout = &r["readout"];
        fields(
            readout,
            "completed_blocks export top_logits",
            "body.readout",
        )?;
        let (steering, save) = self.readout_options(r)?;
        let exports = readout.get("export").cloned().unwrap_or_else(|| json!([]));
        let exports = exports
            .as_array()
            .ok_or_else(|| invalid("body.readout.export"))?;
        if exports.iter().enumerate().any(|(i, k)| {
            !matches!(
                k.as_str(),
                Some("last_residual" | "last_normalized" | "top_logits")
            ) || exports[..i].contains(k)
        }) {
            return Err(invalid("body.readout.export"));
        }
        let n = readout
            .get("top_logits")
            .map_or(Ok(0), |v| range(v, 0, 64, "body.readout.top_logits"))?;
        if (n != 0) != exports.contains(&json!("top_logits")) {
            return Err(invalid("body.readout"));
        }
        let (parent, _, ms) = self.plan(s, r).await?;
        let messages = parent.branch(&format!("PROMPT:\n{prompt}"))?;
        let save = save.then(new_id);
        let v = call(
            &mut s.w,
            json!({
                "type": "state_eval",
                "snapshot_id": parent.snapshot_id,
                "messages": messages,
                "answer_prefix": "",
                "export": exports,
                "top_logits": n,
                "save_as": save,
                "steering": steering
            }),
            "state",
        )
        .await?;
        strict(
            &v,
            "type id parent suffix_tokens prompt_sha256 prompt_tokens block_tokens restore restored_bytes restore_ms inference_ms timing_ms vectors top_logits child generated_tokens",
        )?;
        validate_branch(&v, &parent, save.as_deref())?;
        blocks(&v["block_tokens"])?;
        count(&v["restored_bytes"])?;
        for k in ["restore_ms", "inference_ms", "timing_ms"] {
            number(&v[k])?;
        }
        check(
            is_hash(&v["prompt_sha256"])
                && parent.tokens.checked_add(count(&v["suffix_tokens"])?)
                    == Some(count(&v["prompt_tokens"])?),
        )?;
        top(&v["top_logits"], n)?;
        for (key, t) in v["vectors"].as_object().ok_or_else(internal)? {
            check(key != "top_logits" && exports.contains(&json!(key)))?;
            tensor(t, Some(self.representation(key)))?;
        }
        let mut out = json!({
            "model": GEMMA,
            "suffix_tokens": v["suffix_tokens"],
            "block_tokens": v["block_tokens"],
            "reused_prefix_tokens": parent.tokens,
            "restored_bytes": v["restored_bytes"],
            "timing": {
                "restore_ms": v["restore_ms"],
                "promotion_ms": ms,
                "inference_ms": v["inference_ms"]
            },
            "vectors": v["vectors"],
            "top_logits": v["top_logits"],
            "usage": {
                "input_tokens": v["suffix_tokens"],
                "output_tokens": 0
            }
        });
        if let Some(id) = save {
            let child = self.child(&parent, &v["child"], &id, messages, "")?;
            s.store.register(&mut s.w, vec![child]).await?;
            out["child"] = json!(id);
        }
        Ok(out)
    }

    async fn generate(&self, s: &mut Session, r: &Value, prompt: &str) -> Result<Value> {
        fields(r, "model snapshot prompt max_tokens top_logits", "body")?;
        model(r)?;
        let max = range(&r["max_tokens"], 1, 1024, "body.max_tokens")?;
        let n = r
            .get("top_logits")
            .map_or(Ok(0), |v| range(v, 0, 64, "body.top_logits"))?;
        if self.p["rider_mode"] != true {
            return Err(capability("the snapshot worker has no rider mode"));
        }
        let (parent, _, ms) = self.plan(s, r).await?;
        let messages = parent.branch(&format!("PROMPT:\n{prompt}"))?;
        let v = call(
            &mut s.w,
            json!({
                "type": "ride",
                "mode": "snapshot",
                "snapshot_id": parent.snapshot_id,
                "messages": messages,
                "answer_prefix": "",
                "max_tokens": max,
                "top_logits": n
            }),
            "ride_result",
        )
        .await?;
        strict(
            &v,
            "type id mode execution_mode text token_ids stop_reason prompt_sha256 prompt_tokens reused_tokens prefilled_tokens generated_tokens block_tokens restore restored_bytes timing_ms decode_tokens_per_second steps",
        )?;
        let ids = v["token_ids"].as_array().ok_or_else(internal)?;
        let steps = v["steps"].as_array().ok_or_else(internal)?;
        let suffix = count(&v["prefilled_tokens"])?;
        check(
            v["mode"] == "snapshot"
                && v["execution_mode"] == self.mode()
                && v["text"].is_string()
                && matches!(v["stop_reason"].as_str(), Some("eog" | "max_tokens"))
                && v["reused_tokens"] == parent.tokens
                && v["generated_tokens"] == ids.len()
                && ids.len() <= max as usize
                && ids.iter().all(Value::is_u64)
                && is_hash(&v["prompt_sha256"])
                && suffix > 0
                && parent.tokens.checked_add(suffix) == Some(count(&v["prompt_tokens"])?)
                && matches!(v["restore"].as_str(), Some("host" | "resident"))
                && (v["restore"] != "resident" || v["restored_bytes"] == 0)
                && (steps.is_empty() || steps.len() == ids.len() || steps.len() == ids.len() + 1),
        )?;
        count(&v["restored_bytes"])?;
        blocks(&v["block_tokens"])?;
        number(&v["decode_tokens_per_second"])?;
        for step in steps {
            strict(step, "token_id top_logits")?;
            count(&step["token_id"])?;
            top(&step["top_logits"], n)?;
        }
        let t = &v["timing_ms"];
        timings(t, "restore time_to_first_token decode total")?;
        Ok(json!({
            "model": GEMMA,
            "text": v["text"],
            "token_ids": ids,
            "stop_reason": v["stop_reason"],
            "suffix_tokens": suffix,
            "block_tokens": v["block_tokens"],
            "reused_prefix_tokens": parent.tokens,
            "restored_bytes": v["restored_bytes"],
            "timing": {
                "restore_ms": t["restore"],
                "promotion_ms": ms,
                "time_to_first_token_ms": t["time_to_first_token"],
                "decode_ms": t["decode"]
            },
            "decode_tokens_per_second": v["decode_tokens_per_second"],
            "steps": steps,
            "usage": {
                "input_tokens": suffix,
                "output_tokens": ids.len()
            }
        }))
    }
}
