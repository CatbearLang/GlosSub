//! JSON extraction, schema normalization (OpenAI strict & Gemini REST), ANSI cleanup, and secret redaction.

use serde_json::{Map, Value};
use std::sync::OnceLock;

/// Strips ANSI escape sequences and resolves terminal `\r` spinner overwrites line-by-line.
pub fn strip_ansi_and_cr(input: &str) -> String {
    static ANSI_RE: OnceLock<regex::Regex> = OnceLock::new();
    let re = ANSI_RE.get_or_init(|| {
        regex::Regex::new(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
            .expect("valid ANSI regex")
    });
    let no_ansi = re.replace_all(input, "");
    no_ansi
        .lines()
        .map(|line| {
            if line.contains('\r') {
                line.rsplit('\r')
                    .find(|seg| !seg.trim().is_empty())
                    .unwrap_or("")
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Safely truncates a UTF-8 string to at most `max_chars` scalar values.
pub fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut iter = s.char_indices();
    if let Some((idx, _)) = iter.nth(max_chars) {
        let mut out = s[..idx].to_string();
        out.push_str("...[truncated]");
        out
    } else {
        s.to_string()
    }
}

/// Redacts explicit secret values and common API-key/token patterns so secrets never leak in logs or errors.
pub fn redact_secrets(text: &str, explicit_secrets: &[&str]) -> String {
    let mut out = text.to_string();
    for secret in explicit_secrets {
        let trimmed = secret.trim();
        if trimmed.len() >= 6 {
            out = out.replace(trimmed, "[REDACTED]");
        }
    }

    static SECRET_PATTERNS: OnceLock<Vec<(regex::Regex, &'static str)>> = OnceLock::new();
    let patterns = SECRET_PATTERNS.get_or_init(|| {
        vec![
            (
                regex::Regex::new(r"(?i)(authorization\s*:\s*bearer\s+)[^\s,;]+")
                    .expect("valid bearer regex"),
                "${1}[REDACTED]",
            ),
            (
                regex::Regex::new(r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]{12,}")
                    .expect("valid bearer token regex"),
                "${1}[REDACTED]",
            ),
            (
                regex::Regex::new(
                    r"(?i)((?:x-api-key|x-goog-api-key|api[_-]?key)\s*[:=]\s*)[^\s,&;]+",
                )
                .expect("valid api-key header regex"),
                "${1}[REDACTED]",
            ),
            (
                regex::Regex::new(r"(?i)([?&]key=)[^&\s]+").expect("valid query key regex"),
                "${1}[REDACTED]",
            ),
            (
                regex::Regex::new(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{12,}\b")
                    .expect("valid sk token regex"),
                "[REDACTED]",
            ),
            (
                regex::Regex::new(r"\bAIza[0-9A-Za-z_\-]{20,}\b").expect("valid google key regex"),
                "[REDACTED]",
            ),
        ]
    });

    for (re, replacement) in patterns {
        out = re.replace_all(&out, *replacement).into_owned();
    }
    out
}

/// Sanitizes a schema or tool name to `[A-Za-z0-9_-]{1,64}` required by OpenAI & Anthropic APIs.
pub fn sanitize_schema_name(name: &str) -> String {
    let mut cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    if cleaned.is_empty() {
        cleaned = "structured_output".to_string();
    }
    cleaned
}

/// Extracts and parses a JSON object or array from raw LLM text.
///
/// Handles:
/// 1. Direct valid JSON (with optional UTF-8 BOM / whitespace).
/// 2. Markdown code fences (`` ```json ... ``` `` or `` ``` ... ``` ``).
/// 3. Prose surrounding an outermost balanced `{...}` or `[...]` block, safely ignoring
///    braces/brackets inside quoted strings and escape sequences.
/// 4. Trailing commas before `}` or `]` outside string literals.
pub fn extract_json_value(raw: &str) -> std::result::Result<Value, String> {
    let cleaned = raw.trim().trim_start_matches('\u{feff}').trim();
    if cleaned.is_empty() {
        return Err("empty response text; expected JSON".to_string());
    }

    // 1. Fast path: raw string is already valid JSON.
    if let Ok(v) = try_parse_json_lenient(cleaned)
        && (v.is_object() || v.is_array())
    {
        return Ok(v);
    }

    // 2. Try fenced markdown blocks (preferring ```json blocks first).
    let fenced_blocks = extract_fenced_blocks(cleaned);
    for block in &fenced_blocks {
        let b = block.trim();
        if let Ok(v) = try_parse_json_lenient(b)
            && (v.is_object() || v.is_array())
        {
            return Ok(v);
        }
        if let Some(v) = scan_balanced_json(b) {
            return Ok(v);
        }
    }

    // 3. Scan for outermost balanced `{...}` or `[...]` in the full string.
    if let Some(v) = scan_balanced_json(cleaned) {
        return Ok(v);
    }

    // 4. Last chance: valid JSON primitive if any (unlikely for structured outputs, but safe).
    if let Ok(v) = serde_json::from_str::<Value>(cleaned) {
        return Ok(v);
    }

    Err(format!(
        "could not locate valid JSON object or array in response: {}",
        truncate_chars(cleaned, 240)
    ))
}

fn try_parse_json_lenient(s: &str) -> std::result::Result<Value, serde_json::Error> {
    match serde_json::from_str::<Value>(s) {
        Ok(v) => Ok(v),
        Err(first_err) => {
            let no_trailing = strip_trailing_commas(s);
            if no_trailing != s {
                serde_json::from_str::<Value>(&no_trailing).or(Err(first_err))
            } else {
                Err(first_err)
            }
        }
    }
}

/// Extracts contents of markdown triple-backtick code fences, returning `json`-tagged blocks first.
fn extract_fenced_blocks(input: &str) -> Vec<String> {
    let mut json_tagged = Vec::new();
    let mut other = Vec::new();

    let mut rest = input;
    while let Some(open_pos) = rest.find("```") {
        let after_ticks = &rest[open_pos + 3..];
        let Some(nl_pos) = after_ticks.find('\n') else {
            break;
        };
        let lang = after_ticks[..nl_pos].trim().to_ascii_lowercase();
        let body_start = &after_ticks[nl_pos + 1..];
        if let Some(close_pos) = body_start.find("```") {
            let block = body_start[..close_pos].trim().to_string();
            if !block.is_empty() {
                if lang == "json" || lang == "jsonc" {
                    json_tagged.push(block);
                } else {
                    other.push(block);
                }
            }
            rest = &body_start[close_pos + 3..];
        } else {
            // Unclosed fence — still try remaining body as candidate.
            let block = body_start.trim().to_string();
            if !block.is_empty() {
                if lang == "json" || lang == "jsonc" {
                    json_tagged.push(block);
                } else {
                    other.push(block);
                }
            }
            break;
        }
    }

    json_tagged.extend(other);
    json_tagged
}

/// Scans `input` for balanced `{...}` or `[...]` spans, ignoring characters inside JSON strings.
fn scan_balanced_json(input: &str) -> Option<Value> {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut i = 0;

    while i < chars.len() {
        let (start_byte, open_ch) = chars[i];
        if open_ch != '{' && open_ch != '[' {
            i += 1;
            continue;
        }

        let mut stack: Vec<char> = vec![open_ch];
        let mut in_string = false;
        let mut escaped = false;
        let mut j = i + 1;
        let mut end_byte: Option<usize> = None;

        while j < chars.len() {
            let (byte_idx, ch) = chars[j];
            if in_string {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
            } else {
                match ch {
                    '"' => in_string = true,
                    '{' | '[' => stack.push(ch),
                    '}' => {
                        if stack.last() == Some(&'{') {
                            stack.pop();
                            if stack.is_empty() {
                                end_byte = Some(byte_idx + ch.len_utf8());
                                break;
                            }
                        } else {
                            // Mismatched delimiter; abandon this start position.
                            break;
                        }
                    }
                    ']' => {
                        if stack.last() == Some(&'[') {
                            stack.pop();
                            if stack.is_empty() {
                                end_byte = Some(byte_idx + ch.len_utf8());
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            j += 1;
        }

        if let Some(end) = end_byte {
            let candidate = &input[start_byte..end];
            if let Ok(val) = try_parse_json_lenient(candidate) {
                return Some(val);
            }
        }
        i += 1;
    }

    None
}

/// Removes trailing commas directly preceding `}` or `]` outside quoted string literals.
fn strip_trailing_commas(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }

        if ch == '"' {
            in_string = true;
            out.push(ch);
            i += 1;
            continue;
        }

        if ch == ',' {
            let mut k = i + 1;
            while k < chars.len() && chars[k].is_whitespace() {
                k += 1;
            }
            if k < chars.len() && (chars[k] == '}' || chars[k] == ']') {
                // Skip this trailing comma.
                i += 1;
                continue;
            }
        }

        out.push(ch);
        i += 1;
    }
    out
}

/// Normalizes a JSON Schema for OpenAI Strict Structured Outputs (`strict: true` and `codex --output-schema`).
///
/// Guarantees:
/// - Every object schema sets `"additionalProperties": false`.
/// - Every object schema's `"required"` includes all keys in `"properties"`.
/// - Properties that were previously optional are made nullable so models can output `null`.
/// - Strips top-level `$schema` / `$id` metadata that strict endpoints reject.
pub fn normalize_openai_strict_schema(schema: &Value) -> Value {
    let mut out = normalize_openai_node(schema, true);
    if let Some(obj) = out.as_object_mut() {
        obj.remove("$schema");
        obj.remove("$id");
    }
    out
}

fn normalize_openai_node(node: &Value, is_root: bool) -> Value {
    let Some(map) = node.as_object() else {
        return node.clone();
    };

    // Pure or annotated `$ref` nodes must not keep sibling keywords in OpenAI strict mode.
    if let Some(ref_val) = map.get("$ref") {
        let mut ref_only = Map::new();
        ref_only.insert("$ref".to_string(), ref_val.clone());
        return Value::Object(ref_only);
    }

    let mut out = Map::new();
    for (k, v) in map {
        if is_root && (k == "$schema" || k == "$id") {
            continue;
        }
        match k.as_str() {
            "properties" => {
                // Handled below together with `required`.
                continue;
            }
            "required" => {
                // Rebuilt below when `properties` is present; preserved otherwise.
                if !map.contains_key("properties") {
                    out.insert(k.clone(), v.clone());
                }
            }
            "items" => {
                out.insert(k.clone(), normalize_openai_node(v, false));
            }
            "prefixItems" | "anyOf" | "allOf" => {
                if let Some(arr) = v.as_array() {
                    let norm: Vec<Value> = arr
                        .iter()
                        .map(|item| normalize_openai_node(item, false))
                        .collect();
                    out.insert(k.clone(), Value::Array(norm));
                } else {
                    out.insert(k.clone(), v.clone());
                }
            }
            "oneOf" => {
                // OpenAI strict mode supports `anyOf` rather than `oneOf`.
                if let Some(arr) = v.as_array() {
                    let norm: Vec<Value> = arr
                        .iter()
                        .map(|item| normalize_openai_node(item, false))
                        .collect();
                    out.insert("anyOf".to_string(), Value::Array(norm));
                } else {
                    out.insert("anyOf".to_string(), v.clone());
                }
            }
            "$defs" | "definitions" => {
                if let Some(defs) = v.as_object() {
                    let mut norm_defs = Map::new();
                    for (dk, dv) in defs {
                        norm_defs.insert(dk.clone(), normalize_openai_node(dv, false));
                    }
                    out.insert(k.clone(), Value::Object(norm_defs));
                } else {
                    out.insert(k.clone(), v.clone());
                }
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }

    let is_object_schema = is_type_object(map) || map.contains_key("properties");
    if is_object_schema {
        out.insert("additionalProperties".to_string(), Value::Bool(false));

        let orig_required: std::collections::HashSet<&str> = map
            .get("required")
            .and_then(|r| r.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_str()).collect())
            .unwrap_or_default();

        if let Some(props) = map.get("properties").and_then(|p| p.as_object()) {
            let mut norm_props = Map::new();
            let mut all_required = Vec::with_capacity(props.len());
            for (pk, pv) in props {
                let mut norm_prop = normalize_openai_node(pv, false);
                if !orig_required.contains(pk.as_str()) {
                    norm_prop = make_schema_nullable(norm_prop);
                }
                norm_props.insert(pk.clone(), norm_prop);
                all_required.push(Value::String(pk.clone()));
            }
            out.insert("properties".to_string(), Value::Object(norm_props));
            out.insert("required".to_string(), Value::Array(all_required));
        } else if !out.contains_key("required") {
            out.insert("properties".to_string(), Value::Object(Map::new()));
            out.insert("required".to_string(), Value::Array(Vec::new()));
        }
    }

    Value::Object(out)
}

fn is_type_object(map: &Map<String, Value>) -> bool {
    match map.get("type") {
        Some(Value::String(t)) => t == "object",
        Some(Value::Array(arr)) => arr.iter().any(|v| v.as_str() == Some("object")),
        _ => false,
    }
}

fn make_schema_nullable(mut schema: Value) -> Value {
    let Some(obj) = schema.as_object_mut() else {
        return schema;
    };

    // If an `enum` is present without `null`, wrap in `anyOf` so `null` satisfies the schema cleanly.
    if let Some(Value::Array(enum_vals)) = obj.get("enum")
        && !enum_vals.iter().any(Value::is_null)
    {
        return serde_json::json!({
            "anyOf": [schema, { "type": "null" }]
        });
    }

    // Already nullable via `type: [..., "null"]`.
    if let Some(t) = obj.get_mut("type") {
        match t {
            Value::String(s) => {
                if s != "null" {
                    let prev = s.clone();
                    *t = Value::Array(vec![Value::String(prev), Value::String("null".to_string())]);
                }
                return schema;
            }
            Value::Array(arr) => {
                if !arr.iter().any(|v| v.as_str() == Some("null")) {
                    arr.push(Value::String("null".to_string()));
                }
                return schema;
            }
            _ => {}
        }
    }

    // Already nullable via `anyOf` containing `{"type": "null"}`.
    if let Some(Value::Array(any_of)) = obj.get_mut("anyOf") {
        let has_null = any_of
            .iter()
            .any(|v| v.get("type").and_then(|t| t.as_str()) == Some("null"));
        if !has_null {
            any_of.push(serde_json::json!({ "type": "null" }));
        }
        return schema;
    }

    // Wrap `$ref` or untyped schema in `anyOf`.
    serde_json::json!({
        "anyOf": [schema, { "type": "null" }]
    })
}

/// Normalizes a JSON Schema for Gemini REST `generationConfig.responseSchema` (OpenAPI 3.0 subset).
///
/// Handles:
/// - Inlining local `#/$defs/...` and `#/definitions/...` `$ref` references.
/// - Stripping unsupported keywords (`$schema`, `additionalProperties`, `$defs`, `default`, `title`, etc.).
/// - Converting `type: ["string", "null"]` and `anyOf: [T, {"type": "null"}]` into `nullable: true`.
/// - Converting `const` to single-value `enum`.
/// - Pruning `required` entries missing from `properties`.
pub fn normalize_gemini_schema(schema: &Value) -> Value {
    let defs = collect_defs(schema);
    normalize_gemini_node(schema, &defs, 0)
}

fn collect_defs(root: &Value) -> Map<String, Value> {
    let mut defs = Map::new();
    if let Some(obj) = root.as_object() {
        for key in ["$defs", "definitions"] {
            if let Some(d) = obj.get(key).and_then(|v| v.as_object()) {
                for (k, v) in d {
                    defs.insert(k.clone(), v.clone());
                }
            }
        }
    }
    defs
}

fn normalize_gemini_node(node: &Value, defs: &Map<String, Value>, depth: usize) -> Value {
    if depth > 24 {
        return serde_json::json!({ "type": "object" });
    }
    let Some(map) = node.as_object() else {
        return node.clone();
    };

    // Inline local `$ref` (`#/$defs/Foo` or `#/definitions/Foo`).
    if let Some(ref_str) = map.get("$ref").and_then(|v| v.as_str())
        && let Some(def_name) = ref_str
            .strip_prefix("#/$defs/")
            .or_else(|| ref_str.strip_prefix("#/definitions/"))
        && let Some(target) = defs.get(def_name)
    {
        let mut resolved = normalize_gemini_node(target, defs, depth + 1);
        if let (Some(res_obj), Some(desc)) = (resolved.as_object_mut(), map.get("description")) {
            res_obj
                .entry("description".to_string())
                .or_insert_with(|| desc.clone());
        }
        return resolved;
    }

    // Handle `anyOf` / `oneOf` nullable union like `[T, {"type": "null"}]`.
    for union_key in ["anyOf", "oneOf"] {
        if let Some(arr) = map.get(union_key).and_then(|v| v.as_array()) {
            let mut non_null = Vec::new();
            let mut saw_null = false;
            for branch in arr {
                if branch.get("type").and_then(|t| t.as_str()) == Some("null") {
                    saw_null = true;
                } else {
                    non_null.push(branch);
                }
            }
            if non_null.len() == 1 {
                let mut inner = normalize_gemini_node(non_null[0], defs, depth + 1);
                if let Some(inner_obj) = inner.as_object_mut() {
                    if saw_null {
                        inner_obj.insert("nullable".to_string(), Value::Bool(true));
                    }
                    if let Some(desc) = map.get("description") {
                        inner_obj
                            .entry("description".to_string())
                            .or_insert_with(|| desc.clone());
                    }
                }
                return inner;
            }
        }
    }

    const STRIP_KEYS: &[&str] = &[
        "$schema",
        "$id",
        "$comment",
        "$defs",
        "definitions",
        "$ref",
        "additionalProperties",
        "unevaluatedProperties",
        "patternProperties",
        "propertyNames",
        "title",
        "default",
        "examples",
        "minProperties",
        "maxProperties",
        "uniqueItems",
        "dependentRequired",
        "if",
        "then",
        "else",
        "not",
        "const",
    ];

    let mut out = Map::new();
    let mut nullable = map
        .get("nullable")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    // Convert `const` into `enum: [val]`.
    if let Some(const_val) = map.get("const") {
        if const_val.is_string() {
            out.insert("type".to_string(), Value::String("string".to_string()));
            out.insert("enum".to_string(), Value::Array(vec![const_val.clone()]));
        } else if const_val.is_number() {
            out.insert("type".to_string(), Value::String("number".to_string()));
        } else if const_val.is_boolean() {
            out.insert("type".to_string(), Value::String("boolean".to_string()));
        }
    }

    for (k, v) in map {
        if STRIP_KEYS.contains(&k.as_str()) {
            continue;
        }
        match k.as_str() {
            "type" => match v {
                Value::String(s) => {
                    if s == "null" {
                        nullable = true;
                    } else {
                        out.insert("type".to_string(), Value::String(s.clone()));
                    }
                }
                Value::Array(arr) => {
                    let mut chosen: Option<String> = None;
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            if s == "null" {
                                nullable = true;
                            } else if chosen.is_none() {
                                chosen = Some(s.to_string());
                            }
                        }
                    }
                    if let Some(t) = chosen {
                        out.insert("type".to_string(), Value::String(t));
                    }
                }
                _ => {}
            },
            "properties" => {
                if let Some(props) = v.as_object() {
                    let mut clean_props = Map::new();
                    for (pk, pv) in props {
                        clean_props.insert(pk.clone(), normalize_gemini_node(pv, defs, depth + 1));
                    }
                    if !clean_props.is_empty() {
                        out.insert("properties".to_string(), Value::Object(clean_props));
                    }
                }
            }
            "items" => {
                out.insert(
                    "items".to_string(),
                    normalize_gemini_node(v, defs, depth + 1),
                );
            }
            "anyOf" | "oneOf" | "allOf" => {
                if let Some(arr) = v.as_array() {
                    let clean: Vec<Value> = arr
                        .iter()
                        .map(|item| normalize_gemini_node(item, defs, depth + 1))
                        .collect();
                    out.insert(k.clone(), Value::Array(clean));
                }
            }
            "required" => {
                // Pruned below once `properties` is finalized.
                continue;
            }
            "nullable" => {
                // Inserted below if true.
                continue;
            }
            _ => {
                out.insert(k.clone(), v.clone());
            }
        }
    }

    if let Some(req_arr) = map.get("required").and_then(|v| v.as_array())
        && let Some(props) = out.get("properties").and_then(|v| v.as_object())
    {
        let filtered: Vec<Value> = req_arr
            .iter()
            .filter(|r| r.as_str().is_some_and(|name| props.contains_key(name)))
            .cloned()
            .collect();
        if !filtered.is_empty() {
            out.insert("required".to_string(), Value::Array(filtered));
        }
    }

    if nullable {
        out.insert("nullable".to_string(), Value::Bool(true));
    }

    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extract_json_handles_fences_prose_and_escapes() {
        let raw = r#"Sure! Here is the result:
```json
{
  "translation": "She said \"hello {world} [!]\"",
  "items": [1, 2, 3,]
}
```
Hope that helps!"#;
        let val = extract_json_value(raw).expect("extract json");
        assert_eq!(val["translation"], "She said \"hello {world} [!]\"");
        assert_eq!(val["items"], json!([1, 2, 3]));
    }

    #[test]
    fn extract_json_skips_invalid_brace_noise_before_real_json() {
        let raw = "Note: {not valid json} -> {\"ok\": true, \"nested\": {\"a\": \"}still string\"}} trailing text";
        let val = extract_json_value(raw).expect("extract json after noise");
        assert_eq!(val["ok"], true);
        assert_eq!(val["nested"]["a"], "}still string");
    }

    #[test]
    fn extract_json_handles_utf8_cjk_and_bom() {
        let raw = "\u{feff}出力:\n{\"text\":\"こんにちは世界\",\"note\":\"「テスト」\"}";
        let val = extract_json_value(raw).expect("extract utf8 json");
        assert_eq!(val["text"], "こんにちは世界");
        assert_eq!(val["note"], "「テスト」");
    }

    #[test]
    fn openai_strict_schema_enforces_required_and_additional_properties() {
        let schema = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "id": { "type": "integer" },
                "note": { "type": "string" },
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "src": { "type": "string" },
                            "hint": { "type": "string" }
                        },
                        "required": ["src"]
                    }
                }
            },
            "required": ["id", "items"]
        });

        let norm = normalize_openai_strict_schema(&schema);
        assert!(norm.get("$schema").is_none());
        assert_eq!(norm["additionalProperties"], false);
        let req: Vec<&str> = norm["required"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(req.contains(&"id"));
        assert!(req.contains(&"note"));
        assert!(req.contains(&"items"));
        // Optional field `note` became nullable.
        assert_eq!(
            norm["properties"]["note"]["type"],
            json!(["string", "null"])
        );
        // Nested item object also strict + optional `hint` nullable.
        let item_schema = &norm["properties"]["items"]["items"];
        assert_eq!(item_schema["additionalProperties"], false);
        assert_eq!(
            item_schema["properties"]["hint"]["type"],
            json!(["string", "null"])
        );
    }

    #[test]
    fn openai_strict_schema_handles_optional_enum_oneof_and_ref_siblings() {
        let schema = json!({
            "type": "object",
            "$defs": {
                "Note": {
                    "type": "object",
                    "properties": { "text": { "type": "string" } },
                    "required": ["text"]
                }
            },
            "properties": {
                "kind": { "type": "string", "enum": ["idiom", "grammar"] },
                "note": { "$ref": "#/$defs/Note", "description": "optional note" },
                "choice": {
                    "oneOf": [
                        { "type": "string" },
                        { "type": "integer" }
                    ]
                }
            },
            "required": ["choice"]
        });

        let norm = normalize_openai_strict_schema(&schema);
        // Optional enum becomes anyOf [enum_schema, null]
        assert_eq!(norm["properties"]["kind"]["anyOf"][1]["type"], "null");
        assert_eq!(
            norm["properties"]["kind"]["anyOf"][0]["enum"],
            json!(["idiom", "grammar"])
        );
        // $ref had description sibling stripped, and since optional, wrapped in anyOf with null.
        assert_eq!(
            norm["properties"]["note"],
            json!({ "anyOf": [{ "$ref": "#/$defs/Note" }, { "type": "null" }] })
        );
        // oneOf converted to anyOf
        assert!(norm["properties"]["choice"].get("oneOf").is_none());
        assert_eq!(
            norm["properties"]["choice"]["anyOf"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        // $defs object normalized too
        assert_eq!(norm["$defs"]["Note"]["additionalProperties"], false);
    }

    #[test]
    fn gemini_schema_strips_unsupported_keywords_and_inlines_refs() {
        let schema = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "ShowBible",
            "type": "object",
            "additionalProperties": false,
            "$defs": {
                "Term": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "src": { "type": "string" },
                        "note": { "type": ["string", "null"] }
                    },
                    "required": ["src"]
                }
            },
            "properties": {
                "tone": { "type": "string", "default": "casual" },
                "glossary": {
                    "type": "array",
                    "items": { "$ref": "#/$defs/Term" }
                },
                "maybe": {
                    "anyOf": [
                        { "type": "string" },
                        { "type": "null" }
                    ]
                }
            },
            "required": ["tone", "glossary", "ghost_key"]
        });

        let norm = normalize_gemini_schema(&schema);
        assert!(norm.get("$schema").is_none());
        assert!(norm.get("$defs").is_none());
        assert!(norm.get("additionalProperties").is_none());
        assert!(norm.get("title").is_none());
        assert!(norm["properties"]["tone"].get("default").is_none());
        assert_eq!(norm["properties"]["maybe"]["type"], "string");
        assert_eq!(norm["properties"]["maybe"]["nullable"], true);
        let item = &norm["properties"]["glossary"]["items"];
        assert!(item.get("$ref").is_none());
        assert!(item.get("additionalProperties").is_none());
        assert_eq!(item["properties"]["note"]["type"], "string");
        assert_eq!(item["properties"]["note"]["nullable"], true);
        // Unknown key pruned from required.
        assert_eq!(norm["required"], json!(["tone", "glossary"]));
    }

    #[test]
    fn strip_ansi_and_cr_cleans_spinner_output() {
        let raw = "\r⠋ Fetching available models...\r⠙ Fetching available models...\r\x1b[32mgemini-4-neon-low\x1b[0m   Gemini Neon (Low)\nclaude-sonnet-5-5-low   Claude";
        let cleaned = strip_ansi_and_cr(raw);
        assert!(cleaned.contains("gemini-4-neon-low   Gemini Neon (Low)"));
        assert!(!cleaned.contains("Fetching available models"));
        assert!(!cleaned.contains("\x1b"));
    }

    #[test]
    fn redact_secrets_hides_keys_and_headers() {
        let token = "x".repeat(24);
        let msg = format!("Authorization: Bearer {token} sk-{token} AIza{token} placeholder");
        let redacted = redact_secrets(&msg, &["placeholder"]);
        assert_eq!(
            redacted,
            "Authorization: Bearer [REDACTED] [REDACTED] [REDACTED] [REDACTED]"
        );
    }
}
