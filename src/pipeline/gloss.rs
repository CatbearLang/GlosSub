//! On-demand contextual word/phrase gloss generator (Spec §3.5).
//!
//! Invoked only when the learner clicks a word or aligned color group in the video player
//! (zero upfront translation latency) and designed to be cached permanently in SQLite `gloss_cache`.

use crate::error::{GlossubError, Result};
use crate::models::{Cue, GlossExplanation, ShowBible};
use crate::pipeline::prompts::{build_gloss_user_payload, gloss_schema, gloss_system_prompt};
use crate::providers::{LlmProvider, LlmUsage, StructuredRequest, complete_typed};
use crate::romanize::{available as romaji_available, to_reading};

/// Parameters for generating an on-demand contextual gloss.
#[derive(Debug, Clone)]
pub struct GlossParams<'a> {
    pub cue: &'a Cue,
    pub surface: &'a str,
    pub token_indices: Option<&'a [usize]>,
    pub source_lang: &'a str,
    pub target_lang: &'a str,
    pub title: &'a str,
    pub bible: Option<&'a ShowBible>,
    pub before: Option<&'a Cue>,
    pub after: Option<&'a Cue>,
    pub model: Option<String>,
    pub effort: Option<String>,
}

/// Calls the configured [`LlmProvider`] to explain a clicked expression in context.
///
/// Validates and normalizes the returned [`GlossExplanation`] (filling in fallback phonetic
/// reading for CJK scripts if the model leaves `reading` empty).
pub async fn generate_gloss(
    provider: &dyn LlmProvider,
    params: &GlossParams<'_>,
) -> Result<(GlossExplanation, LlmUsage, String)> {
    let surface = params.surface.trim();
    if surface.is_empty() {
        return Err(GlossubError::BadRequest(
            "clicked gloss surface cannot be empty".to_string(),
        ));
    }

    let req = StructuredRequest {
        system: gloss_system_prompt(
            params.source_lang,
            params.target_lang,
            params.bible,
            params.title,
        ),
        user: build_gloss_user_payload(
            params.cue,
            surface,
            params.token_indices,
            params.before,
            params.after,
        ),
        schema: gloss_schema(),
        schema_name: "gloss_explanation".to_string(),
        model: params.model.clone(),
        effort: params.effort.clone(),
        max_tokens: Some(800),
        timeout_secs: Some(60),
    };

    let (mut gloss, usage, model_used) = complete_typed::<GlossExplanation>(provider, &req).await?;

    if gloss.surface.trim().is_empty() {
        gloss.surface = surface.to_string();
    }
    if gloss.lemma.trim().is_empty() {
        gloss.lemma = gloss.surface.clone();
    }
    if gloss.reading.trim().is_empty() && romaji_available(params.source_lang) {
        let fallback = to_reading(&gloss.surface, params.source_lang, false);
        if !fallback.is_empty() && fallback != gloss.surface {
            gloss.reading = fallback;
        }
    }

    Ok((gloss, usage, model_used))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{DetectedCli, ProviderKind};
    use crate::providers::RawJsonResponse;
    use serde_json::json;

    struct MockGlossProvider;

    #[async_trait::async_trait]
    impl LlmProvider for MockGlossProvider {
        fn id(&self) -> &str {
            "mock-gloss"
        }
        fn kind(&self) -> ProviderKind {
            ProviderKind::OpenAiApi
        }
        fn default_model(&self) -> &str {
            "mock-gloss-1"
        }
        fn recommended_concurrency(&self) -> usize {
            2
        }
        async fn check_health(&self) -> DetectedCli {
            DetectedCli {
                id: "mock-gloss".into(),
                name: "Mock Gloss".into(),
                installed: true,
                authenticated: true,
                binary_path: None,
                detail: None,
                models: vec!["mock-gloss-1".into()],
            }
        }
        async fn complete_json_value(&self, req: &StructuredRequest) -> Result<RawJsonResponse> {
            assert_eq!(req.schema_name, "gloss_explanation");
            assert!(req.user.contains("デコボコ板"));
            let val = json!({
                "surface": "デコボコ板",
                "lemma": "デコボコ板",
                "reading": "",
                "pos": "noun",
                "contextual_meaning": "bumpy tactile paving tile",
                "literal_meaning": "uneven board",
                "register": "neutral",
                "grammar_note": "Onomatopoeia デコボコ (bumpy/uneven) modifying 板 (board/plate).",
                "example_src": "道がデコボコしている。",
                "example_tgt": "The road is bumpy."
            });
            Ok(RawJsonResponse {
                raw_text: val.to_string(),
                value: val,
                usage: LlmUsage {
                    input_tokens: 120,
                    output_tokens: 65,
                    thinking_tokens: 0,
                    cache_read_tokens: 0,
                    total_tokens: 185,
                },
                model_used: "mock-gloss-1".into(),
                model_verified: true,
            })
        }
    }

    #[tokio::test]
    async fn generate_gloss_returns_explanation_and_populates_fallback_reading() {
        let cue = Cue {
            id: 0,
            start: 2.91,
            end: 9.45,
            text: "地面に並んだデコボコ板の意味知っていますか".into(),
            translation: "Do you know what these bumpy paving tiles on the ground are for?".into(),
            reading: Some("Jimen ni naranda dekoboko ita no imi shitte imasu ka".into()),
            reading_spans: vec![],
            words: vec![],
            lexical_tokens: vec!["デコボコ板".into()],
            groups: vec![],
            alignment_coverage: None,
            note: None,
            speaker: None,
            sentence_id: None,
            flags: vec![],
        };
        let provider = MockGlossProvider;
        let (gloss, usage, model) = generate_gloss(
            &provider,
            &GlossParams {
                cue: &cue,
                surface: "デコボコ板",
                token_indices: Some(&[0]),
                source_lang: "ja",
                target_lang: "en",
                title: "Sample JP",
                bible: None,
                before: None,
                after: None,
                model: None,
                effort: None,
            },
        )
        .await
        .expect("gloss should succeed");

        assert_eq!(gloss.surface, "デコボコ板");
        assert_eq!(gloss.contextual_meaning, "bumpy tactile paving tile");
        assert_eq!(usage.total_tokens, 185);
        assert_eq!(model, "mock-gloss-1");
        #[cfg(feature = "japanese-dict")]
        assert!(
            !gloss.reading.is_empty(),
            "fallback Japanese reading should be populated when model omits it"
        );
    }
}
