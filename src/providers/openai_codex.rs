use crate::auth::AuthService;
use crate::auth::openai_oauth::extract_account_id_from_jwt;
use crate::multimodal;
use crate::providers::ProviderRuntimeOptions;
use crate::providers::traits::{
    ChatMessage, ChatRequest as ProviderChatRequest, ChatResponse as ProviderChatResponse,
    Provider, ProviderCapabilities, TokenUsage, ToolCall as ProviderToolCall, ToolsPayload,
};
use crate::tools::ToolSpec;
use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::TcpStream;
use tokio::sync::Mutex;
use tokio_tungstenite::MaybeTlsStream;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message as WsMessage;

const DEFAULT_CODEX_RESPONSES_URL: &str = "https://chatgpt.com/backend-api/codex/responses";
const DEFAULT_CODEX_WS_URL: &str = "wss://api.openai.com/v1/responses";
const CODEX_RESPONSES_URL_ENV: &str = "ZEROCLAW_CODEX_RESPONSES_URL";
const CODEX_BASE_URL_ENV: &str = "ZEROCLAW_CODEX_BASE_URL";
const DEFAULT_CODEX_INSTRUCTIONS: &str =
    "You are ZeroClaw, a concise and helpful coding assistant.";
const DEFAULT_CODEX_REASONING_EFFORT: &str = "low";
const CODEX_WS_CONNECT_TIMEOUT_SECS: u64 = 8;
const CODEX_WS_RESPONSE_TIMEOUT_SECS: u64 = 12;
const CODEX_WS_PING_INTERVAL_SECS: u64 = 30;

type CodexWsStream = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct CodexWsSession {
    stream: CodexWsStream,
    last_activity: tokio::time::Instant,
}

pub struct OpenAiCodexProvider {
    auth: AuthService,
    auth_profile_override: Option<String>,
    responses_url: String,
    custom_endpoint: bool,
    gateway_api_key: Option<String>,
    reasoning_effort: Option<String>,
    client: Client,
    ws_session: Arc<Mutex<Option<CodexWsSession>>>,
}

#[derive(Debug, Serialize, Clone)]
struct ResponsesRequest {
    model: String,
    input: Vec<ResponsesInput>,
    instructions: String,
    store: bool,
    stream: bool,
    text: ResponsesTextOptions,
    reasoning: ResponsesReasoningOptions,
    include: Vec<String>,
    tool_choice: String,
    parallel_tool_calls: bool,
}

#[derive(Debug, Serialize, Clone)]
struct ResponsesInput {
    role: String,
    content: Vec<ResponsesInputContent>,
}

#[derive(Debug, Serialize, Clone)]
struct ResponsesInputContent {
    #[serde(rename = "type")]
    kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    image_url: Option<String>,
}

#[derive(Debug, Serialize, Clone)]
struct ResponsesTextOptions {
    verbosity: String,
}

#[derive(Debug, Serialize, Clone)]
struct ResponsesReasoningOptions {
    effort: String,
    summary: String,
}

#[derive(Debug, Deserialize)]
struct ResponsesResponse {
    #[serde(default)]
    output: Vec<ResponsesOutput>,
    #[serde(default)]
    output_text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ResponsesOutput {
    #[serde(default)]
    content: Vec<ResponsesContent>,
}

#[derive(Debug, Deserialize)]
struct ResponsesContent {
    #[serde(rename = "type")]
    kind: Option<String>,
    text: Option<String>,
}

impl OpenAiCodexProvider {
    pub fn new(
        options: &ProviderRuntimeOptions,
        gateway_api_key: Option<&str>,
    ) -> anyhow::Result<Self> {
        let state_dir = options
            .zeroclaw_dir
            .clone()
            .unwrap_or_else(default_zeroclaw_dir);
        let auth = AuthService::new(&state_dir, options.secrets_encrypt);
        let responses_url = resolve_responses_url(options)?;

        Ok(Self {
            auth,
            auth_profile_override: options.auth_profile_override.clone(),
            custom_endpoint: !is_default_responses_url(&responses_url),
            responses_url,
            gateway_api_key: gateway_api_key.map(ToString::to_string),
            reasoning_effort: options.reasoning_effort.clone(),
            client: Client::builder()
                .connect_timeout(std::time::Duration::from_secs(10))
                .read_timeout(std::time::Duration::from_secs(300))
                .build()
                .unwrap_or_else(|_| Client::new()),
            ws_session: Arc::new(Mutex::new(None)),
        })
    }
}

fn default_zeroclaw_dir() -> PathBuf {
    directories::UserDirs::new().map_or_else(
        || PathBuf::from(".zeroclaw"),
        |dirs| dirs.home_dir().join(".zeroclaw"),
    )
}

fn build_responses_url(base_or_endpoint: &str) -> anyhow::Result<String> {
    let candidate = base_or_endpoint.trim();
    if candidate.is_empty() {
        anyhow::bail!("OpenAI Codex endpoint override cannot be empty");
    }

    let mut parsed = reqwest::Url::parse(candidate)
        .map_err(|_| anyhow::anyhow!("OpenAI Codex endpoint override must be a valid URL"))?;

    match parsed.scheme() {
        "http" | "https" => {}
        _ => anyhow::bail!("OpenAI Codex endpoint override must use http:// or https://"),
    }

    let path = parsed.path().trim_end_matches('/');
    if !path.ends_with("/responses") {
        let with_suffix = if path.is_empty() || path == "/" {
            "/responses".to_string()
        } else {
            format!("{path}/responses")
        };
        parsed.set_path(&with_suffix);
    }

    parsed.set_query(None);
    parsed.set_fragment(None);

    Ok(parsed.to_string())
}

fn resolve_responses_url(options: &ProviderRuntimeOptions) -> anyhow::Result<String> {
    if let Some(endpoint) = std::env::var(CODEX_RESPONSES_URL_ENV)
        .ok()
        .and_then(|value| first_nonempty(Some(&value)))
    {
        return build_responses_url(&endpoint);
    }

    if let Some(base_url) = std::env::var(CODEX_BASE_URL_ENV)
        .ok()
        .and_then(|value| first_nonempty(Some(&value)))
    {
        return build_responses_url(&base_url);
    }

    if let Some(api_url) = options
        .provider_api_url
        .as_deref()
        .and_then(|value| first_nonempty(Some(value)))
    {
        return build_responses_url(&api_url);
    }

    Ok(DEFAULT_CODEX_RESPONSES_URL.to_string())
}

fn canonical_endpoint(url: &str) -> Option<(String, String, u16, String)> {
    let parsed = reqwest::Url::parse(url).ok()?;
    let host = parsed.host_str()?.to_ascii_lowercase();
    let port = parsed.port_or_known_default()?;
    let path = parsed.path().trim_end_matches('/').to_string();
    Some((parsed.scheme().to_ascii_lowercase(), host, port, path))
}

fn is_default_responses_url(url: &str) -> bool {
    canonical_endpoint(url) == canonical_endpoint(DEFAULT_CODEX_RESPONSES_URL)
}

fn first_nonempty(text: Option<&str>) -> Option<String> {
    text.and_then(|value| {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    })
}

fn resolve_instructions(system_prompt: Option<&str>) -> String {
    first_nonempty(system_prompt).unwrap_or_else(|| DEFAULT_CODEX_INSTRUCTIONS.to_string())
}

fn normalize_model_id(model: &str) -> &str {
    model.rsplit('/').next().unwrap_or(model)
}

fn convert_native_tools(tools: Option<&[ToolSpec]>) -> Option<Vec<Value>> {
    tools.map(|items| {
        items
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                })
            })
            .collect()
    })
}

fn build_responses_input(messages: &[ChatMessage]) -> (String, Vec<ResponsesInput>) {
    let mut system_parts: Vec<&str> = Vec::new();
    let mut input: Vec<ResponsesInput> = Vec::new();

    for msg in messages {
        match msg.role.as_str() {
            "system" => system_parts.push(&msg.content),
            "user" => {
                let (cleaned_text, image_refs) = multimodal::parse_image_markers(&msg.content);

                let mut content_items = Vec::new();

                // Add text if present
                if !cleaned_text.trim().is_empty() {
                    content_items.push(ResponsesInputContent {
                        kind: "input_text".to_string(),
                        text: Some(cleaned_text),
                        image_url: None,
                    });
                }

                // Add images
                for image_ref in image_refs {
                    content_items.push(ResponsesInputContent {
                        kind: "input_image".to_string(),
                        text: None,
                        image_url: Some(image_ref),
                    });
                }

                // If no content at all, add empty text
                if content_items.is_empty() {
                    content_items.push(ResponsesInputContent {
                        kind: "input_text".to_string(),
                        text: Some(String::new()),
                        image_url: None,
                    });
                }

                input.push(ResponsesInput {
                    role: "user".to_string(),
                    content: content_items,
                });
            }
            "assistant" => {
                input.push(ResponsesInput {
                    role: "assistant".to_string(),
                    content: vec![ResponsesInputContent {
                        kind: "output_text".to_string(),
                        text: Some(msg.content.clone()),
                        image_url: None,
                    }],
                });
            }
            _ => {}
        }
    }

    let instructions = if system_parts.is_empty() {
        DEFAULT_CODEX_INSTRUCTIONS.to_string()
    } else {
        system_parts.join("\n\n")
    };

    (instructions, input)
}

fn decode_reasoning_history_items(raw: &str) -> Vec<Value> {
    let parsed = match serde_json::from_str::<Value>(raw) {
        Ok(value) => value,
        Err(_) => return Vec::new(),
    };

    let items = if let Some(array) = parsed.as_array() {
        array.clone()
    } else if let Some(array) = parsed.get("reasoning_items").and_then(Value::as_array) {
        array.clone()
    } else {
        vec![parsed]
    };

    items
        .into_iter()
        .filter(|item| {
            item.get("type")
                .and_then(Value::as_str)
                .is_some_and(|kind| kind == "reasoning" || kind.starts_with("reasoning."))
        })
        .collect()
}

fn decode_reasoning_state(raw: &str) -> Option<Value> {
    serde_json::from_str::<Value>(raw).ok()
}

fn extract_reasoning_state_response_id(raw: &str) -> Option<String> {
    decode_reasoning_state(raw)?
        .get("response_id")
        .and_then(Value::as_str)
        .map(ToString::to_string)
}

fn encode_reasoning_state(response: &Value) -> Option<String> {
    let reasoning_items = response
        .get("output")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter(|item| {
                    item.get("type")
                        .and_then(Value::as_str)
                        .is_some_and(|kind| kind == "reasoning" || kind.starts_with("reasoning."))
                })
                .cloned()
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    let response_id = response
        .get("id")
        .and_then(Value::as_str)
        .map(ToString::to_string);

    if response_id.is_none() && reasoning_items.is_empty() {
        return None;
    }

    serde_json::to_string(&json!({
        "response_id": response_id,
        "reasoning_items": reasoning_items,
    }))
    .ok()
}

fn build_native_responses_input(messages: &[ChatMessage]) -> anyhow::Result<(String, Vec<Value>)> {
    let mut system_parts: Vec<&str> = Vec::new();
    let mut input: Vec<Value> = Vec::new();

    for msg in messages {
        match msg.role.as_str() {
            "system" => system_parts.push(&msg.content),
            "user" => {
                let (cleaned_text, image_refs) = multimodal::parse_image_markers(&msg.content);
                let mut content_items = Vec::new();

                if !cleaned_text.trim().is_empty() {
                    content_items.push(json!({
                        "type": "input_text",
                        "text": cleaned_text,
                    }));
                }

                for image_ref in image_refs {
                    content_items.push(json!({
                        "type": "input_image",
                        "image_url": image_ref,
                    }));
                }

                if content_items.is_empty() {
                    content_items.push(json!({
                        "type": "input_text",
                        "text": "",
                    }));
                }

                input.push(json!({
                    "type": "message",
                    "role": "user",
                    "content": content_items,
                }));
            }
            "assistant" => {
                if let Ok(value) = serde_json::from_str::<Value>(&msg.content) {
                    if let Some(text) = value.get("content").and_then(Value::as_str) {
                        if !text.trim().is_empty() {
                            input.push(json!({
                                "type": "message",
                                "role": "assistant",
                                "content": [{
                                    "type": "output_text",
                                    "text": text,
                                }],
                            }));
                        }
                    }

                    if let Some(reasoning_content) =
                        value.get("reasoning_content").and_then(Value::as_str)
                    {
                        input.extend(decode_reasoning_history_items(reasoning_content));
                    }

                    if let Some(tool_calls) = value.get("tool_calls").and_then(Value::as_array) {
                        for call in tool_calls {
                            let Some(call_id) = call.get("id").and_then(Value::as_str) else {
                                continue;
                            };
                            let Some(name) = call.get("name").and_then(Value::as_str) else {
                                continue;
                            };
                            let arguments = call
                                .get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or("{}");
                            input.push(json!({
                                "type": "function_call",
                                "call_id": call_id,
                                "name": name,
                                "arguments": arguments,
                            }));
                        }
                    }
                } else if !msg.content.trim().is_empty() {
                    input.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": [{
                            "type": "output_text",
                            "text": msg.content,
                        }],
                    }));
                }
            }
            "tool" => {
                let value = serde_json::from_str::<Value>(&msg.content).map_err(|err| {
                    anyhow::anyhow!("Invalid OpenAI Codex tool history payload: {err}")
                })?;
                let tool_call_id = value
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        anyhow::anyhow!("OpenAI Codex tool history payload is missing tool_call_id")
                    })?;
                let content = value
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": tool_call_id,
                    "output": content,
                }));
            }
            _ => {}
        }
    }

    let instructions = if system_parts.is_empty() {
        DEFAULT_CODEX_INSTRUCTIONS.to_string()
    } else {
        system_parts.join("\n\n")
    };

    Ok((instructions, input))
}

fn extract_previous_response_turn(
    messages: &[ChatMessage],
) -> anyhow::Result<Option<(String, Vec<Value>)>> {
    let trailing_tool_start = messages
        .iter()
        .rposition(|msg| msg.role != "tool")
        .map(|idx| idx + 1)
        .unwrap_or(0);

    if trailing_tool_start >= messages.len() {
        return Ok(None);
    }

    let trailing_tools = &messages[trailing_tool_start..];
    if trailing_tools.iter().any(|msg| msg.role != "tool") {
        return Ok(None);
    }

    let Some(previous_msg) = trailing_tool_start
        .checked_sub(1)
        .and_then(|idx| messages.get(idx))
    else {
        return Ok(None);
    };

    if previous_msg.role != "assistant" {
        return Ok(None);
    }

    let value = match serde_json::from_str::<Value>(&previous_msg.content) {
        Ok(value) => value,
        Err(_) => return Ok(None),
    };

    let previous_response_id = value
        .get("response_id")
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .or_else(|| {
            value
                .get("reasoning_content")
                .and_then(Value::as_str)
                .and_then(extract_reasoning_state_response_id)
        });
    let Some(previous_response_id) = previous_response_id else {
        return Ok(None);
    };

    let Some(tool_calls) = value.get("tool_calls").and_then(Value::as_array) else {
        return Ok(None);
    };
    if tool_calls.is_empty() {
        return Ok(None);
    }

    let mut input = Vec::with_capacity(trailing_tools.len());
    for msg in trailing_tools {
        let value = serde_json::from_str::<Value>(&msg.content)
            .map_err(|err| anyhow::anyhow!("Invalid OpenAI Codex tool history payload: {err}"))?;
        let tool_call_id = value
            .get("tool_call_id")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!("OpenAI Codex tool history payload is missing tool_call_id")
            })?;
        let content = value
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        input.push(json!({
            "type": "function_call_output",
            "call_id": tool_call_id,
            "output": content,
        }));
    }

    Ok(Some((previous_response_id, input)))
}

fn build_native_responses_turn(
    messages: &[ChatMessage],
) -> anyhow::Result<(String, Vec<Value>, Option<String>)> {
    let (instructions, input) = build_native_responses_input(messages)?;
    let previous_response_id =
        extract_previous_response_turn(messages)?.map(|(response_id, _)| response_id);
    let incremental_input = extract_previous_response_turn(messages)?.map(|(_, input)| input);

    Ok((
        instructions,
        incremental_input.unwrap_or(input),
        previous_response_id,
    ))
}

fn clamp_reasoning_effort(model: &str, effort: &str) -> String {
    let id = normalize_model_id(model);
    // gpt-5-codex currently supports only low|medium|high.
    if id == "gpt-5-codex" {
        return match effort {
            "low" | "medium" | "high" => effort.to_string(),
            "minimal" => "low".to_string(),
            _ => "high".to_string(),
        };
    }
    if (id.starts_with("gpt-5.2") || id.starts_with("gpt-5.3")) && effort == "minimal" {
        return "low".to_string();
    }
    if id.starts_with("gpt-5-codex") && effort == "xhigh" {
        return "high".to_string();
    }
    if id == "gpt-5.1" && effort == "xhigh" {
        return "high".to_string();
    }
    if id == "gpt-5.1-codex-mini" {
        return if effort == "high" || effort == "xhigh" {
            "high".to_string()
        } else {
            "medium".to_string()
        };
    }
    effort.to_string()
}

fn resolve_reasoning_effort(model_id: &str, configured: Option<&str>) -> String {
    let raw = configured
        .map(ToString::to_string)
        .or_else(|| std::env::var("ZEROCLAW_CODEX_REASONING_EFFORT").ok())
        .and_then(|value| first_nonempty(Some(&value)))
        .unwrap_or_else(|| DEFAULT_CODEX_REASONING_EFFORT.to_string())
        .to_ascii_lowercase();
    clamp_reasoning_effort(model_id, &raw)
}

fn nonempty_preserve(text: Option<&str>) -> Option<String> {
    text.and_then(|value| {
        if value.is_empty() {
            None
        } else {
            Some(value.to_string())
        }
    })
}

fn extract_responses_text(response: &ResponsesResponse) -> Option<String> {
    if let Some(text) = first_nonempty(response.output_text.as_deref()) {
        return Some(text);
    }

    for item in &response.output {
        for content in &item.content {
            if content.kind.as_deref() == Some("output_text") {
                if let Some(text) = first_nonempty(content.text.as_deref()) {
                    return Some(text);
                }
            }
        }
    }

    for item in &response.output {
        for content in &item.content {
            if let Some(text) = first_nonempty(content.text.as_deref()) {
                return Some(text);
            }
        }
    }

    None
}

fn extract_responses_usage(response: &Value) -> Option<TokenUsage> {
    let usage = response.get("usage")?;
    Some(TokenUsage {
        input_tokens: usage.get("input_tokens").and_then(Value::as_u64),
        output_tokens: usage.get("output_tokens").and_then(Value::as_u64),
        cached_input_tokens: usage
            .get("input_tokens_details")
            .and_then(|details| details.get("cached_tokens"))
            .and_then(Value::as_u64),
    })
}

fn extract_responses_reasoning_content(response: &Value) -> Option<String> {
    encode_reasoning_state(response)
}

fn parse_responses_chat_response(response: Value) -> ProviderChatResponse {
    let parsed = serde_json::from_value::<ResponsesResponse>(response.clone()).ok();
    let text = parsed.as_ref().and_then(extract_responses_text);

    let tool_calls = response
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
        .filter_map(|item| {
            let name = item.get("name").and_then(Value::as_str)?;
            let arguments = item
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}");
            let id = item
                .get("call_id")
                .and_then(Value::as_str)
                .or_else(|| item.get("id").and_then(Value::as_str))
                .map(ToString::to_string)
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

            Some(ProviderToolCall {
                id,
                name: name.to_string(),
                arguments: arguments.to_string(),
            })
        })
        .collect::<Vec<_>>();

    ProviderChatResponse {
        text,
        tool_calls,
        usage: extract_responses_usage(&response),
        reasoning_content: extract_responses_reasoning_content(&response),
    }
}

fn extract_stream_event_text(event: &Value, saw_delta: bool) -> Option<String> {
    let event_type = event.get("type").and_then(Value::as_str);
    match event_type {
        Some("response.output_text.delta") => {
            nonempty_preserve(event.get("delta").and_then(Value::as_str))
        }
        Some("response.output_text.done") if !saw_delta => {
            nonempty_preserve(event.get("text").and_then(Value::as_str))
        }
        Some("response.completed" | "response.done") => event
            .get("response")
            .and_then(|value| serde_json::from_value::<ResponsesResponse>(value.clone()).ok())
            .and_then(|response| extract_responses_text(&response)),
        _ => None,
    }
}

fn parse_sse_text(body: &str) -> anyhow::Result<Option<String>> {
    let mut saw_delta = false;
    let mut delta_accumulator = String::new();
    let mut fallback_text = None;
    let mut buffer = body.to_string();

    let mut process_event = |event: Value| -> anyhow::Result<()> {
        if let Some(message) = extract_stream_error_message(&event) {
            return Err(anyhow::anyhow!("OpenAI Codex stream error: {message}"));
        }
        if let Some(text) = extract_stream_event_text(&event, saw_delta) {
            let event_type = event.get("type").and_then(Value::as_str);
            if event_type == Some("response.output_text.delta") {
                saw_delta = true;
                delta_accumulator.push_str(&text);
            } else if fallback_text.is_none() {
                fallback_text = Some(text);
            }
        }
        Ok(())
    };

    let mut process_chunk = |chunk: &str| -> anyhow::Result<()> {
        let data_lines: Vec<String> = chunk
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(|line| line.trim().to_string())
            .collect();
        if data_lines.is_empty() {
            return Ok(());
        }

        let joined = data_lines.join("\n");
        let trimmed = joined.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(());
        }

        if let Ok(event) = serde_json::from_str::<Value>(trimmed) {
            return process_event(event);
        }

        for line in data_lines {
            let line = line.trim();
            if line.is_empty() || line == "[DONE]" {
                continue;
            }
            if let Ok(event) = serde_json::from_str::<Value>(line) {
                process_event(event)?;
            }
        }

        Ok(())
    };

    loop {
        let Some(idx) = buffer.find("\n\n") else {
            break;
        };

        let chunk = buffer[..idx].to_string();
        buffer = buffer[idx + 2..].to_string();
        process_chunk(&chunk)?;
    }

    if !buffer.trim().is_empty() {
        process_chunk(&buffer)?;
    }

    if saw_delta {
        return Ok(nonempty_preserve(Some(&delta_accumulator)));
    }

    Ok(fallback_text)
}

fn parse_sse_response(body: &str) -> anyhow::Result<Option<Value>> {
    let mut final_response = None;
    let mut buffer = body.to_string();

    let mut process_event = |event: Value| -> anyhow::Result<()> {
        if let Some(message) = extract_stream_error_message(&event) {
            return Err(anyhow::anyhow!("OpenAI Codex stream error: {message}"));
        }

        let event_type = event.get("type").and_then(Value::as_str);
        if matches!(event_type, Some("response.completed" | "response.done")) {
            if let Some(response) = event.get("response") {
                final_response = Some(response.clone());
            }
        }

        Ok(())
    };

    let mut process_chunk = |chunk: &str| -> anyhow::Result<()> {
        let data_lines: Vec<String> = chunk
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(|line| line.trim().to_string())
            .collect();
        if data_lines.is_empty() {
            return Ok(());
        }

        let joined = data_lines.join("\n");
        let trimmed = joined.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return Ok(());
        }

        if let Ok(event) = serde_json::from_str::<Value>(trimmed) {
            return process_event(event);
        }

        for line in data_lines {
            let line = line.trim();
            if line.is_empty() || line == "[DONE]" {
                continue;
            }
            if let Ok(event) = serde_json::from_str::<Value>(line) {
                process_event(event)?;
            }
        }

        Ok(())
    };

    loop {
        let Some(idx) = buffer.find("\n\n") else {
            break;
        };

        let chunk = buffer[..idx].to_string();
        buffer = buffer[idx + 2..].to_string();
        process_chunk(&chunk)?;
    }

    if !buffer.trim().is_empty() {
        process_chunk(&buffer)?;
    }

    Ok(final_response)
}

fn extract_stream_error_message(event: &Value) -> Option<String> {
    let event_type = event.get("type").and_then(Value::as_str);

    if event_type == Some("error") {
        return first_nonempty(
            event
                .get("message")
                .and_then(Value::as_str)
                .or_else(|| event.get("code").and_then(Value::as_str))
                .or_else(|| {
                    event
                        .get("error")
                        .and_then(|error| error.get("message"))
                        .and_then(Value::as_str)
                }),
        );
    }

    if event_type == Some("response.failed") {
        return first_nonempty(
            event
                .get("response")
                .and_then(|response| response.get("error"))
                .and_then(|error| error.get("message"))
                .and_then(Value::as_str),
        );
    }

    None
}

fn append_utf8_stream_chunk(
    body: &mut String,
    pending: &mut Vec<u8>,
    chunk: &[u8],
) -> anyhow::Result<()> {
    if pending.is_empty() {
        if let Ok(text) = std::str::from_utf8(chunk) {
            body.push_str(text);
            return Ok(());
        }
    }

    if !chunk.is_empty() {
        pending.extend_from_slice(chunk);
    }
    if pending.is_empty() {
        return Ok(());
    }

    match std::str::from_utf8(pending) {
        Ok(text) => {
            body.push_str(text);
            pending.clear();
            Ok(())
        }
        Err(err) => {
            let valid_up_to = err.valid_up_to();
            if valid_up_to > 0 {
                // SAFETY: `valid_up_to` always points to the end of a valid UTF-8 prefix.
                let prefix = std::str::from_utf8(&pending[..valid_up_to])
                    .expect("valid UTF-8 prefix from Utf8Error::valid_up_to");
                body.push_str(prefix);
                pending.drain(..valid_up_to);
            }

            if err.error_len().is_some() {
                return Err(anyhow::anyhow!(
                    "OpenAI Codex response contained invalid UTF-8: {err}"
                ));
            }

            // `error_len == None` means we have a valid prefix and an incomplete
            // multi-byte sequence at the end; keep it buffered until next chunk.
            Ok(())
        }
    }
}

fn decode_utf8_stream_chunks<'a, I>(chunks: I) -> anyhow::Result<String>
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut body = String::new();
    let mut pending = Vec::new();

    for chunk in chunks {
        append_utf8_stream_chunk(&mut body, &mut pending, chunk)?;
    }

    if !pending.is_empty() {
        let err = std::str::from_utf8(&pending).expect_err("pending bytes should be invalid UTF-8");
        return Err(anyhow::anyhow!(
            "OpenAI Codex response ended with incomplete UTF-8: {err}"
        ));
    }

    Ok(body)
}

/// Read the response body incrementally via `bytes_stream()` to avoid
/// buffering the entire SSE payload in memory.  The previous implementation
/// used `response.text().await?` which holds the HTTP connection open until
/// every byte has arrived — on high-latency links the long-lived connection
/// often drops mid-read, producing the "error decoding response body" failure
/// reported in #3544.
async fn decode_responses_body(response: reqwest::Response) -> anyhow::Result<String> {
    let mut body = String::new();
    let mut pending_utf8 = Vec::new();
    let mut stream = response.bytes_stream();

    while let Some(chunk) = stream.next().await {
        let bytes = chunk
            .map_err(|err| anyhow::anyhow!("error reading OpenAI Codex response stream: {err}"))?;
        append_utf8_stream_chunk(&mut body, &mut pending_utf8, &bytes)?;
    }

    if !pending_utf8.is_empty() {
        let err = std::str::from_utf8(&pending_utf8)
            .expect_err("pending bytes should be invalid UTF-8 at end of stream");
        return Err(anyhow::anyhow!(
            "OpenAI Codex response ended with incomplete UTF-8: {err}"
        ));
    }

    if let Some(text) = parse_sse_text(&body)? {
        return Ok(text);
    }

    let body_trimmed = body.trim_start();
    let looks_like_sse = body_trimmed.starts_with("event:") || body_trimmed.starts_with("data:");
    if looks_like_sse {
        return Err(anyhow::anyhow!(
            "No response from OpenAI Codex stream payload: {}",
            super::sanitize_api_error(&body)
        ));
    }

    let parsed: ResponsesResponse = serde_json::from_str(&body).map_err(|err| {
        anyhow::anyhow!(
            "OpenAI Codex JSON parse failed: {err}. Payload: {}",
            super::sanitize_api_error(&body)
        )
    })?;
    extract_responses_text(&parsed).ok_or_else(|| anyhow::anyhow!("No response from OpenAI Codex"))
}

async fn decode_responses_json_body(response: reqwest::Response) -> anyhow::Result<Value> {
    let mut body = String::new();
    let mut pending_utf8 = Vec::new();
    let mut stream = response.bytes_stream();

    while let Some(chunk) = stream.next().await {
        let bytes = chunk
            .map_err(|err| anyhow::anyhow!("error reading OpenAI Codex response stream: {err}"))?;
        append_utf8_stream_chunk(&mut body, &mut pending_utf8, &bytes)?;
    }

    if !pending_utf8.is_empty() {
        let err = std::str::from_utf8(&pending_utf8)
            .expect_err("pending bytes should be invalid UTF-8 at end of stream");
        return Err(anyhow::anyhow!(
            "OpenAI Codex response ended with incomplete UTF-8: {err}"
        ));
    }

    if let Some(response) = parse_sse_response(&body)? {
        return Ok(response);
    }

    let body_trimmed = body.trim_start();
    let looks_like_sse = body_trimmed.starts_with("event:") || body_trimmed.starts_with("data:");
    if looks_like_sse {
        return Err(anyhow::anyhow!(
            "No completed response from OpenAI Codex stream payload: {}",
            super::sanitize_api_error(&body)
        ));
    }

    serde_json::from_str(&body).map_err(|err| {
        anyhow::anyhow!(
            "OpenAI Codex JSON parse failed: {err}. Payload: {}",
            super::sanitize_api_error(&body)
        )
    })
}

fn extract_ws_response_text(response: &Value) -> Option<String> {
    response
        .get("output_text")
        .and_then(Value::as_str)
        .and_then(|text| first_nonempty(Some(text)))
        .or_else(|| {
            parse_responses_chat_response(response.clone())
                .text
                .and_then(|text| first_nonempty(Some(&text)))
        })
}

fn default_ws_request(
    url: &str,
    bearer_token: &str,
) -> anyhow::Result<tokio_tungstenite::tungstenite::http::Request<()>> {
    // Generate a valid Sec-WebSocket-Key (RFC 6455 §4.1): base64-encoded 16 random bytes.
    use base64::Engine as _;
    let key_bytes: [u8; 16] = rand::random();
    let ws_key = base64::engine::general_purpose::STANDARD.encode(key_bytes);

    tokio_tungstenite::tungstenite::http::Request::builder()
        .uri(url)
        .header("Authorization", format!("Bearer {bearer_token}"))
        .header("OpenAI-Beta", "responses-websocket=v1")
        .header("Connection", "Upgrade")
        .header("Upgrade", "websocket")
        .header("Sec-WebSocket-Version", "13")
        .header("Sec-WebSocket-Key", ws_key)
        .body(())
        .map_err(|err| anyhow::anyhow!("failed to build OpenAI Codex websocket request: {err}"))
}

impl OpenAiCodexProvider {
    async fn resolve_auth_headers(
        &self,
    ) -> anyhow::Result<(bool, Option<String>, Option<String>, Option<String>)> {
        let use_gateway_api_key_auth = self.custom_endpoint && self.gateway_api_key.is_some();
        let profile = match self
            .auth
            .get_profile("openai-codex", self.auth_profile_override.as_deref())
            .await
        {
            Ok(profile) => profile,
            Err(err) if use_gateway_api_key_auth => {
                tracing::warn!(
                    error = %err,
                    "failed to load OpenAI Codex profile; continuing with custom endpoint API key mode"
                );
                None
            }
            Err(err) => return Err(err),
        };
        let oauth_access_token = match self
            .auth
            .get_valid_openai_access_token(self.auth_profile_override.as_deref())
            .await
        {
            Ok(token) => token,
            Err(err) if use_gateway_api_key_auth => {
                tracing::warn!(
                    error = %err,
                    "failed to refresh OpenAI token; continuing with custom endpoint API key mode"
                );
                None
            }
            Err(err) => return Err(err),
        };

        let account_id = profile.and_then(|profile| profile.account_id).or_else(|| {
            oauth_access_token
                .as_deref()
                .and_then(extract_account_id_from_jwt)
        });
        let access_token = if use_gateway_api_key_auth {
            oauth_access_token
        } else {
            Some(oauth_access_token.ok_or_else(|| {
                anyhow::anyhow!(
                    "OpenAI Codex auth profile not found. Run `zeroclaw auth login --provider openai-codex`."
                )
            })?)
        };
        let account_id = if use_gateway_api_key_auth {
            account_id
        } else {
            Some(account_id.ok_or_else(|| {
                anyhow::anyhow!(
                    "OpenAI Codex account id not found in auth profile/token. Run `zeroclaw auth login --provider openai-codex` again."
                )
            })?)
        };

        let bearer_token = if use_gateway_api_key_auth {
            self.gateway_api_key.clone()
        } else {
            access_token.clone()
        };

        Ok((
            use_gateway_api_key_auth,
            bearer_token,
            access_token,
            account_id,
        ))
    }

    async fn connect_ws(&self, bearer_token: &str) -> anyhow::Result<CodexWsSession> {
        let request = default_ws_request(DEFAULT_CODEX_WS_URL, bearer_token)?;
        let (stream, _) = tokio::time::timeout(
            std::time::Duration::from_secs(CODEX_WS_CONNECT_TIMEOUT_SECS),
            tokio_tungstenite::connect_async(request),
        )
        .await
        .map_err(|_| anyhow::anyhow!("OpenAI Codex websocket connect timed out"))??;
        Ok(CodexWsSession {
            stream,
            last_activity: tokio::time::Instant::now(),
        })
    }

    async fn send_ws_request(&self, request: Value, bearer_token: &str) -> anyhow::Result<Value> {
        let mut session_guard = self.ws_session.lock().await;
        if session_guard.is_none() {
            *session_guard = Some(self.connect_ws(bearer_token).await?);
        }

        // Send keepalive ping if connection has been idle
        {
            let session = session_guard.as_mut().unwrap();
            if session.last_activity.elapsed()
                > std::time::Duration::from_secs(CODEX_WS_PING_INTERVAL_SECS)
            {
                if let Err(err) = session.stream.send(WsMessage::Ping(vec![].into())).await {
                    tracing::debug!(error = %err, "OpenAI Codex websocket ping failed, reconnecting");
                    *session_guard = None;
                    *session_guard = Some(self.connect_ws(bearer_token).await?);
                } else {
                    session.last_activity = tokio::time::Instant::now();
                }
            }
        }

        let request_text = serde_json::to_string(&request)?;

        // Send request — scope the borrow so it doesn't conflict with loop borrows
        {
            let session = session_guard
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("OpenAI Codex websocket session unavailable"))?;
            if let Err(err) = session
                .stream
                .send(WsMessage::Text(request_text.into()))
                .await
            {
                *session_guard = None;
                return Err(anyhow::anyhow!("OpenAI Codex websocket send failed: {err}"));
            }
            session.last_activity = tokio::time::Instant::now();
        }

        let mut fallback_text = String::new();
        loop {
            let session = session_guard
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("OpenAI Codex websocket session unavailable"))?;

            let next = tokio::time::timeout(
                std::time::Duration::from_secs(CODEX_WS_RESPONSE_TIMEOUT_SECS),
                session.stream.next(),
            )
            .await
            .map_err(|_| anyhow::anyhow!("OpenAI Codex websocket response timed out"))?;
            let Some(message) = next else {
                *session_guard = None;
                anyhow::bail!("OpenAI Codex websocket closed before completion");
            };

            let message = message
                .map_err(|err| anyhow::anyhow!("OpenAI Codex websocket read failed: {err}"))?;

            match message {
                WsMessage::Text(text) => {
                    if let Some(s) = session_guard.as_mut() {
                        s.last_activity = tokio::time::Instant::now();
                    }
                    let event: Value = serde_json::from_str(&text).map_err(|err| {
                        *session_guard = None; // Don't reuse corrupted session
                        anyhow::anyhow!("OpenAI Codex websocket JSON parse failed: {err}")
                    })?;
                    if let Some(message) = extract_stream_error_message(&event) {
                        return Err(anyhow::anyhow!("OpenAI Codex websocket error: {message}"));
                    }
                    match event.get("type").and_then(Value::as_str) {
                        Some("response.output_text.delta") => {
                            if let Some(delta) = event.get("delta").and_then(Value::as_str) {
                                fallback_text.push_str(delta);
                            }
                        }
                        Some("response.completed" | "response.done") => {
                            if let Some(response) = event.get("response") {
                                return Ok(response.clone());
                            }
                        }
                        Some("response.failed") => {
                            return Err(anyhow::anyhow!(
                                "OpenAI Codex websocket response failed: {}",
                                super::sanitize_api_error(&text)
                            ));
                        }
                        _ => {}
                    }
                }
                WsMessage::Pong(_) => {
                    if let Some(s) = session_guard.as_mut() {
                        s.last_activity = tokio::time::Instant::now();
                    }
                }
                WsMessage::Close(_) => {
                    *session_guard = None;
                    anyhow::bail!("OpenAI Codex websocket closed by server");
                }
                _ => {}
            }
        }
    }

    async fn send_responses_request(
        &self,
        input: Vec<ResponsesInput>,
        instructions: String,
        model: &str,
    ) -> anyhow::Result<String> {
        let (use_gateway_api_key_auth, bearer_token, access_token, account_id) =
            self.resolve_auth_headers().await?;
        let normalized_model = normalize_model_id(model);

        let request = ResponsesRequest {
            model: normalized_model.to_string(),
            input,
            instructions,
            store: false,
            stream: true,
            text: ResponsesTextOptions {
                verbosity: "medium".to_string(),
            },
            reasoning: ResponsesReasoningOptions {
                effort: resolve_reasoning_effort(
                    normalized_model,
                    self.reasoning_effort.as_deref(),
                ),
                summary: "auto".to_string(),
            },
            include: vec!["reasoning.encrypted_content".to_string()],
            tool_choice: "auto".to_string(),
            parallel_tool_calls: true,
        };

        let mut request_builder = self
            .client
            .post(&self.responses_url)
            .header(
                "Authorization",
                format!("Bearer {}", bearer_token.as_deref().unwrap_or_default()),
            )
            .header("OpenAI-Beta", "responses=experimental")
            .header("originator", "pi")
            .header("accept", "text/event-stream")
            .header("Content-Type", "application/json");

        if let Some(account_id) = account_id.as_deref() {
            request_builder = request_builder.header("chatgpt-account-id", account_id);
        }

        if use_gateway_api_key_auth {
            if let Some(access_token) = access_token.as_deref() {
                request_builder = request_builder.header("x-openai-access-token", access_token);
            }
            if let Some(account_id) = account_id.as_deref() {
                request_builder = request_builder.header("x-openai-account-id", account_id);
            }
        }

        let response = request_builder
            .try_clone()
            .ok_or_else(|| anyhow::anyhow!("failed to clone OpenAI Codex request builder"))?
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            return Err(super::api_error("OpenAI Codex", response).await);
        }

        match decode_responses_body(response).await {
            Ok(text) => Ok(text),
            Err(streaming_err) => {
                tracing::warn!(
                    error = %streaming_err,
                    "OpenAI Codex streaming failed, retrying with non-streaming request"
                );
                let mut non_streaming_request = request.clone();
                non_streaming_request.stream = false;

                let non_streaming_response =
                    request_builder.json(&non_streaming_request).send().await?;

                if !non_streaming_response.status().is_success() {
                    return Err(super::api_error("OpenAI Codex", non_streaming_response).await);
                }

                decode_responses_body(non_streaming_response).await
            }
        }
    }

    async fn send_responses_request_ws(
        &self,
        input: Vec<Value>,
        instructions: String,
        model: &str,
    ) -> anyhow::Result<String> {
        let (_, bearer_token, _, _) = self.resolve_auth_headers().await?;
        let normalized_model = normalize_model_id(model);
        let request = json!({
            "type": "response.create",
            "model": normalized_model,
            "store": false,
            "input": input,
            "instructions": instructions,
            "text": {
                "verbosity": "medium",
            },
            "reasoning": {
                "effort": resolve_reasoning_effort(
                    normalized_model,
                    self.reasoning_effort.as_deref(),
                ),
                "summary": "auto",
            },
        });
        let response = self
            .send_ws_request(request, bearer_token.as_deref().unwrap_or_default())
            .await?;
        extract_ws_response_text(&response)
            .ok_or_else(|| anyhow::anyhow!("No response from OpenAI Codex websocket"))
    }

    async fn send_native_responses_request(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolSpec]>,
        model: &str,
    ) -> anyhow::Result<ProviderChatResponse> {
        let (use_gateway_api_key_auth, bearer_token, access_token, account_id) =
            self.resolve_auth_headers().await?;
        let normalized_model = normalize_model_id(model);
        let (instructions, input, previous_response_id) = build_native_responses_turn(messages)?;

        let mut request = json!({
            "model": normalized_model,
            "input": input,
            "instructions": instructions,
            "store": false,
            "stream": true,
            "text": {
                "verbosity": "medium",
            },
            "reasoning": {
                "effort": resolve_reasoning_effort(
                    normalized_model,
                    self.reasoning_effort.as_deref(),
                ),
                "summary": "auto",
            },
            "include": ["reasoning.encrypted_content"],
            "tool_choice": if tools.is_some_and(|items| !items.is_empty()) {
                Value::String("auto".to_string())
            } else {
                Value::String("none".to_string())
            },
            "parallel_tool_calls": true,
            "tools": convert_native_tools(tools),
        });
        if let Some(previous_response_id) = previous_response_id {
            request["previous_response_id"] = Value::String(previous_response_id);
        }

        let mut request_builder = self
            .client
            .post(&self.responses_url)
            .header(
                "Authorization",
                format!("Bearer {}", bearer_token.as_deref().unwrap_or_default()),
            )
            .header("OpenAI-Beta", "responses=experimental")
            .header("originator", "pi")
            .header("accept", "text/event-stream")
            .header("Content-Type", "application/json");

        if let Some(account_id) = account_id.as_deref() {
            request_builder = request_builder.header("chatgpt-account-id", account_id);
        }

        if use_gateway_api_key_auth {
            if let Some(access_token) = access_token.as_deref() {
                request_builder = request_builder.header("x-openai-access-token", access_token);
            }
            if let Some(account_id) = account_id.as_deref() {
                request_builder = request_builder.header("x-openai-account-id", account_id);
            }
        }

        let response = request_builder
            .try_clone()
            .ok_or_else(|| anyhow::anyhow!("failed to clone OpenAI Codex request builder"))?
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status();
            let error_body = response.text().await.unwrap_or_default();
            if status.as_u16() == 400
                && error_body.contains("Unsupported parameter: previous_response_id")
            {
                let (_, full_input) = build_native_responses_input(messages)?;
                request
                    .as_object_mut()
                    .map(|obj| obj.remove("previous_response_id"));
                request["input"] = Value::Array(full_input);
                let retry_response = request_builder.json(&request).send().await?;
                if !retry_response.status().is_success() {
                    return Err(super::api_error("OpenAI Codex", retry_response).await);
                }
                let body = decode_responses_json_body(retry_response).await?;
                return Ok(parse_responses_chat_response(body));
            }
            return Err(anyhow::anyhow!(
                "OpenAI Codex API error ({}): {}",
                status,
                super::sanitize_api_error(&error_body)
            ));
        }

        match decode_responses_json_body(response).await {
            Ok(body) => Ok(parse_responses_chat_response(body)),
            Err(streaming_err) => {
                tracing::warn!(
                    error = %streaming_err,
                    "OpenAI Codex native streaming failed, retrying with non-streaming request"
                );
                request["stream"] = serde_json::Value::Bool(false);
                let non_streaming_response = request_builder.json(&request).send().await?;
                if !non_streaming_response.status().is_success() {
                    return Err(super::api_error("OpenAI Codex", non_streaming_response).await);
                }
                let body = decode_responses_json_body(non_streaming_response).await?;
                Ok(parse_responses_chat_response(body))
            }
        }
    }

    async fn send_native_responses_request_ws(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[ToolSpec]>,
        model: &str,
    ) -> anyhow::Result<ProviderChatResponse> {
        let (_, bearer_token, _, _) = self.resolve_auth_headers().await?;
        let normalized_model = normalize_model_id(model);
        let (instructions, input, previous_response_id) = build_native_responses_turn(messages)?;

        let mut request = json!({
            "type": "response.create",
            "model": normalized_model,
            "store": false,
            "input": input,
            "instructions": instructions,
            "tools": convert_native_tools(tools),
            "tool_choice": if tools.is_some_and(|items| !items.is_empty()) {
                Value::String("auto".to_string())
            } else {
                Value::String("none".to_string())
            },
            "parallel_tool_calls": true,
            "text": {
                "verbosity": "medium",
            },
            "reasoning": {
                "effort": resolve_reasoning_effort(
                    normalized_model,
                    self.reasoning_effort.as_deref(),
                ),
                "summary": "auto",
            },
        });
        if let Some(previous_response_id) = previous_response_id {
            request["previous_response_id"] = Value::String(previous_response_id);
        }

        let body = self
            .send_ws_request(request, bearer_token.as_deref().unwrap_or_default())
            .await?;
        Ok(parse_responses_chat_response(body))
    }
}

#[async_trait]
impl Provider for OpenAiCodexProvider {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            native_tool_calling: true,
            vision: true,
            prompt_caching: false,
        }
    }

    fn convert_tools(&self, tools: &[ToolSpec]) -> ToolsPayload {
        ToolsPayload::OpenAI {
            tools: convert_native_tools(Some(tools)).unwrap_or_default(),
        }
    }

    async fn chat_with_system(
        &self,
        system_prompt: Option<&str>,
        message: &str,
        model: &str,
        _temperature: f64,
    ) -> anyhow::Result<String> {
        // Build temporary messages array
        let mut messages = Vec::new();
        if let Some(sys) = system_prompt {
            messages.push(ChatMessage::system(sys));
        }
        messages.push(ChatMessage::user(message));

        // Normalize images: convert file paths to data URIs
        let config = crate::config::MultimodalConfig::default();
        let prepared = crate::multimodal::prepare_messages_for_provider(&messages, &config).await?;
        let (instructions, input) = build_native_responses_input(&prepared.messages)?;
        if !self.custom_endpoint {
            match self
                .send_responses_request_ws(input.clone(), instructions.clone(), model)
                .await
            {
                Ok(response) => return Ok(response),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "OpenAI Codex websocket request failed; falling back to HTTP"
                    );
                }
            }
        }
        let (http_instructions, http_input) = build_responses_input(&prepared.messages);
        self.send_responses_request(http_input, http_instructions, model)
            .await
    }

    async fn chat_with_history(
        &self,
        messages: &[ChatMessage],
        model: &str,
        _temperature: f64,
    ) -> anyhow::Result<String> {
        // Normalize image markers: convert file paths to data URIs
        let config = crate::config::MultimodalConfig::default();
        let prepared = crate::multimodal::prepare_messages_for_provider(messages, &config).await?;
        let (instructions, input) = build_native_responses_input(&prepared.messages)?;
        if !self.custom_endpoint {
            match self
                .send_responses_request_ws(input.clone(), instructions.clone(), model)
                .await
            {
                Ok(response) => return Ok(response),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "OpenAI Codex websocket request failed; falling back to HTTP"
                    );
                }
            }
        }
        let (http_instructions, http_input) = build_responses_input(&prepared.messages);
        self.send_responses_request(http_input, http_instructions, model)
            .await
    }

    async fn chat(
        &self,
        request: ProviderChatRequest<'_>,
        model: &str,
        _temperature: f64,
    ) -> anyhow::Result<ProviderChatResponse> {
        let config = crate::config::MultimodalConfig::default();
        let prepared =
            crate::multimodal::prepare_messages_for_provider(request.messages, &config).await?;
        if !self.custom_endpoint {
            match self
                .send_native_responses_request_ws(&prepared.messages, request.tools, model)
                .await
            {
                Ok(response) => return Ok(response),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "OpenAI Codex websocket request failed; falling back to HTTP"
                    );
                }
            }
        }
        self.send_native_responses_request(&prepared.messages, request.tools, model)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, MutexGuard, OnceLock};

    fn env_lock() -> MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
            .lock()
            .expect("env lock poisoned")
    }

    struct EnvGuard {
        key: &'static str,
        original: Option<String>,
    }

    impl EnvGuard {
        fn set(key: &'static str, value: Option<&str>) -> Self {
            let original = std::env::var(key).ok();
            match value {
                // SAFETY: test-only, single-threaded test runner.
                Some(next) => unsafe { std::env::set_var(key, next) },
                // SAFETY: test-only, single-threaded test runner.
                None => unsafe { std::env::remove_var(key) },
            }
            Self { key, original }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            if let Some(original) = self.original.as_deref() {
                // SAFETY: test-only, single-threaded test runner.
                unsafe { std::env::set_var(self.key, original) };
            } else {
                // SAFETY: test-only, single-threaded test runner.
                unsafe { std::env::remove_var(self.key) };
            }
        }
    }

    #[test]
    fn extracts_output_text_first() {
        let response = ResponsesResponse {
            output: vec![],
            output_text: Some("hello".into()),
        };
        assert_eq!(extract_responses_text(&response).as_deref(), Some("hello"));
    }

    #[test]
    fn extracts_nested_output_text() {
        let response = ResponsesResponse {
            output: vec![ResponsesOutput {
                content: vec![ResponsesContent {
                    kind: Some("output_text".into()),
                    text: Some("nested".into()),
                }],
            }],
            output_text: None,
        };
        assert_eq!(extract_responses_text(&response).as_deref(), Some("nested"));
    }

    #[test]
    fn default_state_dir_is_non_empty() {
        let path = default_zeroclaw_dir();
        assert!(!path.as_os_str().is_empty());
    }

    #[test]
    fn build_responses_url_appends_suffix_for_base_url() {
        assert_eq!(
            build_responses_url("https://api.tonsof.blue/v1").unwrap(),
            "https://api.tonsof.blue/v1/responses"
        );
    }

    #[test]
    fn build_responses_url_keeps_existing_responses_endpoint() {
        assert_eq!(
            build_responses_url("https://api.tonsof.blue/v1/responses").unwrap(),
            "https://api.tonsof.blue/v1/responses"
        );
    }

    #[test]
    fn resolve_responses_url_prefers_explicit_endpoint_env() {
        let _lock = env_lock();
        let _endpoint_guard = EnvGuard::set(
            CODEX_RESPONSES_URL_ENV,
            Some("https://env.example.com/v1/responses"),
        );
        let _base_guard = EnvGuard::set(CODEX_BASE_URL_ENV, Some("https://base.example.com/v1"));

        let options = ProviderRuntimeOptions::default();
        assert_eq!(
            resolve_responses_url(&options).unwrap(),
            "https://env.example.com/v1/responses"
        );
    }

    #[test]
    fn resolve_responses_url_uses_provider_api_url_override() {
        let _lock = env_lock();
        let _endpoint_guard = EnvGuard::set(CODEX_RESPONSES_URL_ENV, None);
        let _base_guard = EnvGuard::set(CODEX_BASE_URL_ENV, None);

        let options = ProviderRuntimeOptions {
            provider_api_url: Some("https://proxy.example.com/v1".to_string()),
            ..ProviderRuntimeOptions::default()
        };

        assert_eq!(
            resolve_responses_url(&options).unwrap(),
            "https://proxy.example.com/v1/responses"
        );
    }

    #[test]
    fn default_responses_url_detector_handles_equivalent_urls() {
        assert!(is_default_responses_url(DEFAULT_CODEX_RESPONSES_URL));
        assert!(is_default_responses_url(
            "https://chatgpt.com/backend-api/codex/responses/"
        ));
        assert!(!is_default_responses_url(
            "https://api.tonsof.blue/v1/responses"
        ));
    }

    #[test]
    fn constructor_enables_custom_endpoint_key_mode() {
        let options = ProviderRuntimeOptions {
            provider_api_url: Some("https://api.tonsof.blue/v1".to_string()),
            ..ProviderRuntimeOptions::default()
        };

        let provider = OpenAiCodexProvider::new(&options, Some("test-key")).unwrap();
        assert!(provider.custom_endpoint);
        assert_eq!(provider.gateway_api_key.as_deref(), Some("test-key"));
    }

    #[test]
    fn resolve_instructions_uses_default_when_missing() {
        assert_eq!(
            resolve_instructions(None),
            DEFAULT_CODEX_INSTRUCTIONS.to_string()
        );
    }

    #[test]
    fn resolve_instructions_uses_default_when_blank() {
        assert_eq!(
            resolve_instructions(Some("   ")),
            DEFAULT_CODEX_INSTRUCTIONS.to_string()
        );
    }

    #[test]
    fn resolve_instructions_uses_system_prompt_when_present() {
        assert_eq!(
            resolve_instructions(Some("Be strict")),
            "Be strict".to_string()
        );
    }

    #[test]
    fn clamp_reasoning_effort_adjusts_known_models() {
        assert_eq!(
            clamp_reasoning_effort("gpt-5-codex", "xhigh"),
            "high".to_string()
        );
        assert_eq!(
            clamp_reasoning_effort("gpt-5-codex", "minimal"),
            "low".to_string()
        );
        assert_eq!(
            clamp_reasoning_effort("gpt-5-codex", "medium"),
            "medium".to_string()
        );
        assert_eq!(
            clamp_reasoning_effort("gpt-5.3-codex", "minimal"),
            "low".to_string()
        );
        assert_eq!(
            clamp_reasoning_effort("gpt-5.1", "xhigh"),
            "high".to_string()
        );
        assert_eq!(
            clamp_reasoning_effort("gpt-5-codex", "xhigh"),
            "high".to_string()
        );
        assert_eq!(
            clamp_reasoning_effort("gpt-5.1-codex-mini", "low"),
            "medium".to_string()
        );
        assert_eq!(
            clamp_reasoning_effort("gpt-5.1-codex-mini", "xhigh"),
            "high".to_string()
        );
        assert_eq!(
            clamp_reasoning_effort("gpt-5.3-codex", "xhigh"),
            "xhigh".to_string()
        );
    }

    #[test]
    fn resolve_reasoning_effort_prefers_configured_override() {
        let _lock = env_lock();
        let _guard = EnvGuard::set("ZEROCLAW_CODEX_REASONING_EFFORT", Some("low"));
        assert_eq!(
            resolve_reasoning_effort("gpt-5-codex", Some("high")),
            "high".to_string()
        );
    }

    #[test]
    fn resolve_reasoning_effort_uses_legacy_env_when_unconfigured() {
        let _lock = env_lock();
        let _guard = EnvGuard::set("ZEROCLAW_CODEX_REASONING_EFFORT", Some("minimal"));
        assert_eq!(
            resolve_reasoning_effort("gpt-5-codex", None),
            "low".to_string()
        );
    }

    #[test]
    fn resolve_reasoning_effort_defaults_to_low_for_codex_models() {
        let _lock = env_lock();
        let _guard = EnvGuard::set("ZEROCLAW_CODEX_REASONING_EFFORT", None);
        assert_eq!(resolve_reasoning_effort("gpt-5.4", None), "low".to_string());
        assert_eq!(
            resolve_reasoning_effort("gpt-5.3-codex", None),
            "low".to_string()
        );
    }

    #[test]
    fn resolve_reasoning_effort_keeps_model_specific_clamps_on_default() {
        let _lock = env_lock();
        let _guard = EnvGuard::set("ZEROCLAW_CODEX_REASONING_EFFORT", None);
        assert_eq!(
            resolve_reasoning_effort("gpt-5.1-codex-mini", None),
            "medium".to_string()
        );
    }

    #[test]
    fn build_native_responses_input_emits_function_call_output_for_tool_history() {
        let messages = vec![
            ChatMessage::system("Be concise"),
            ChatMessage::user("Check the repo"),
            ChatMessage::assistant(
                serde_json::json!({
                    "content": "I will inspect files",
                    "tool_calls": [{
                        "id": "call_1",
                        "name": "file_read",
                        "arguments": "{\"path\":\"README.md\"}",
                    }],
                })
                .to_string(),
            ),
            ChatMessage::tool(
                serde_json::json!({
                    "tool_call_id": "call_1",
                    "content": "# README",
                })
                .to_string(),
            ),
        ];

        let (instructions, input) = build_native_responses_input(&messages).unwrap();
        assert_eq!(instructions, "Be concise".to_string());
        assert_eq!(input.len(), 4);
        assert_eq!(input[2]["type"], "function_call");
        assert_eq!(input[2]["call_id"], "call_1");
        assert_eq!(input[3]["type"], "function_call_output");
        assert_eq!(input[3]["call_id"], "call_1");
        assert_eq!(input[3]["output"], "# README");
    }

    #[test]
    fn parse_responses_chat_response_extracts_native_tool_calls_and_usage() {
        let response = serde_json::json!({
            "output": [
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "shell",
                    "arguments": "{\"command\":\"pwd\"}"
                }
            ],
            "usage": {
                "input_tokens": 11,
                "output_tokens": 7,
                "input_tokens_details": {
                    "cached_tokens": 3
                }
            }
        });

        let parsed = parse_responses_chat_response(response);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].id, "call_1".to_string());
        assert_eq!(parsed.tool_calls[0].name, "shell".to_string());
        assert_eq!(
            parsed.tool_calls[0].arguments,
            "{\"command\":\"pwd\"}".to_string()
        );
        let usage = parsed.usage.expect("usage should be present");
        assert_eq!(usage.input_tokens, Some(11));
        assert_eq!(usage.output_tokens, Some(7));
        assert_eq!(usage.cached_input_tokens, Some(3));
    }

    #[test]
    fn parse_responses_chat_response_preserves_reasoning_items() {
        let response = serde_json::json!({
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_123",
                    "encrypted_content": "opaque"
                },
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Done"
                        }
                    ]
                }
            ]
        });

        let parsed = parse_responses_chat_response(response);
        assert_eq!(parsed.text.as_deref(), Some("Done"));
        let reasoning = parsed
            .reasoning_content
            .expect("reasoning content should be present");
        assert!(reasoning.contains("\"type\":\"reasoning\""));
        assert!(reasoning.contains("\"id\":\"rs_123\""));
    }

    #[test]
    fn parse_sse_text_reads_output_text_delta() {
        let payload = r#"data: {"type":"response.created","response":{"id":"resp_123"}}

data: {"type":"response.output_text.delta","delta":"Hello"}
data: {"type":"response.output_text.delta","delta":" world"}
data: {"type":"response.completed","response":{"output_text":"Hello world"}}
data: [DONE]
"#;

        assert_eq!(
            parse_sse_text(payload).unwrap().as_deref(),
            Some("Hello world")
        );
    }

    #[test]
    fn parse_sse_text_falls_back_to_completed_response() {
        let payload = r#"data: {"type":"response.completed","response":{"output_text":"Done"}}
data: [DONE]
"#;

        assert_eq!(parse_sse_text(payload).unwrap().as_deref(), Some("Done"));
    }

    #[test]
    fn decode_utf8_stream_chunks_handles_multibyte_split_across_chunks() {
        let payload = "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello 世\"}\n\ndata: [DONE]\n";
        let bytes = payload.as_bytes();
        let split_at = payload.find('世').unwrap() + 1;

        let decoded = decode_utf8_stream_chunks([&bytes[..split_at], &bytes[split_at..]]).unwrap();
        assert_eq!(decoded, payload);
        assert_eq!(
            parse_sse_text(&decoded).unwrap().as_deref(),
            Some("Hello 世")
        );
    }

    #[test]
    fn build_responses_input_maps_content_types_by_role() {
        let messages = vec![
            ChatMessage {
                role: "system".into(),
                content: "You are helpful.".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Hi".into(),
            },
            ChatMessage {
                role: "assistant".into(),
                content: "Hello!".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Thanks".into(),
            },
        ];
        let (instructions, input) = build_responses_input(&messages);
        assert_eq!(instructions, "You are helpful.");
        assert_eq!(input.len(), 3);

        let json: Vec<Value> = input
            .iter()
            .map(|item| serde_json::to_value(item).unwrap())
            .collect();
        assert_eq!(json[0]["role"], "user");
        assert_eq!(json[0]["content"][0]["type"], "input_text");
        assert_eq!(json[1]["role"], "assistant");
        assert_eq!(json[1]["content"][0]["type"], "output_text");
        assert_eq!(json[2]["role"], "user");
        assert_eq!(json[2]["content"][0]["type"], "input_text");
    }

    #[test]
    fn build_responses_input_uses_default_instructions_without_system() {
        let messages = vec![ChatMessage {
            role: "user".into(),
            content: "Hello".into(),
        }];
        let (instructions, input) = build_responses_input(&messages);
        assert_eq!(instructions, DEFAULT_CODEX_INSTRUCTIONS);
        assert_eq!(input.len(), 1);
    }

    #[test]
    fn build_responses_input_ignores_unknown_roles() {
        let messages = vec![
            ChatMessage {
                role: "tool".into(),
                content: "result".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "Go".into(),
            },
        ];
        let (instructions, input) = build_responses_input(&messages);
        assert_eq!(instructions, DEFAULT_CODEX_INSTRUCTIONS);
        assert_eq!(input.len(), 1);
        let json = serde_json::to_value(&input[0]).unwrap();
        assert_eq!(json["role"], "user");
    }

    #[test]
    fn build_responses_input_handles_image_markers() {
        let messages = vec![ChatMessage::user(
            "Describe this\n\n[IMAGE:data:image/png;base64,abc]",
        )];
        let (_, input) = build_responses_input(&messages);

        assert_eq!(input.len(), 1);
        assert_eq!(input[0].role, "user");
        assert_eq!(input[0].content.len(), 2);

        let json: Vec<Value> = input[0]
            .content
            .iter()
            .map(|item| serde_json::to_value(item).unwrap())
            .collect();

        // First content = text
        assert_eq!(json[0]["type"], "input_text");
        assert!(json[0]["text"].as_str().unwrap().contains("Describe this"));

        // Second content = image
        assert_eq!(json[1]["type"], "input_image");
        assert_eq!(json[1]["image_url"], "data:image/png;base64,abc");
    }

    #[test]
    fn build_responses_input_preserves_text_only_messages() {
        let messages = vec![ChatMessage::user("Hello without images")];
        let (_, input) = build_responses_input(&messages);

        assert_eq!(input.len(), 1);
        assert_eq!(input[0].content.len(), 1);

        let json = serde_json::to_value(&input[0].content[0]).unwrap();
        assert_eq!(json["type"], "input_text");
        assert_eq!(json["text"], "Hello without images");
    }

    #[test]
    fn build_responses_input_handles_multiple_images() {
        let messages = vec![ChatMessage::user(
            "Compare these: [IMAGE:data:image/png;base64,img1] and [IMAGE:data:image/jpeg;base64,img2]",
        )];
        let (_, input) = build_responses_input(&messages);

        assert_eq!(input.len(), 1);
        assert_eq!(input[0].content.len(), 3); // text + 2 images

        let json: Vec<Value> = input[0]
            .content
            .iter()
            .map(|item| serde_json::to_value(item).unwrap())
            .collect();

        assert_eq!(json[0]["type"], "input_text");
        assert_eq!(json[1]["type"], "input_image");
        assert_eq!(json[2]["type"], "input_image");
    }

    #[test]
    fn capabilities_includes_vision() {
        let options = ProviderRuntimeOptions {
            provider_api_url: None,
            zeroclaw_dir: None,
            secrets_encrypt: false,
            auth_profile_override: None,
            reasoning_enabled: None,
            reasoning_effort: None,
            provider_timeout_secs: None,
            extra_headers: std::collections::HashMap::new(),
            api_path: None,
            provider_max_tokens: None,
        };
        let provider =
            OpenAiCodexProvider::new(&options, None).expect("provider should initialize");
        let caps = provider.capabilities();

        assert!(caps.native_tool_calling);
        assert!(caps.vision);
    }

    // ── Reasoning state round-trip ──────────────────────────────────────

    #[test]
    fn encode_decode_reasoning_state_round_trip() {
        let response = serde_json::json!({
            "id": "resp_abc123",
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_001",
                    "encrypted_content": "opaque-encrypted-data"
                },
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "Done"}]
                }
            ]
        });

        let encoded = encode_reasoning_state(&response).expect("should encode reasoning state");

        let response_id = extract_reasoning_state_response_id(&encoded);
        assert_eq!(response_id.as_deref(), Some("resp_abc123"));

        let items = decode_reasoning_history_items(&encoded);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["type"], "reasoning");
        assert_eq!(items[0]["id"], "rs_001");
    }

    #[test]
    fn encode_reasoning_state_returns_none_without_reasoning_or_id() {
        let response = serde_json::json!({
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "Hello"}]
            }]
        });
        assert!(encode_reasoning_state(&response).is_none());
    }

    #[test]
    fn decode_reasoning_history_items_handles_malformed_json() {
        assert!(decode_reasoning_history_items("not json").is_empty());
        assert!(decode_reasoning_history_items("").is_empty());
        assert!(decode_reasoning_history_items("null").is_empty());
    }

    #[test]
    fn decode_reasoning_history_items_filters_non_reasoning_types() {
        let raw = serde_json::json!({
            "reasoning_items": [
                {"type": "reasoning", "id": "rs_1"},
                {"type": "message", "id": "msg_1"},
                {"type": "reasoning.encrypted", "id": "rs_2"},
            ]
        })
        .to_string();

        let items = decode_reasoning_history_items(&raw);
        assert_eq!(items.len(), 2);
    }

    // ── Native input edge cases ────────────────────────────────────────

    #[test]
    fn build_native_responses_input_handles_empty_tool_calls() {
        let messages = vec![
            ChatMessage::system("sys"),
            ChatMessage::assistant(
                serde_json::json!({
                    "content": "No tools needed",
                    "tool_calls": [],
                })
                .to_string(),
            ),
        ];

        let (_, input) = build_native_responses_input(&messages).unwrap();
        assert_eq!(input.len(), 1);
        assert_eq!(input[0]["type"], "message");
    }

    #[test]
    fn build_native_responses_input_handles_plain_text_assistant() {
        let messages = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("hi"),
            ChatMessage::assistant("just plain text, not JSON"),
        ];

        let (_, input) = build_native_responses_input(&messages).unwrap();
        assert_eq!(input.len(), 2);
        assert_eq!(input[1]["type"], "message");
        assert_eq!(input[1]["role"], "assistant");
    }

    #[test]
    fn build_native_responses_input_rejects_tool_without_call_id() {
        let messages = vec![ChatMessage::tool(
            serde_json::json!({
                "content": "result without tool_call_id"
            })
            .to_string(),
        )];

        let result = build_native_responses_input(&messages);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("missing tool_call_id")
        );
    }

    #[test]
    fn build_native_responses_input_rejects_invalid_tool_json() {
        let messages = vec![ChatMessage::tool("not valid json")];
        let result = build_native_responses_input(&messages);
        assert!(result.is_err());
    }

    // ── extract_previous_response_turn ─────────────────────────────────

    #[test]
    fn extract_previous_response_turn_returns_none_without_trailing_tools() {
        let messages = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("hello"),
            ChatMessage::assistant("hi"),
        ];
        assert!(extract_previous_response_turn(&messages).unwrap().is_none());
    }

    #[test]
    fn extract_previous_response_turn_returns_none_without_response_id() {
        let messages = vec![
            ChatMessage::assistant(
                serde_json::json!({
                    "content": "I'll check",
                    "tool_calls": [{"id": "c1", "name": "shell", "arguments": "{}"}],
                })
                .to_string(),
            ),
            ChatMessage::tool(
                serde_json::json!({
                    "tool_call_id": "c1",
                    "content": "result",
                })
                .to_string(),
            ),
        ];
        assert!(extract_previous_response_turn(&messages).unwrap().is_none());
    }

    #[test]
    fn extract_previous_response_turn_extracts_with_response_id() {
        let messages = vec![
            ChatMessage::user("check files"),
            ChatMessage::assistant(
                serde_json::json!({
                    "content": "checking",
                    "response_id": "resp_xyz",
                    "tool_calls": [{"id": "c1", "name": "file_read", "arguments": "{}"}],
                })
                .to_string(),
            ),
            ChatMessage::tool(
                serde_json::json!({
                    "tool_call_id": "c1",
                    "content": "file contents",
                })
                .to_string(),
            ),
        ];

        let result = extract_previous_response_turn(&messages).unwrap();
        assert!(result.is_some());
        let (response_id, input) = result.unwrap();
        assert_eq!(response_id, "resp_xyz");
        assert_eq!(input.len(), 1);
        assert_eq!(input[0]["type"], "function_call_output");
        assert_eq!(input[0]["call_id"], "c1");
    }

    #[test]
    fn build_native_responses_turn_uses_incremental_input_when_available() {
        let messages = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("check files"),
            ChatMessage::assistant(
                serde_json::json!({
                    "content": "checking",
                    "response_id": "resp_xyz",
                    "tool_calls": [{"id": "c1", "name": "shell", "arguments": "{}"}],
                })
                .to_string(),
            ),
            ChatMessage::tool(
                serde_json::json!({
                    "tool_call_id": "c1",
                    "content": "output",
                })
                .to_string(),
            ),
        ];

        let (instructions, input, prev_id) = build_native_responses_turn(&messages).unwrap();
        assert_eq!(instructions, "sys");
        assert_eq!(prev_id.as_deref(), Some("resp_xyz"));
        assert_eq!(input.len(), 1);
        assert_eq!(input[0]["type"], "function_call_output");
    }

    // ── WS response parsing ────────────────────────────────────────────

    #[test]
    fn parse_responses_chat_response_generates_uuid_for_missing_call_id() {
        let response = serde_json::json!({
            "output": [{
                "type": "function_call",
                "name": "shell",
                "arguments": "{}"
            }]
        });

        let parsed = parse_responses_chat_response(response);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert!(!parsed.tool_calls[0].id.is_empty());
        assert!(parsed.tool_calls[0].id.contains('-'));
    }

    #[test]
    fn parse_responses_chat_response_handles_empty_output() {
        let response = serde_json::json!({"output": []});
        let parsed = parse_responses_chat_response(response);
        assert!(parsed.text.is_none());
        assert!(parsed.tool_calls.is_empty());
        assert!(parsed.usage.is_none());
    }

    #[test]
    fn extract_ws_response_text_prefers_output_text_field() {
        let response = serde_json::json!({
            "output_text": "direct text",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "nested"}]}]
        });
        assert_eq!(
            extract_ws_response_text(&response).as_deref(),
            Some("direct text")
        );
    }

    // ── Keepalive config ───────────────────────────────────────────────

    #[test]
    fn codex_ws_ping_interval_is_reasonable() {
        // Use const assertions to validate at compile time without triggering
        // clippy::assertions_on_constants.
        const _: () = assert!(CODEX_WS_PING_INTERVAL_SECS >= 15);
        const _: () = assert!(CODEX_WS_PING_INTERVAL_SECS <= 45);
    }
}
