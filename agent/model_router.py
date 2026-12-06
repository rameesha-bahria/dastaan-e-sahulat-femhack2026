"""Small synchronous router for Sahulat Assist model calls."""
from dataclasses import dataclass
from time import perf_counter

import groq
import httpx2
from google import genai
from google.genai import errors, types

from .config import gemini_api_key, setting

DEFAULT_GEMINI = "gemini-3.1-flash-lite"
DEFAULT_AUDIO = "whisper-large-v3-turbo"
DEFAULT_FALLBACK = "openai/gpt-oss-20b"
MAX_PROMPT_CHARS = 2_000
IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}
AUDIO_TYPES = {"audio/wav", "audio/mpeg", "audio/flac", "audio/ogg", "audio/webm", "audio/mp4"}


class RouterError(RuntimeError):
    """A local setting or provider request prevented completion."""


def output_limit():
    try:
        limit = int(setting("SAHULAT_MAX_OUTPUT_TOKENS", "128"))
    except ValueError as error:
        raise RouterError("SAHULAT_MAX_OUTPUT_TOKENS must be an integer from 16 to 512.") from error
    if not 16 <= limit <= 512:
        raise RouterError("SAHULAT_MAX_OUTPUT_TOKENS must be between 16 and 512.")
    return limit


@dataclass
class Usage:
    provider: str
    operation: str
    model: str | None
    elapsed_ms: float
    status: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reasoning_tokens: int | None = None
    audio_seconds: float | None = None


def describe_error(error):
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    message = str(getattr(error, "message", "") or "").lower()
    if status == 401 or "api key not valid" in message or "invalid api key" in message:
        return "The provider rejected the API key."
    if status == 403:
        return "The provider denied access to the request."
    if status == 404:
        return "The model is unavailable to this account. Run model discovery."
    if status == 429:
        return "The provider reported a rate limit or quota error."
    if isinstance(error, (groq.APITimeoutError, httpx2.TimeoutException, TimeoutError)) or status in (408, 504):
        return "The provider request timed out."
    if isinstance(error, (groq.APIConnectionError, httpx2.TransportError, OSError)):
        return "Could not connect to the provider. Check network, proxy or TLS settings."
    if isinstance(status, int) and status >= 500:
        return f"The provider is temporarily unavailable (HTTP {status})."
    if isinstance(status, int):
        return f"The provider rejected the request (HTTP {status}). Check model and input settings."
    return "The provider request failed."


class ModelRouter:
    """Text and image go to Gemini. Audio goes to Groq transcription."""

    def __init__(self, gemini_model=None):
        self._gemini_key = gemini_api_key()
        self._groq_key = setting("GROQ_API_KEY")
        self.gemini_model = (gemini_model or setting("GEMINI_MODEL", DEFAULT_GEMINI)).removeprefix("models/")
        self.audio_model = setting("GROQ_AUDIO_MODEL", DEFAULT_AUDIO)
        self.fallback_model = setting("GROQ_TEXT_MODEL", DEFAULT_FALLBACK)
        self.max_tokens = output_limit()
        self.usage = []

    def _client(self, provider):
        if provider == "gemini":
            options = types.HttpOptions(timeout=15_000, retry_options=types.HttpRetryOptions(attempts=1))
            return genai.Client(api_key=self._gemini_key, vertexai=False, http_options=options)
        return groq.Groq(api_key=self._groq_key, base_url="https://api.groq.com",
                         timeout=20, max_retries=0)

    def _request(self, provider, operation, model, invoke):
        if provider == "gemini" and not self._gemini_key:
            raise RouterError("Set GEMINI_API_KEY in the workspace .env file.")
        if provider == "groq" and not self._groq_key:
            raise RouterError("Set GROQ_API_KEY in the workspace .env file.")
        # Count attempted SDK operations once. Providers may paginate model discovery.
        start = perf_counter()
        event = Usage(provider, operation, model, 0.0, "ok")
        try:
            with self._client(provider) as client:
                return invoke(client, event)
        except RouterError:
            event.status = "error"
            raise
        except (errors.APIError, groq.APIError, httpx2.HTTPError, TimeoutError, OSError) as error:
            event.status = "error"
            raise RouterError(f"{provider.capitalize()}: {describe_error(error)}") from None
        finally:
            event.elapsed_ms = round((perf_counter() - start) * 1000, 1)
            self.usage.append(event)

    def discover(self, provider):
        if provider == "gemini":
            from .check_gemini import can_generate

            def list_models(client, _event):
                return sorted({m.name.removeprefix("models/") for m in client.models.list()
                               if m.name and can_generate(m)})
        elif provider == "groq":
            def list_models(client, _event):
                return sorted(m.id for m in client.models.list().data if m.active)
        else:
            raise RouterError("Choose gemini or groq for model discovery.")
        return self._request(provider, "discover", None, list_models)

    def route(self, modality, prompt="", *, media=None, mime_type=None, filename=None,
              history=(), use_text_fallback=False, function=None, audio_language=None):
        if modality == "audio":
            if function or use_text_fallback or not media or mime_type not in AUDIO_TYPES:
                raise RouterError("Supply supported audio for transcription without text fallback or tools.")
            if len(media) > 10_000_000:
                raise RouterError("Audio must be 10 MB or smaller.")
            if audio_language not in (None, "ur", "en"):
                raise RouterError("Choose automatic, Urdu, or English transcription.")
            return self._transcribe(media, filename, mime_type, audio_language)
        if modality not in ("text", "image"):
            raise RouterError("Choose text, audio or image.")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
            raise RouterError(f"Enter a prompt of 1 to {MAX_PROMPT_CHARS} characters.")
        if modality == "image" and (not media or mime_type not in IMAGE_TYPES or len(media) > 4_000_000):
            raise RouterError("Supply a PNG, JPEG or WebP image of 4 MB or smaller.")
        messages = [{"role": role, "content": text[:450]} for role, text in history[-6:]
                    if role in ("user", "assistant") and isinstance(text, str) and text.strip()]
        if use_text_fallback:
            if modality != "text" or function:
                raise RouterError("Groq fallback is available only for plain text.")
            return self._groq_text(messages, prompt)
        return self._gemini_generate(messages, prompt, media if modality == "image" else None,
                                     mime_type, function)

    def _gemini_generate(self, messages, prompt, image, mime_type, function):
        contents = [types.Content(role="user" if m["role"] == "user" else "model",
                                  parts=[types.Part.from_text(text=m["content"])]) for m in messages]
        parts = [types.Part.from_text(text=prompt)]
        if image:
            parts.append(types.Part.from_bytes(data=image, mime_type=mime_type))
        contents.append(types.Content(role="user", parts=parts))
        config = {"max_output_tokens": self.max_tokens, "temperature": 0,
                  "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True)}
        if self.gemini_model.startswith("gemini-2.5-flash-lite"):
            config["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        if function:
            config["tools"] = [types.Tool(function_declarations=[function])]
            config["tool_config"] = types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode="ANY", allowed_function_names=[function.name]))

        def generate(client, event):
            result = client.models.generate_content(
                model=self.gemini_model, contents=contents, config=types.GenerateContentConfig(**config))
            self._gemini_usage(event, result)
            if function:
                calls = result.function_calls or []
                return [{"name": call.name, "arguments": call.args} for call in calls]
            return result.text or ""

        operation = "function_call" if function else ("image" if image else "text")
        return self._request("gemini", operation, self.gemini_model, generate)

    @staticmethod
    def _gemini_usage(event, result):
        usage = result.usage_metadata
        if usage:
            event.input_tokens = usage.prompt_token_count
            event.output_tokens = usage.candidates_token_count
            event.total_tokens = usage.total_token_count
            event.reasoning_tokens = usage.thoughts_token_count
        if result.model_version:
            event.model = result.model_version

    def support_turn(self, contents, instruction, declarations):
        """Return SDK content intact, including signatures needed by tool replies."""
        def generate(client, event):
            config = types.GenerateContentConfig(
                system_instruction=instruction, max_output_tokens=self.max_tokens, temperature=0,
                tools=[types.Tool(function_declarations=declarations)] if declarations else None,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )
            result = client.models.generate_content(
                model=self.gemini_model, contents=contents, config=config)
            self._gemini_usage(event, result)
            if not result.candidates or not result.candidates[0].content or not result.candidates[0].content.parts:
                raise RouterError("Gemini returned no usable content.")
            return result.candidates[0].content

        return self._request("gemini", "support_turn", self.gemini_model, generate)

    def _groq_text(self, messages, prompt):
        def generate(client, event):
            result = client.chat.completions.create(
                model=self.fallback_model, messages=[*messages, {"role": "user", "content": prompt}],
                max_completion_tokens=self.max_tokens,
                **({"reasoning_effort": "low"} if self.fallback_model.startswith("openai/gpt-oss-") else {}))
            event.model = result.model
            if result.usage:
                event.input_tokens = result.usage.prompt_tokens
                event.output_tokens = result.usage.completion_tokens
                event.total_tokens = result.usage.total_tokens
                details = result.usage.completion_tokens_details
                event.reasoning_tokens = details.reasoning_tokens if details else None
            return result.choices[0].message.content or ""

        return self._request("groq", "text_fallback", self.fallback_model, generate)

    def _transcribe(self, data, filename, mime_type, language=None):
        def transcribe(client, event):
            result = client.audio.transcriptions.create(
                model=self.audio_model, file=(filename or "audio", data, mime_type),
                temperature=0, response_format="verbose_json",
                **({"language": language} if language else {}))
            event.audio_seconds = getattr(result, "duration", None)
            return result.text

        return self._request("groq", "transcription", self.audio_model, transcribe)
