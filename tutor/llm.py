"""The model providers, and the two simplest uses: a one-look reader and the hint phraser.

Two providers: Azure OpenAI (default) and Claude. Pick with TUTOR_PROVIDER.

The model never decides whether the student is right. The reader only
transcribes; the checker (checker.py) decides; the phraser only rewords a hint
the pack already wrote, and is guarded so it can't add the answer.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Protocol

import anthropic
import openai
from PIL import Image, ImageOps

from .answerer import Answerer, ModelAnswerer
from .schemas import BoardReading, Pack
from .staged_reader import StagedReader, as_data_url

CLAUDE_MODEL = "claude-opus-5-5"
AZURE_DEFAULT_DEPLOYMENT = "gpt-5.1"
MODEL = os.environ.get("TUTOR_MODEL", CLAUDE_MODEL)  # Claude model id
FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_EDGE = 1568  # long edge in px; larger photos are downscaled before sending


class ModelRefused(RuntimeError):
    pass


# Errors a provider call can raise that the server turns into a friendly message.
PROVIDER_ERRORS = (anthropic.APIError, openai.APIError, ModelRefused)
AUTH_ERRORS = (anthropic.AuthenticationError, openai.AuthenticationError)


def prepare_image(data: bytes) -> tuple[str, str]:
    """Fix phone rotation, downscale, and re-encode as JPEG. Returns (media_type, base64)."""
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    img = img.convert("RGB")
    img.thumbnail((MAX_EDGE, MAX_EDGE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "image/jpeg", base64.standard_b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- reader


class Reader(Protocol):
    def read(self, pack: Pack, image: bytes, student_text: str = "") -> BoardReading: ...


def reader_system_prompt(pack: Pack) -> str:
    o = pack.observe
    kinds = "\n".join(f"  - {k}: {v}" for k, v in o.objects["kinds"].items())
    dirs = "\n".join(f"  - {k}: {v}" for k, v in o.objects["directions"].items())
    exprs = "\n".join(f"  - {k}: {v}" for k, v in o.expressions.items())
    syms = "\n".join(f"  - {k}: {v}" for k, v in pack.symbols.items())
    return f"""You read photos of a student's handwritten working and transcribe it into a fixed structure. You are the eyes of a tutor, not the tutor: do not judge, correct, complete or solve anything. Record what is on the page, mistakes included, exactly as the student meant it.

The problem the student is working on:
{pack.problem}

Objects to record ({o.objects["what"]}). For each one give its kind, direction and the label as written.
Kinds:
{kinds}
Directions:
{dirs}

Expressions to record, only if the student wrote them. Skip any the student has not written; never fill one in yourself.
{exprs}
For each expression give the LaTeX of what the student wrote, and the same thing in sympy syntax using only these symbol names (map the student's notation onto them, e.g. F_N or R to N, f_k or F_f to f, θ to theta, μ to mu):
{syms}

Confidence: 1.0 means unambiguous. Use below 0.6 when the handwriting, the arrow's direction or which force a label means is genuinely unclear, so the tutor asks the student instead of correcting them. If the image is not student working, set readable to false."""


class ClaudeReader:
    def __init__(self, client: anthropic.Anthropic | None = None, model: str = MODEL):
        self.client = client or anthropic.Anthropic()
        self.model = model

    def read(self, pack: Pack, image: bytes, student_text: str = "") -> BoardReading:
        media_type, data = prepare_image(image)
        content = [
            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}},
            {"type": "text", "text": "Transcribe this student's working."
             + (f"\nThe student also said: {student_text}" if student_text else "")},
        ]
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=16000,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            output_config={"effort": "high"},
            system=[{"type": "text", "text": reader_system_prompt(pack), "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": content}],
            output_format=BoardReading,
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise ModelRefused(f"Reader got no reading (stop_reason={response.stop_reason})")
        return response.parsed_output


class ClaudeAsker:
    """One structured call to Claude, with or without an image."""

    def __init__(self, client: anthropic.Anthropic | None = None, model: str = MODEL):
        self.client = client or anthropic.Anthropic()
        self.model = model

    def ask(self, system, schema, text="", image=None):
        content = [{"type": "text", "text": text or "Here is the photo."}]
        if image is not None:
            data = base64.standard_b64encode(image).decode()
            content.insert(0, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
        response = self.client.beta.messages.parse(
            model=self.model, max_tokens=8000, betas=[FALLBACK_BETA], fallbacks="default",
            output_config={"effort": "medium"}, system=system,
            messages=[{"role": "user", "content": content}], output_format=schema)
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise ModelRefused(f"No answer (stop_reason={response.stop_reason})")
        return response.parsed_output


# ---------------------------------------------------------------- phraser


class Phraser(Protocol):
    def phrase(self, pack: Pack, template: str, rung: int, context: str) -> str: ...


class TemplatePhraser:
    """Uses the pack's hint text as written. No model call."""

    def phrase(self, pack: Pack, template: str, rung: int, context: str) -> str:
        return template


PHRASER_SYSTEM = """You are a patient tutor giving a student a small nudge. You get a hint that has already been chosen, and you reword it so it sounds natural and fits what this student wrote.

Rules:
- Keep the hint's meaning and keep it exactly as strong. Do not add any fact, term, direction, formula or step that the hint doesn't already contain.
- Never write an equation, an expression, a value or the answer.
- One or two short sentences, spoken directly to the student. No preamble, no praise padding.
- Reply with the reworded hint only."""

_MATH_TOKENS = ("=", "sin", "cos", "tan", "μ", "mu ", "θ", "theta", "√", "swap", "switch", "mixed up", "other way", "opposite", "adjacent")


def safe_rewording(template: str, candidate: str) -> bool:
    """Reject rewordings that add maths the template didn't have, or ramble."""
    if not candidate or len(candidate) > max(320, 2 * len(template)):
        return False
    lower_t, lower_c = template.lower(), candidate.lower()
    return all(tok in lower_t or tok not in lower_c for tok in _MATH_TOKENS)


class ClaudePhraser:
    def __init__(self, client: anthropic.Anthropic | None = None, model: str = MODEL):
        self.client = client or anthropic.Anthropic()
        self.model = model

    def phrase(self, pack: Pack, template: str, rung: int, context: str) -> str:
        prompt = json.dumps({"problem": pack.problem, "student_work": context, "hint": template, "rung": rung}, ensure_ascii=False)
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=2000,
                betas=[FALLBACK_BETA],
                fallbacks="default",
                output_config={"effort": "low"},
                system=PHRASER_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )
        except anthropic.APIError:
            return template  # the pack's own wording is always a safe answer
        if response.stop_reason == "refusal":
            return template
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        text = re.sub(r"^[\"']|[\"']$", "", text)
        return text if safe_rewording(template, text) else template


# ---------------------------------------------------------------- Azure OpenAI


def azure_client() -> openai.OpenAI:
    """Azure OpenAI through its v1 endpoint (no api-version needed).

    AZURE_OPENAI_ENDPOINT: https://<resource>.openai.azure.com
    AZURE_OPENAI_API_KEY:  a key for that resource
    """
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")
    if not endpoint.endswith("/openai/v1"):
        endpoint += "/openai/v1"
    return openai.OpenAI(base_url=endpoint + "/", api_key=os.environ["AZURE_OPENAI_API_KEY"])


def _reasoning_args(effort_env: str) -> dict:
    # reasoning_effort only works on reasoning models (gpt-5.x, o-series);
    # leave it unset for gpt-4.1 / gpt-4o deployments.
    effort = os.environ.get(effort_env)
    return {"reasoning_effort": effort} if effort else {}


class AzureOpenAIAsker:
    """One structured call to the deployment, with or without an image."""

    def __init__(self, client: openai.OpenAI | None = None, deployment: str | None = None):
        self.client = client or azure_client()
        self.deployment = deployment or os.environ.get("TUTOR_MODEL", AZURE_DEFAULT_DEPLOYMENT)
        self._sampling = {"temperature": 0}

    def ask(self, system, schema, text="", image=None):
        content = [{"type": "text", "text": text or "Here is the photo."}]
        if image is not None:
            content.insert(0, {"type": "image_url", "image_url": {"url": as_data_url(image), "detail": "high"}})
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        try:
            completion = self._call(messages, schema)
        except openai.BadRequestError as e:
            if not self._sampling or "temperature" not in str(e):
                raise
            self._sampling = {}  # reasoning models don't take a temperature
            completion = self._call(messages, schema)
        message = completion.choices[0].message
        if message.refusal or message.parsed is None:
            raise ModelRefused(f"No answer ({message.refusal or completion.choices[0].finish_reason})")
        return message.parsed

    def _call(self, messages, schema):
        return self.client.chat.completions.parse(
            model=self.deployment, max_completion_tokens=8000, messages=messages, response_format=schema,
            **self._sampling, **_reasoning_args("TUTOR_READER_EFFORT"))


class AzureOpenAIReader:
    """Reads the whole page in one look. Fine for strong vision models only."""

    def __init__(self, client: openai.OpenAI | None = None, deployment: str | None = None):
        self.client = client or azure_client()
        self.deployment = deployment or os.environ.get("TUTOR_MODEL", AZURE_DEFAULT_DEPLOYMENT)

    def read(self, pack: Pack, image: bytes, student_text: str = "") -> BoardReading:
        media_type, data = prepare_image(image)
        content = [
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}", "detail": "high"}},
            {"type": "text", "text": "Transcribe this student's working."
             + (f"\nThe student also said: {student_text}" if student_text else "")},
        ]
        completion = self.client.chat.completions.parse(
            model=self.deployment,
            max_completion_tokens=16000,
            **_reasoning_args("TUTOR_READER_EFFORT"),
            messages=[
                {"role": "system", "content": reader_system_prompt(pack)},
                {"role": "user", "content": content},
            ],
            response_format=BoardReading,
        )
        message = completion.choices[0].message
        if message.refusal or message.parsed is None:
            raise ModelRefused(f"Reader got no reading ({message.refusal or completion.choices[0].finish_reason})")
        return message.parsed


class AzureOpenAIPhraser:
    def __init__(self, client: openai.OpenAI | None = None, deployment: str | None = None):
        self.client = client or azure_client()
        self.deployment = deployment or os.environ.get(
            "TUTOR_PHRASER_MODEL", os.environ.get("TUTOR_MODEL", AZURE_DEFAULT_DEPLOYMENT))

    def phrase(self, pack: Pack, template: str, rung: int, context: str) -> str:
        prompt = json.dumps({"problem": pack.problem, "student_work": context, "hint": template, "rung": rung}, ensure_ascii=False)
        try:
            completion = self.client.chat.completions.create(
                model=self.deployment,
                max_completion_tokens=2000,
                **_reasoning_args("TUTOR_PHRASER_EFFORT"),
                messages=[{"role": "system", "content": PHRASER_SYSTEM}, {"role": "user", "content": prompt}],
            )
        except openai.APIError:
            return template
        text = (completion.choices[0].message.content or "").strip()
        text = re.sub(r"^[\"']|[\"']$", "", text)
        return text if safe_rewording(template, text) else template


# ---------------------------------------------------------------- choose


def make_provider(provider: str | None = None, phraser: str | None = None) -> tuple[Reader, Phraser, Answerer]:
    """TUTOR_PROVIDER: 'azure' (default) or 'claude'. TUTOR_PHRASER=model lets the
    model reword hints; by default the pack's own wording is used, which stays on point.
    TUTOR_READER: 'staged' (several small looks) or 'single' (one look, the default for Claude)."""
    provider = (provider or os.environ.get("TUTOR_PROVIDER", "azure")).lower()
    use_template = (phraser or os.environ.get("TUTOR_PHRASER", "template")) == "template"
    staged = os.environ.get("TUTOR_READER", "").lower()
    if provider == "claude":
        client = anthropic.Anthropic()
        asker = ClaudeAsker(client)
        reader = StagedReader(asker) if staged == "staged" else ClaudeReader(client)
        return reader, TemplatePhraser() if use_template else ClaudePhraser(client), ModelAnswerer(asker)
    if provider == "azure":
        client = azure_client()
        asker = AzureOpenAIAsker(client)
        reader = AzureOpenAIReader(client) if staged == "single" else StagedReader(asker)
        return reader, TemplatePhraser() if use_template else AzureOpenAIPhraser(client), ModelAnswerer(asker)
    raise ValueError(f"Unknown TUTOR_PROVIDER {provider!r}; use 'azure' or 'claude'")
