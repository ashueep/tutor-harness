import io
import json

import httpx
import openai
from PIL import Image

from tutor.checker import load_pack
from tutor.llm import AzureOpenAIPhraser, AzureOpenAIReader, azure_client

PACK = load_pack("ramp_friction")
READING = {"readable": True, "objects": [{"kind": "normal", "direction": "perpendicular_out", "label": "N",
           "confidence": 0.9, "note": ""}], "expressions": [], "other_work_latex": [], "summary": "FBD with N."}


def fake_client(seen, reply_text):
    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 0, "model": "gpt-5.1",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": reply_text, "refusal": None}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })
    return openai.OpenAI(base_url="https://example.openai.azure.com/openai/v1/", api_key="k",
                         http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def png():
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), "white").save(buf, "PNG")
    return buf.getvalue()


def test_reader_sends_image_and_schema(monkeypatch):
    seen = {}
    reading = AzureOpenAIReader(fake_client(seen, json.dumps(READING)), "my-deploy").read(PACK, png(), "the arrow is N")
    assert reading.objects[0].kind == "normal"
    body = seen["body"]
    assert seen["url"].endswith("/openai/v1/chat/completions") and body["model"] == "my-deploy"
    assert body["response_format"]["type"] == "json_schema"
    image_part = body["messages"][1]["content"][0]
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "the arrow is N" in body["messages"][1]["content"][1]["text"]


def test_phraser_guard_falls_back_to_pack_text():
    template = "There is a normal force from the ramp. Which way does a surface push?"
    assert AzureOpenAIPhraser(fake_client({}, "The ramp pushes too. Which way?"), "d").phrase(PACK, template, 3, "") \
        == "The ramp pushes too. Which way?"
    assert AzureOpenAIPhraser(fake_client({}, "N = mg cos θ, perpendicular."), "d").phrase(PACK, template, 3, "") == template


def test_endpoint_normalised(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://res.openai.azure.com/")
    assert str(azure_client().base_url) == "https://res.openai.azure.com/openai/v1/"
