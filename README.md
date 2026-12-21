# Tutor harness

A subject-agnostic tutoring engine. A student works a problem on paper, sends a
photo, and presses **Hint**. The engine reads the page, finds the first thing
that's missing or wrong, and gives the smallest useful nudge, never the answer.
Each extra press on the same gap climbs one rung of a 4-rung ladder
(ask a question → point to the area → name the concept → show the missing piece).

The first topic is a block sliding down a rough ramp. The whiteboard surface
comes later; for now the surface is a plain chat with photo upload.

## Run it

The default model provider is **Azure OpenAI**. Claude is still supported.

```bash
pip install -r requirements.txt

# Azure OpenAI (default)
export AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com
export AZURE_OPENAI_API_KEY=...
export TUTOR_MODEL=<your deployment name>   # default: gpt-5.1

uvicorn tutor.server:app --reload
```

Use a vision-capable deployment that supports structured outputs (gpt-5.1,
gpt-5, gpt-4.1, gpt-4o, ...). Reading handwriting is the hardest job here,
so start with the strongest model you can deploy.

To use Claude instead: `export TUTOR_PROVIDER=claude ANTHROPIC_API_KEY=sk-ant-...`
(`TUTOR_MODEL` then defaults to `claude-opus-5-5`). On many Linux machines the
`ant` command is Apache Ant, not Anthropic's CLI, so use the API key.

Open http://localhost:8000, attach a photo of your working (or one of the
drawings in `samples/`), and press Hint. Open **What I read** under a reply to
see the transcription and which steps passed.

Tests (no model calls): `pytest`

Other settings: `TUTOR_PACK` (default `ramp_friction`), `TUTOR_PHRASER=template`
to skip the rewording call and use the pack's hint text verbatim,
`TUTOR_PHRASER_MODEL` for a cheaper rewording deployment (Azure),
`TUTOR_READER_EFFORT` / `TUTOR_PHRASER_EFFORT` (`low`/`medium`/`high`, Azure
reasoning models only), `TUTOR_DATA` for where learner files are kept.

## How a hint is made

```
photo ──► Reader (model)       transcribes the page into BoardReading:
                               force arrows (kind, direction, label) and the
                               student's expressions as LaTeX + sympy, each
                               with a confidence. It does not judge.
      ──► Checker (code)       walks the topic pack's steps in order and
                               compares with sympy. First step missing/wrong
                               = the gap. Shaky read (< 0.6) → ask, don't correct.
      ──► Ladder (code)        same gap as last press → next rung; new gap → rung 1.
      ──► Phraser (model)      rewords the pack's hint for that rung. Guarded:
                               if it adds maths, the pack's text is used instead.
      ──► reply in chat
      ──► Learner model        BKT mastery per concept, updated in the background
                               after the reply. Hinted steps count for less.
```

The model never decides whether the student is right. That's the checker's job,
using the topic pack.

## Topic packs

`tutor/packs/ramp_friction.yaml` is the only file that knows any physics. It lists:

- **observe**: what the reader should look for (force kinds, directions, which
  expressions to transcribe) and the symbol names to use.
- **steps**: the solution in order, how to check each step, and 4 hint rungs
  for "missing" and 4 for "wrong".
- **misconceptions**: common mistakes (normal force = mg, sin/cos swapped,
  friction pointing down the slope, a "force of motion" arrow, ...), the
  pattern that reveals each one, and its own 4 hint rungs.

A new topic, or a new subject, is a new pack file. The engine doesn't change.

## Layout

```
tutor/
  schemas.py     contracts: BoardReading, TutorAction, Pack
  checker.py     deterministic step/misconception checking (sympy)
  engine.py      the loop + hint ladder + session state
  llm.py         reader (vision → structured output) and phraser,
                 for Azure OpenAI and Claude
  learner.py     per-concept mastery (BKT), saved as JSON per learner
  server.py      FastAPI chat backend
  static/        chat page
  packs/         topic packs
tests/           sample board readings → expected first gap and rung
samples/         drawn sample pages to try (scripts/make_samples.py)
```

## Not done yet

- Whiteboard surface (tldraw), which will send BoardReading straight from
  snap-able arrows instead of a photo.
- A second, non-physics pack to prove the engine stays generic.
- Pack variants (block pushed up the ramp, block at rest).
