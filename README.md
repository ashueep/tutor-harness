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

**Traces.** Every conversation is saved under `data/traces/`, one folder per
session: `conversation.md` (the chat, what was read, the checks), `trace.jsonl`
(the same in full) and the photos, without their location data. `data/` is
git-ignored.

Other settings: `TUTOR_PACK` (default `ramp_friction`), `TUTOR_PHRASER=model`
to let the model reword hints (by default the pack's text is used verbatim),
`TUTOR_READER=single` to read a page in one look instead of several (`staged`,
the default on Azure; Claude defaults to `single`),
`TUTOR_PHRASER_MODEL` for a cheaper rewording deployment (Azure),
`TUTOR_READER_EFFORT` / `TUTOR_PHRASER_EFFORT` (`low`/`medium`/`high`, Azure
reasoning models only), `TUTOR_DATA` for where learner files are kept.

## How a hint is made

```
photo ──► Reader (model+code)  several small looks at the photo, none told the
                               physics, so it copies the page and not the
                               textbook: copy the lines, find the drawing, zoom
                               in, ask where each arrowhead is. Code combines
                               those into ramp directions. Result: BoardReading
                               (arrows and expressions, each with a confidence).
      ──► Checker (code)       walks the topic pack's steps in order and
                               compares with sympy. First step missing/wrong
                               = the gap. Shaky read (< 0.6) → ask, don't correct.
      ──► Ladder (code)        each gap has its own rung; every press goes one up.
      ──► Phraser              the pack's hint for that rung (optionally reworded).
      ──► reply in chat
      ──► Learner model        BKT mastery per concept, updated in the background
                               after the reply. Hinted steps count for less.
```

When the student types a reply instead of sending a new photo, the photo is not
read again and the ladder doesn't move. The **Answerer** (model) replies using the
checker's verdict: it responds to what they said, then moves them on.

- A mistaken belief listed in the pack ("x always gets cos") gets the pack's explanation.
- Once their words show they have found the fix, it confirms it and explains why.
- Until then a guard drops any sentence that gives the fix away. Dropped sentences
  are kept in the trace.
- No question is asked twice, even reworded.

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
  staged_reader.py  reads the photo in small steps
  drawing.py     combines the looks at the drawing into arrow directions
  answerer.py    replies to the student, and the guard on those replies
  trace.py       saves each conversation under data/traces
  llm.py         Azure OpenAI and Claude calls, one-look reader, phraser
  learner.py     per-concept mastery (BKT), saved as JSON per learner
  server.py      FastAPI chat backend
  static/        chat page
  packs/         topic packs
tests/           sample board readings → expected first gap and rung
samples/         drawn sample pages to try (scripts/make_samples.py)
```

## Not done yet

- An N arrow drawn straight up, instead of perpendicular to the ramp, is read as
  perpendicular: the model can't tell the two apart reliably.
- Whiteboard surface (tldraw), which will send BoardReading straight from
  snap-able arrows instead of a photo.
- A second, non-physics pack to prove the engine stays generic.
- Pack variants (block pushed up the ramp, block at rest).
