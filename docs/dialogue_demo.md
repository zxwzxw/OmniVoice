# Dual-Speaker Dialogue Demo

This page documents the two-speaker JSON dialogue web UI added on top of OmniVoice.

The tool is intended for scripts that already contain dialogue lines in the form:

```text
Speaker 1: ...
Speaker 2: ...
```

It loads one JSON file, two reference voices, and renders a single mixed WAV.

## What It Does

- Uses **voice cloning** for both speakers
- Reads either `expressive_dialogue` or `clean_dialogue` from the input JSON
- Falls back to `clean_dialogue` if `expressive_dialogue` is missing or empty
- Mixes all generated lines into one final audio file
- Saves a matching transcript alongside the WAV

The UI also includes a **Natural Dialogue Mode** that makes the result less mechanical by:

- splitting long lines into smaller clauses (with emotion tags propagated to every sub-clause)
- using dynamic pauses with random jitter instead of one fixed gap
- allowing short interjections to overlap slightly, with the previous speaker ducked in the overlap zone
- lowering backchannel volume automatically (backchannels like "嗯" / "好" are naturally quieter)
- applying per-clause speed variation (slightly faster start, trailing-off end)
- crossfading sub-clause boundaries and filling pauses with a low-level noise floor for acoustic continuity
- using an adaptive silence-trimming threshold (gentler for whisper lines)
- injecting synthetic breath sounds before long turns (~60% probability) to fill gaps naturally
- emotional momentum: carrying energy level from one turn to the next so excitement or calm propagates between speakers
- mid-turn backchannel embedding: short listener responses (e.g. "嗯") can be placed *inside* a long turn's clause pauses instead of only between turns
- trimming edge silence and matching line loudness before mixing

## Start

From the repository root:

```bash
uv sync
uv run omnivoice-dialogue-demo --ip 127.0.0.1 --port 8002
```

Open:

```text
http://127.0.0.1:8002
```

You can also choose a custom output directory:

```bash
uv run omnivoice-dialogue-demo \
  --ip 127.0.0.1 \
  --port 8002 \
  --output-dir local/dialogue_outputs
```

## Input JSON

The tool expects a JSON file that contains at least one of these fields:

- `expressive_dialogue`
- `clean_dialogue`

Example:

```json
{
  "generated_at": "2026-04-03 13:15:59",
  "clean_dialogue": "Speaker 1: Hello\\nSpeaker 2: Hi",
  "expressive_dialogue": "Speaker 1: (Excited) Hello\\nSpeaker 2: Hi"
}
```

Only `Speaker 1` and `Speaker 2` are supported.

## Reference Audio

Upload:

- one reference file for `Speaker 1`
- one reference file for `Speaker 2`

Optional:

- `Speaker 1 Reference Text`
- `Speaker 2 Reference Text`

If reference text is left empty, the app uses Whisper ASR to transcribe the reference audio automatically.

Short, clean reference clips usually work best:

- 3 to 15 seconds
- little background noise
- no music bed
- one speaker only

## Render Controls

- `Script Source`
  Choose whether to prefer `expressive_dialogue` or `clean_dialogue`
- `Map Supported Cues`
  Maps cues such as `惊讶`, `追问`, `小声`, `兴奋`, `急切`, `犹豫`, `低沉`, `温柔`, `严肃`, `轻松` into the closest supported OmniVoice controls (tags, instruct, speed)
- `Language`
  Sets the target spoken language for all lines
- `Inference Steps`
  Lower is faster, higher may improve quality
- `Guidance Scale`
  Standard OmniVoice CFG control
- `Natural Dialogue Mode`
  Enables clause splitting, dynamic pauses, short-reply overlap, and louder/more cohesive line mixing
- `Base Gap Between Lines (ms)`
  Base pause before natural timing adjustments are applied
- `Short Reply Overlap (ms)`
  Allows short backchannels such as “嗯”, “好”, or “冲” to overlap slightly
- `Preprocess Reference Audio`
  Trims and cleans the reference voice prompt
- `Postprocess Output Audio`
  Removes excessive silence inside each generated line before final mixing
- `Sampling Temperature`
  Controls token-level randomness during generation. Small positive values (0.1–0.3) add subtle tonal variation across takes; 0 is fully deterministic
- `Stereo Panning`
  Separates speakers spatially — Speaker 1 slightly left, Speaker 2 slightly right. Set to 0 for mono output
- `Room Reverb`
  Adds a shared early-reflection reverb so both speakers sound co-located in the same acoustic space. 0 = completely dry

## Output

Each render writes:

- `*.wav` final mixed audio
- `*.txt` transcript file
- a temporary `*_assets/` folder that stores safe copies of the reference files

By default, files are written under:

```text
local/dialogue_outputs
```

## Notes

- This is still a **line-by-line TTS renderer**, not a native multi-speaker dialogue model.
- `expressive_dialogue` support here means the app prefers that field and maps some cues into supported controls. It does **not** load a separate OmniVoice checkpoint named `expressive_dialogue`.
- If you want more realistic turn-taking, use the same speaker across multiple clean reference clips with different moods and render shorter lines.
- Natural Dialogue Mode adds random timing jitter, breath sounds, and mid-turn backchannels, so identical inputs may produce slightly different results on each render. Set Sampling Temperature to 0 and disable Natural Dialogue Mode for fully deterministic output.
- Stereo Panning produces a 2-channel WAV. Set to 0 if your downstream pipeline requires mono.
