# YouTube Dub WebUI

This tool turns a single-speaker English YouTube video into a Chinese dubbed
video using:

- `yt-dlp` for download
- `demucs` for vocal/background separation
- `Whisper` for English transcription
- `Moonshot Kimi` for concise dubbing translation
- `OmniVoice` for Chinese voice cloning
- `ffmpeg` for remixing and remuxing

## Start

Two supported ways to start the UI:

### Option A: Start The Dubbing UI Directly

From the repository root:

```bash
uv sync
uv run omnivoice-youtube-dub-demo --ip 127.0.0.1 --port 7860
```

Then open:

```text
http://127.0.0.1:7860
```

Use this mode if you want the fastest path into the review UI.

If the requested port is already occupied, Gradio may auto-select another local
port. In that case, open the port shown in the startup log.

### Option B: Start Through The Launcher

From the repository root:

```bash
uv sync
uv run omnivoice-youtube-dub-launcher --ip 127.0.0.1 --port 7864
```

Open:

```text
http://127.0.0.1:7864
```

Then use the launcher to start the dubbing UI. The default UI port in the
launcher is `7863`, but you can change it before clicking `Start YouTube Dub
UI`.

Use the launcher if you want a control panel that can start, stop, and inspect
managed UI services.

## Windows `.venv` Example

If you already have `.venv` prepared and prefer explicit commands:

```powershell
.\.venv\Scripts\python.exe -m omnivoice.cli.youtube_dub_demo --ip 127.0.0.1 --port 7860
```

Or for the launcher:

```powershell
.\.venv\Scripts\python.exe -m omnivoice.cli.youtube_dub_launcher --ip 127.0.0.1 --port 7864
```
## Cache Locations

New runs now default to `G:` instead of `C:` for these cache types:

- Gradio upload temp: `G:\github\omnivoice\local\cache\gradio`
- Whisper cache: `G:\github\omnivoice\local\cache\whisper`
- Hugging Face / OmniVoice cache: `G:\huggingface_cache`
- Torch cache: `G:\huggingface_cache\torch`

This avoids new uploads and model downloads accumulating under the user cache on
`C:`.

## Old C Drive Cache Cleanup

To avoid re-downloading, use this order:

1. Stop the old UI process.
2. Start the UI once with the new code so it reads caches from `G:`.
3. Confirm the app can still build and render normally.
4. Only then delete the old cache folders on `C:` if you still want to free space.

Typical old cache folders:

- `C:\Users\Administrator\.cache\huggingface`
- `C:\Users\Administrator\.cache\torch`
- `C:\Users\Administrator\.cache\whisper`
- `C:\Users\Administrator\AppData\Local\Temp\gradio`

## Restart

If the UI looks stale, the most reliable restart sequence is:

1. Close the old browser tab.
2. Stop the old UI process or stop it from the launcher.
3. Start the UI again with a fixed port, for example `7860`.
4. Open a fresh tab instead of reusing an old error page.
5. If the page still looks old, force-refresh with `Ctrl+F5`.

If a port is occupied, either:

- stop the old process first
- or start the new UI on a different port

## Required Runtime Tools

- `ffmpeg`
- `demucs`
- Moonshot API key

`yt-dlp`, `openai-whisper`, and `openai` are now declared in `pyproject.toml`.

## Workflow

1. Start the UI and open the local address shown in the terminal or launcher.
2. Enter the target YouTube URL, or pick a local video file / local video path.
3. Provide a reference voice before preview or final render:
   - recommended: upload a local WAV / MP3 / video clip in `Reference Audio Upload`
   - optional: paste a `Reference Voice URL`
4. Enter your Moonshot API key.
5. Click `1. Generate Draft For Review`.
6. By default the UI will first check the local draft database:
   - if the same source video and draft settings already exist, it loads that review job directly
   - otherwise it generates a new draft and records it in the local database
7. In the review workspace:
   - `Auto-approve safe segments` is enabled by default, so all non-blocking lines are approved automatically
   - compare English source lines vs. LLM Chinese draft
   - inspect estimated TTS duration and fit ratio
   - adjust subtitle text, start time, and end time
   - preview the original source clip and render a Chinese preview line
   - use `Focus Next Issue` to jump to the next blocking or unapproved segment
   - use `Auto Approve All Safe Segments` if you want to re-run that approval pass manually
7. Watch the render gate card in the review area:
   - if it says `Render is blocked`, fix the listed segments first
   - if it says `Ready to render`, proceed to the final section
8. Check `I confirmed the reviewed translation and timeline`.
9. Click `2. Render Final Dubbed Video`.

## Final Render Rules

Final render is gated by review quality, not just by clicking the button.

The render will be blocked when either of these is true:

- at least one segment is still not approved
- at least one segment still has a blocking timing warning

With `Auto-approve safe segments` enabled, the UI will automatically approve all
non-blocking segments after draft load and again right before final render. In
practice, that means the remaining blockers are usually only the segments with
real timing issues.

Typical blocking warning:

- `译文预计超出时间窗`

Typical fixes:

- shorten the Chinese translation
- extend the subtitle end time slightly
- re-render the line preview and re-check the fit ratio

The UI now surfaces these reasons in the review summary and final render log so
you do not have to infer them from Gradio output placeholders.

The UI can remember the Moonshot API key locally in:

```text
local/youtube_dub/ui_config.json
```

Saved review drafts are indexed in the local database:

```text
local/youtube_dub/review_drafts.sqlite3
```

The cache match is based on:

- the source video identity
- draft-related settings such as `Moonshot Model`, `Whisper Model`,
  `Source Clip Limit`, and `Segment Limit`

If you want to ignore the saved draft and regenerate from scratch, uncheck
`Reuse saved review draft from local database` before clicking generate.

Outputs are written under:

```text
local/youtube_dub/jobs/<job-name>/
```

Each job stores:

- downloaded source media
- Demucs stems
- English source SRT
- Chinese draft review SRT
- review metadata / review JSON
- rendered Chinese WAV segments
- final dubbed WAV
- final dubbed MP4
- Chinese SRT
- job metadata JSON

## Notes

- The current implementation is tuned for **single-speaker** English videos.
- English source transcription can still use the `.en` Whisper models, while
  reference voice transcription now automatically switches to a multilingual
  Whisper model so Chinese reference audio does not get mis-transcribed as
  English prompt text.
- Background music is preserved by remixing against Demucs `no_vocals.wav`.
- Final render is gated by the review stage: every line must be approved, and
  blocking timing warnings must be cleared first.
- Local reference audio is more reliable than a YouTube reference URL.
- If a reference YouTube URL fails with a `not a bot` or `cookies-from-browser`
  message, YouTube blocked automated access for that URL. Upload a local
  reference audio file instead, or configure `yt-dlp` cookies manually.
- When you change the reference voice, the app now invalidates the old cached
  reference clip automatically and rebuilds the voice prompt from the new
  source.
- The launcher only manages child services it started itself. "Stop all
  services" means all managed child services, not the launcher process.
- If you see a generic Gradio `错误` on the video or audio output widgets, the
  real reason is usually written in `Final Job Summary` or `Final Render Log`.

