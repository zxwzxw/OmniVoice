#!/usr/bin/env python3
# Copyright    2026  Xiaomi Corp.        (authors:  OpenAI)
#
# See ../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end YouTube dubbing pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
from typing import Callable, Optional, Sequence
from urllib.parse import parse_qs, urlparse
import uuid

from pydub import AudioSegment
import torch
import torchaudio
import yt_dlp

from omnivoice.utils.cache_paths import configure_local_cache_env

configure_local_cache_env(__file__)

from omnivoice import OmniVoice, OmniVoiceGenerationConfig
from omnivoice.utils.moonshot import MoonshotTranslator
from omnivoice.utils.subtitles import (
    SubtitleSegment,
    has_blocking_warnings,
    load_segments_json,
    refresh_segments_analysis,
    warning_summary,
    write_segments_json,
    write_srt,
)

logger = logging.getLogger(__name__)

# Emotion cue → (speed_factor, instruct_override)
# Speed factors mirror dialogue.py _SPEED_BY_CUE; instruct only set for whisper.
_EMOTION_CUE_PARAMS: dict[str, tuple[float, str | None]] = {
    "兴奋":  (1.02, None),
    "强调":  (1.01, None),
    "追问":  (0.99, None),
    "调侃":  (1.01, None),
    "惊讶":  (1.00, None),
    "小声":  (0.96, "whisper"),
    "耳语":  (0.96, "whisper"),
    "低沉":  (0.97, None),
    "温柔":  (0.97, None),
    "急切":  (1.03, None),
    "犹豫":  (0.95, None),
    "严肃":  (0.98, None),
    "轻松":  (1.01, None),
}

EMOTION_CUE_CHOICES = [""] + list(_EMOTION_CUE_PARAMS.keys())

DEFAULT_REFERENCE_URL = "https://www.youtube.com/watch?v=D4XTefP3Lsc"
DEFAULT_OUTPUT_ROOT = Path("local/youtube_dub/jobs")
DEFAULT_REVIEW_CACHE_DB = "review_drafts.sqlite3"
RENDER_AUDIO_VERSION = "continuity-v2"
_WHISPER_MODELS: dict[str, object] = {}
_WHISPER_MODEL_MAX_CACHED = 2  # Keep at most this many Whisper models in memory at once


def get_best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def runtime_probe() -> dict[str, str]:
    return {
        "ffmpeg": "OK" if shutil.which("ffmpeg") else "MISSING",
        "yt_dlp": "OK" if shutil.which("yt-dlp") else "MISSING",
        "demucs": "OK" if shutil.which("demucs") else "MISSING",
    }


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^\w\-\.]+", "_", value, flags=re.UNICODE)
    cleaned = cleaned.strip("._")
    return cleaned[:80] or "item"


def _find_download(prefix: Path, preferred_suffixes: Sequence[str]) -> Path:
    candidates = sorted(prefix.parent.glob(f"{prefix.name}.*"))
    candidates = [
        path for path in candidates if path.suffix.lower() not in {".part", ".ytdl"}
    ]
    if not candidates:
        raise FileNotFoundError(f"No downloaded file found for prefix {prefix}.")

    for suffix in preferred_suffixes:
        for candidate in candidates:
            if candidate.suffix.lower() == suffix.lower():
                return candidate
    return candidates[0]


def _run_command(
    args: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict | None = None,
) -> subprocess.CompletedProcess:
    logger.info("Running command: %s", " ".join(args))
    result = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Command failed with exit code "
            f"{result.returncode}: {' '.join(args)}\n{result.stderr.strip()}"
        )
    return result


def _download_youtube(
    url: str,
    output_dir: Path,
    *,
    prefix: str,
    audio_only: bool,
) -> tuple[dict, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(output_dir / f"{prefix}.%(ext)s")
    ydl_opts = {
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    if audio_only:
        ydl_opts["format"] = "bestaudio/best"
    else:
        ydl_opts["format"] = "bv*[height<=720]+ba/b[height<=720]/best[height<=720]"
        ydl_opts["merge_output_format"] = "mp4"

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    path = _find_download(
        output_dir / prefix,
        preferred_suffixes=(".mp4", ".m4a", ".webm", ".mp3", ".wav"),
    )
    return info, path


def _extract_audio(
    input_path: Path,
    output_path: Path,
    *,
    sample_rate: int = 48_000,
    start_seconds: float | None = None,
    duration_seconds: float | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    args = ["ffmpeg", "-y"]
    if start_seconds and start_seconds > 0:
        args.extend(["-ss", f"{start_seconds:.3f}"])
    args.extend(["-i", str(input_path)])
    if duration_seconds and duration_seconds > 0:
        args.extend(["-t", f"{duration_seconds:.3f}"])
    args.extend(
        [
            "-vn",
            "-ac",
            "2",
            "-ar",
            str(sample_rate),
            str(output_path),
        ]
    )
    _run_command(args)
    return output_path


def _separate_stems(audio_path: Path, output_dir: Path) -> tuple[Path, Path]:
    if not shutil.which("demucs"):
        raise RuntimeError("demucs is not installed or not on PATH.")

    demucs_out = output_dir / "demucs"
    demucs_out.mkdir(parents=True, exist_ok=True)
    _run_command(
        [
            "demucs",
            "--two-stems",
            "vocals",
            "-o",
            str(demucs_out),
            str(audio_path),
        ]
    )

    stem_root = demucs_out / "htdemucs" / audio_path.stem
    vocals = stem_root / "vocals.wav"
    accompaniment = stem_root / "no_vocals.wav"
    if not vocals.exists() or not accompaniment.exists():
        raise FileNotFoundError(
            f"Demucs output missing: {vocals} / {accompaniment}"
        )
    return vocals, accompaniment


def _load_whisper_model(name: str):
    import whisper

    whisper_cache = os.getenv("OMNIVOICE_WHISPER_CACHE", "").strip() or None
    if name not in _WHISPER_MODELS:
        # Evict the oldest entry when the cache is full (simple FIFO eviction)
        while len(_WHISPER_MODELS) >= _WHISPER_MODEL_MAX_CACHED:
            evict_key = next(iter(_WHISPER_MODELS))
            logger.info("Evicting cached Whisper model '%s' to free memory.", evict_key)
            del _WHISPER_MODELS[evict_key]
        _WHISPER_MODELS[name] = whisper.load_model(name, download_root=whisper_cache)
    return _WHISPER_MODELS[name]


def _reference_whisper_model_name(whisper_model_name: str) -> str:
    whisper_model_name = (whisper_model_name or "").strip()
    if whisper_model_name.endswith(".en"):
        return whisper_model_name[:-3]
    return whisper_model_name or "base"


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def merge_short_segments(
    segments: Sequence[SubtitleSegment],
    *,
    max_gap_seconds: float = 0.35,
    min_duration_seconds: float = 1.8,
    max_duration_seconds: float = 9.5,
    max_chars: int = 220,
) -> list[SubtitleSegment]:
    merged: list[SubtitleSegment] = []
    for segment in segments:
        # Skip degenerate segments with zero or reversed duration
        if segment.end_seconds <= segment.start_seconds:
            logger.warning(
                "Skipping degenerate segment #%d [%.3f–%.3f]: reversed or zero duration",
                segment.index, segment.start_seconds, segment.end_seconds,
            )
            continue

        if not merged:
            merged.append(segment)
            continue

        last = merged[-1]
        gap_seconds = segment.start_seconds - last.end_seconds
        combined_text = f"{last.text} {segment.text}".strip()
        combined_duration = segment.end_seconds - last.start_seconds
        should_merge = (
            gap_seconds <= max_gap_seconds
            and (
                last.duration_seconds < min_duration_seconds
                or segment.duration_seconds < min_duration_seconds
                or len(last.text) < 24
            )
            and combined_duration <= max_duration_seconds
            and len(combined_text) <= max_chars
        )
        if should_merge:
            merged[-1] = SubtitleSegment(
                index=last.index,
                start_seconds=last.start_seconds,
                end_seconds=segment.end_seconds,
                text=combined_text,
            )
            continue

        merged.append(segment)

    for index, segment in enumerate(merged, start=1):
        segment.index = index
    return merged


def _transcribe_audio(
    audio_path: Path,
    *,
    whisper_model_name: str,
    max_source_duration: float = 0.0,
    max_segments: int = 0,
) -> tuple[str, list[SubtitleSegment]]:
    whisper_model = _load_whisper_model(whisper_model_name)
    result = whisper_model.transcribe(
        str(audio_path),
        language="en",
        task="transcribe",
        fp16=False,
        verbose=False,
        condition_on_previous_text=False,
    )

    title = result.get("text", "").strip()
    raw_segments: list[SubtitleSegment] = []
    for item in result.get("segments", []):
        start_seconds = float(item["start"])
        end_seconds = float(item["end"])
        if max_source_duration > 0 and start_seconds >= max_source_duration:
            break
        if max_source_duration > 0:
            end_seconds = min(end_seconds, max_source_duration)
        text = _clean_text(item.get("text", ""))
        if not text:
            continue
        raw_segments.append(
            SubtitleSegment(
                index=len(raw_segments) + 1,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                text=text,
            )
        )
        if max_segments > 0 and len(raw_segments) >= max_segments:
            break

    return title, merge_short_segments(raw_segments)


def _transcribe_reference_text(reference_audio_path: Path, whisper_model_name: str) -> str:
    reference_model_name = _reference_whisper_model_name(whisper_model_name)
    whisper_model = _load_whisper_model(reference_model_name)
    result = whisper_model.transcribe(
        str(reference_audio_path),
        task="transcribe",
        fp16=False,
        verbose=False,
        condition_on_previous_text=False,
    )
    return _clean_text(result.get("text", ""))


def _fit_audio_to_window(
    input_path: Path,
    output_path: Path,
    window_seconds: float,
    *,
    available_seconds: float | None = None,
    soft_overrun_ratio: float = 1.02,
    max_stretch_ratio: float = 1.28,
    edge_fade_ms: int = 20,
) -> Path:
    """Fit a generated TTS clip into a subtitle time window.

    Strategy
    --------
    * Under-filled clip (actual ≤ available):
        NO stretching — pad the end with silence and let the audio play at
        its natural pace.  A natural pause sounds far better than a
        rubberband-slowed voice.
    * Mild overrun (available < actual ≤ available * 1.28):
        rubberband tempo-compress — only triggered when the audio *actually*
        overruns the space available before the next group starts.
    * Hard overrun (actual > available * 1.28):
        Clamp at 1.28× stretch, then fade-trim the tail.

    ``available_seconds`` is the real budget: window_seconds plus the silent
    gap before the next group (up to a reasonable cap).  Passing it avoids
    compressing audio that could harmlessly spill into the inter-group silence.

    Output is always padded to exactly ``window_seconds`` so that
    ``_overlay_segments`` places the *next* group at the right timestamp.
    """
    if window_seconds <= 0:
        shutil.copy2(input_path, output_path)
        return output_path

    # True budget: how much space we have before the next group's audio starts.
    budget = max(window_seconds, available_seconds or window_seconds)

    source = AudioSegment.from_file(input_path)
    actual_seconds = max(0.001, len(source) / 1000.0)

    temp_path = output_path.with_name(f"{output_path.stem}.stretch.wav")

    tempo_ratio: float | None = None
    if actual_seconds > budget * soft_overrun_ratio:
        # Only compress when the audio genuinely overruns available space.
        tempo_ratio = min(actual_seconds / budget, max_stretch_ratio)

    if tempo_ratio is None:
        fitted = source
    else:
        _run_command(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(input_path),
                "-filter:a",
                f"rubberband=tempo={tempo_ratio:.5f}",
                str(temp_path),
            ]
        )
        fitted = AudioSegment.from_file(temp_path)
        if temp_path.exists():
            temp_path.unlink()

    # Output must be exactly window_seconds so the next group is placed correctly
    # on the timeline.  Audio shorter than the window gets natural silence padding;
    # audio that still exceeds window_seconds (after compression) is fade-trimmed.
    target_ms = int(round(window_seconds * 1000.0))
    if len(fitted) < target_ms:
        fitted = fitted + AudioSegment.silent(duration=target_ms - len(fitted))
    elif len(fitted) > target_ms:
        fade_ms = min(edge_fade_ms, max(0, len(fitted) - target_ms + edge_fade_ms))
        fitted = fitted.fade_out(fade_ms)[:target_ms]

    # Note: we intentionally do NOT apply fade-in/fade-out here.
    # Fades are applied at the mix layer in _overlay_segments, where adjacent
    # clips are cross-faded instead of individually faded — this avoids the
    # audible "swell-in / swell-out" pattern that makes dubs sound fragmented.

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fitted.export(output_path, format="wav")
    return output_path


def _rms_normalize(audio: "AudioSegment", target_dBFS: float = -20.0) -> "AudioSegment":
    """Normalize audio to target_dBFS RMS, ignoring near-silent clips."""
    if audio.rms == 0:
        return audio
    diff = target_dBFS - audio.dBFS
    # Only normalize if the clip is meaningfully loud; don't amplify silence.
    if audio.dBFS < -60:
        return audio
    return audio.apply_gain(diff)


def _overlay_segments(
    accompaniment_path: Optional[Path],
    rendered_segments: Sequence[RenderedAudioEvent],
    output_path: Path,
    *,
    voice_gain_db: float = 0.0,
    bgm_gain_db: float = 0.0,
    normalize_voice: bool = True,
    target_voice_dBFS: float = -20.0,
    xfade_ms: int = 12,
) -> Path:
    """Mix dubbed voice segments over an accompaniment track.

    Improvements over a plain overlay:
    * **Loudness normalisation** — each voice clip is normalised to
      ``target_voice_dBFS`` before mixing so the dubbed track sounds
      like it comes from one continuous recording session.
    * **Cross-fade between adjacent events** — when two voice events are
      less than ``xfade_ms * 4`` ms apart, a brief cross-fade is applied
      at the boundary instead of a hard cut, eliminating the audible
      "swell-in / swell-out" artefact that makes dubbed audio sound fragmented.
    * **Track-level fade-in/out** — a short fade is applied only at the very
      start and end of the composite dub track (not per-clip).
    """
    if accompaniment_path and accompaniment_path.exists():
        base = AudioSegment.from_file(accompaniment_path)
        if bgm_gain_db:
            base = base.apply_gain(bgm_gain_db)
    else:
        max_ms = 0
        for segment in rendered_segments:
            max_ms = max(max_ms, int(math.ceil(segment.end_seconds * 1000.0)))
        base = AudioSegment.silent(duration=max_ms + 500, frame_rate=48_000)

    # Sort events by start time to enable look-ahead for cross-fades
    events = sorted(
        [s for s in rendered_segments if s.rendered_audio_path],
        key=lambda s: s.start_seconds,
    )

    dub_track = AudioSegment.silent(duration=len(base), frame_rate=base.frame_rate)
    dub_track = dub_track.set_channels(base.channels).set_sample_width(base.sample_width)

    for i, event in enumerate(events):
        clip = AudioSegment.from_file(event.rendered_audio_path)
        clip = (
            clip.set_frame_rate(base.frame_rate)
            .set_channels(base.channels)
            .set_sample_width(base.sample_width)
        )

        # Loudness normalisation before any gain adjustment
        if normalize_voice:
            clip = _rms_normalize(clip, target_voice_dBFS)
        if voice_gain_db:
            clip = clip.apply_gain(voice_gain_db)

        start_ms = int(round(event.start_seconds * 1000.0))
        clip_len = len(clip)

        # Determine how close the previous event's end and next event's start are
        is_first = i == 0
        is_last = i == len(events) - 1

        if not is_last:
            next_event = events[i + 1]
            gap_to_next_ms = int((next_event.start_seconds - event.end_seconds) * 1000.0)
        else:
            gap_to_next_ms = xfade_ms * 10  # large — no next neighbour

        # Cross-fade at the tail when the next event is very close
        # (gap < xfade_ms * 3): fade out the last xfade_ms of this clip.
        # For a true cross-fade the next clip's head will also be faded in
        # when it is processed (handled by the fade-in logic below).
        tail_fade_ms = 0
        head_fade_ms = 0

        if not is_last and gap_to_next_ms < xfade_ms * 3:
            tail_fade_ms = min(xfade_ms, max(1, clip_len // 10))

        if not is_first:
            prev_event = events[i - 1]
            gap_from_prev_ms = int((event.start_seconds - prev_event.end_seconds) * 1000.0)
            if gap_from_prev_ms < xfade_ms * 3:
                head_fade_ms = min(xfade_ms, max(1, clip_len // 10))

        # Track-level fade-in only at the very first clip
        if is_first:
            head_fade_ms = min(xfade_ms, max(1, clip_len // 10))
        # Track-level fade-out only at the very last clip
        if is_last:
            tail_fade_ms = min(xfade_ms, max(1, clip_len // 10))

        if head_fade_ms > 0 and clip_len > head_fade_ms:
            clip = clip.fade_in(head_fade_ms)
        if tail_fade_ms > 0 and clip_len > tail_fade_ms:
            clip = clip.fade_out(tail_fade_ms)

        dub_track = dub_track.overlay(clip, position=start_ms)

    mixed = base.overlay(dub_track)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mixed.export(output_path, format="wav")
    return output_path


def _mux_video(video_path: Path, dubbed_audio_path: Path, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _run_command(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(dubbed_audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(output_path),
        ]
    )
    return output_path


def _write_metadata(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class RenderedAudioEvent:
    start_seconds: float
    end_seconds: float
    rendered_audio_path: str
    source_segment_indices: list[int]


def _clone_segment_for_output(
    segment: SubtitleSegment,
    *,
    rendered_audio_path: str = "",
) -> SubtitleSegment:
    return SubtitleSegment(
        index=segment.index,
        start_seconds=segment.start_seconds,
        end_seconds=segment.end_seconds,
        text=segment.text,
        translated_text=segment.translated_text,
        draft_translated_text=segment.draft_translated_text,
        rendered_audio_path=rendered_audio_path,
        approx_max_zh_chars=segment.approx_max_zh_chars,
        estimated_tts_duration=segment.estimated_tts_duration,
        fit_ratio=segment.fit_ratio,
        warnings=list(segment.warnings),
        approved=segment.approved,
        emotion_cue=segment.emotion_cue,
    )


def _render_cache_payload(
    *,
    segment: SubtitleSegment,
    config: "YouTubeDubConfig",
    review_metadata: dict,
) -> dict:
    return {
        "render_audio_version": RENDER_AUDIO_VERSION,
        "translated_text": (segment.translated_text or "").strip(),
        "emotion_cue": (segment.emotion_cue or "").strip(),
        "start_seconds": round(float(segment.start_seconds), 3),
        "end_seconds": round(float(segment.end_seconds), 3),
        "tts_steps": int(config.tts_steps),
        "guidance_scale": float(config.guidance_scale),
        "omnivoice_model": config.omnivoice_model,
        "reference_signature": review_metadata.get("reference_signature", ""),
    }


def _segment_needs_continuity_help(segment: SubtitleSegment) -> bool:
    translated = re.sub(r"\s+", "", segment.translated_text or "")
    if not translated:
        return False
    fill_ratio = float(segment.fit_ratio or 0.0)
    return (
        fill_ratio < 0.84
        or segment.duration_seconds <= 2.8
        or len(translated) <= 12
    )


def _render_group_fill_ratio(segments: Sequence[SubtitleSegment]) -> float:
    if not segments:
        return 1.0
    start_seconds = segments[0].start_seconds
    end_seconds = segments[-1].end_seconds
    duration_seconds = max(0.001, end_seconds - start_seconds)
    spoken_seconds = sum(
        max(0.0, float(seg.estimated_tts_duration or 0.0))
        for seg in segments
        if (seg.translated_text or "").strip()
    )
    return spoken_seconds / duration_seconds


def _join_translated_segments_for_render(segments: Sequence[SubtitleSegment]) -> str:
    parts: list[str] = []
    previous_segment: SubtitleSegment | None = None
    for segment in segments:
        text = (segment.translated_text or "").strip()
        if not text:
            continue
        if not parts:
            parts.append(text)
            previous_segment = segment
            continue
        previous_text = parts[-1]
        if re.search(r"[，。！？；：,.!?…]$", previous_text) or re.match(r"^[，。！？；：,.!?…]", text):
            separator = ""
        else:
            gap_seconds = (
                segment.start_seconds - previous_segment.end_seconds
                if previous_segment is not None
                else 0.0
            )
            separator = "。" if gap_seconds >= 0.18 else "，"
        parts.append(f"{separator}{text}")
        previous_segment = segment
    return "".join(parts)


def _pick_group_emotion_cue(segments: Sequence[SubtitleSegment]) -> str:
    cues = {
        (segment.emotion_cue or "").strip()
        for segment in segments
        if (segment.emotion_cue or "").strip()
    }
    if len(cues) == 1:
        return next(iter(cues))
    return ""


def _build_render_groups(
    segments: Sequence[SubtitleSegment],
    *,
    max_gap_seconds: float = 0.32,
    max_group_segments: int = 4,
    max_group_duration: float = 15.0,
    max_group_chars: int = 140,
) -> list[list[SubtitleSegment]]:
    groups: list[list[SubtitleSegment]] = []
    current_group: list[SubtitleSegment] = []

    for segment in segments:
        if not (segment.translated_text or "").strip():
            if current_group:
                groups.append(current_group)
                current_group = []
            groups.append([segment])
            continue

        if not current_group:
            current_group = [segment]
            continue

        previous = current_group[-1]
        candidate_group = current_group + [segment]
        candidate_gap = segment.start_seconds - previous.end_seconds
        candidate_duration = segment.end_seconds - current_group[0].start_seconds
        candidate_text = _join_translated_segments_for_render(candidate_group)
        # Group all adjacent translated segments that fit within the window/size
        # limits — no longer restricted to segments that individually "need help".
        # More segments per TTS call = fewer call boundaries = more natural flow.
        should_extend = (
            candidate_gap >= -0.02
            and candidate_gap <= max_gap_seconds
            and len(candidate_group) <= max_group_segments
            and candidate_duration <= max_group_duration
            and len(candidate_text) <= max_group_chars
        )
        if should_extend:
            current_group = candidate_group
        else:
            groups.append(current_group)
            current_group = [segment]

    if current_group:
        groups.append(current_group)
    return groups


def _export_audio_excerpt(
    input_path: Path,
    output_path: Path,
    *,
    start_seconds: float,
    end_seconds: float,
    padding_seconds: float = 0.15,
) -> Path:
    audio = AudioSegment.from_file(input_path)
    start_ms = max(0, int(round(max(0.0, start_seconds - padding_seconds) * 1000.0)))
    end_ms = min(
        len(audio),
        int(round(max(0.0, end_seconds + padding_seconds) * 1000.0)),
    )
    excerpt = audio[start_ms:end_ms]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    excerpt.export(output_path, format="wav")
    return output_path


def _status_counts(segments: Sequence[SubtitleSegment]) -> dict[str, int]:
    return {
        "total": len(segments),
        "approved": sum(1 for segment in segments if segment.approved),
        "flagged": sum(1 for segment in segments if segment.warnings),
        "blocking": sum(1 for segment in segments if has_blocking_warnings(segment)),
    }


def _timestamp_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _review_cache_db_path(work_root: str | Path) -> Path:
    work_root = Path(work_root)
    return work_root.parent / DEFAULT_REVIEW_CACHE_DB


def _ensure_review_cache_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS review_draft_history (
                job_dir TEXT PRIMARY KEY,
                source_key TEXT NOT NULL,
                config_key TEXT NOT NULL,
                source_kind TEXT NOT NULL,
                source_label TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_loaded_at TEXT,
                review_metadata_path TEXT NOT NULL,
                review_segments_path TEXT NOT NULL,
                source_subtitles_path TEXT NOT NULL,
                draft_subtitles_path TEXT NOT NULL,
                source_video_path TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_review_draft_history_lookup
            ON review_draft_history(source_key, config_key, updated_at DESC)
            """
        )
        conn.commit()


def _normalize_source_url(url: str) -> tuple[str, str, str]:
    normalized = (url or "").strip()
    parsed = urlparse(normalized)
    host = parsed.netloc.lower().lstrip("www.")
    if host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        video_id = parse_qs(parsed.query).get("v", [""])[0].strip()
        if video_id:
            return f"youtube:{video_id}", "youtube_url", video_id
    if host == "youtu.be":
        video_id = parsed.path.strip("/")
        if video_id:
            return f"youtube:{video_id}", "youtube_url", video_id
    cleaned = parsed._replace(fragment="").geturl() if parsed.scheme else normalized
    return f"url:{cleaned}", "remote_url", cleaned


def _fingerprint_existing_file(
    path: str | Path,
    *,
    missing_label: str,
) -> tuple[str, str, str]:
    file_path = Path(path).expanduser()
    if not file_path.exists():
        raise FileNotFoundError(f"{missing_label} not found: {file_path}")

    stat = file_path.stat()
    hasher = hashlib.sha256()
    hasher.update(str(stat.st_size).encode("utf-8"))
    sample_size = 1024 * 1024
    with file_path.open("rb") as infile:
        head = infile.read(sample_size)
        hasher.update(head)
        if stat.st_size > sample_size:
            infile.seek(max(0, stat.st_size - sample_size))
            hasher.update(infile.read(sample_size))
    digest = hasher.hexdigest()
    return (
        f"local:{stat.st_size}:{digest}",
        "local_file",
        file_path.name,
    )


def _fingerprint_local_source(path: str | Path) -> tuple[str, str, str]:
    return _fingerprint_existing_file(path, missing_label="Local source video")


def _review_source_signature(config: "YouTubeDubConfig") -> tuple[str, str, str]:
    if config.source_video_path:
        return _fingerprint_local_source(config.source_video_path)
    return _normalize_source_url(config.source_url)


def _reference_signature_from_config(config: "YouTubeDubConfig") -> dict[str, object]:
    if config.reference_audio_path:
        source_key, source_kind, source_label = _fingerprint_existing_file(
            config.reference_audio_path,
            missing_label="Reference audio",
        )
    else:
        reference_url = (config.reference_url or "").strip()
        if reference_url:
            source_key, source_kind, source_label = _normalize_source_url(reference_url)
        else:
            source_key, source_kind, source_label = "none", "none", ""
    return {
        "source_key": source_key,
        "source_kind": source_kind,
        "source_label": source_label,
        "reference_start_seconds": round(float(config.reference_start_seconds or 0.0), 3),
        "reference_duration_seconds": round(float(config.reference_duration_seconds or 0.0), 3),
        "whisper_model": config.whisper_model,
        "reference_transcribe_model": _reference_whisper_model_name(config.whisper_model),
        "reference_transcribe_mode": "multilingual-auto-v1",
    }


def _legacy_reference_signature_from_metadata(review_metadata: dict) -> dict[str, object]:
    job_payload = review_metadata.get("job", {})
    reference_audio_path = (job_payload.get("reference_audio_path") or "").strip()
    reference_url = (job_payload.get("reference_url") or "").strip()
    if reference_audio_path:
        source_kind = "local_file"
        source_key = f"legacy-local-path:{Path(reference_audio_path).expanduser()}"
        source_label = Path(reference_audio_path).name
    elif reference_url:
        source_key, source_kind, source_label = _normalize_source_url(reference_url)
    else:
        source_key, source_kind, source_label = "none", "none", ""
    return {
        "source_key": source_key,
        "source_kind": source_kind,
        "source_label": source_label,
        "reference_start_seconds": round(
            float(job_payload.get("reference_start_seconds") or 0.0),
            3,
        ),
        "reference_duration_seconds": round(
            float(job_payload.get("reference_duration_seconds") or 12.0),
            3,
        ),
        "whisper_model": job_payload.get("whisper_model") or "base.en",
    }


def _cached_reference_signature(review_metadata: dict) -> dict[str, object]:
    signature = review_metadata.get("reference_signature")
    if isinstance(signature, dict) and signature.get("source_key") is not None:
        return signature
    return _legacy_reference_signature_from_metadata(review_metadata)


def _review_config_key(config: "YouTubeDubConfig") -> str:
    payload = {
        "moonshot_model": config.moonshot_model,
        "whisper_model": config.whisper_model,
        "translation_batch_size": int(config.translation_batch_size),
        "max_source_duration": round(float(config.max_source_duration or 0.0), 3),
        "max_segments": int(config.max_segments or 0),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _record_review_cache_entry(
    work_root: str | Path,
    *,
    source_key: str,
    source_kind: str,
    source_label: str,
    config_key: str,
    draft: "YouTubeDubDraftResult",
) -> Path:
    db_path = _review_cache_db_path(work_root)
    _ensure_review_cache_db(db_path)
    now = _timestamp_now()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO review_draft_history (
                job_dir,
                source_key,
                config_key,
                source_kind,
                source_label,
                title,
                created_at,
                updated_at,
                review_metadata_path,
                review_segments_path,
                source_subtitles_path,
                draft_subtitles_path,
                source_video_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_dir) DO UPDATE SET
                source_key = excluded.source_key,
                config_key = excluded.config_key,
                source_kind = excluded.source_kind,
                source_label = excluded.source_label,
                title = excluded.title,
                updated_at = excluded.updated_at,
                review_metadata_path = excluded.review_metadata_path,
                review_segments_path = excluded.review_segments_path,
                source_subtitles_path = excluded.source_subtitles_path,
                draft_subtitles_path = excluded.draft_subtitles_path,
                source_video_path = excluded.source_video_path
            """,
            (
                draft.job_dir,
                source_key,
                config_key,
                source_kind,
                source_label,
                draft.title,
                now,
                now,
                draft.metadata_path,
                draft.review_segments_path,
                draft.source_subtitles_path,
                draft.draft_subtitles_path,
                draft.source_video_path,
            ),
        )
        conn.commit()
    return db_path


def _lookup_review_cache_entry(
    work_root: str | Path,
    *,
    source_key: str,
    config_key: str,
) -> dict | None:
    db_path = _review_cache_db_path(work_root)
    if not db_path.exists():
        return None
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            """
            SELECT *
            FROM review_draft_history
            WHERE source_key = ? AND config_key = ?
            ORDER BY updated_at DESC
            LIMIT 1
            """,
            (source_key, config_key),
        ).fetchone()
    return dict(row) if row else None


def _touch_review_cache_entry(job_dir: str | Path) -> None:
    job_dir = Path(job_dir)
    db_path = _review_cache_db_path(job_dir.parent)
    if not db_path.exists():
        return
    now = _timestamp_now()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE review_draft_history
            SET updated_at = ?
            WHERE job_dir = ?
            """,
            (now, str(job_dir)),
        )
        conn.commit()


def _mark_review_cache_loaded(job_dir: str | Path) -> None:
    job_dir = Path(job_dir)
    db_path = _review_cache_db_path(job_dir.parent)
    if not db_path.exists():
        return
    now = _timestamp_now()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE review_draft_history
            SET updated_at = ?, last_loaded_at = ?
            WHERE job_dir = ?
            """,
            (now, now, str(job_dir)),
        )
        conn.commit()


def _delete_review_cache_entry(job_dir: str | Path) -> None:
    job_dir = Path(job_dir)
    db_path = _review_cache_db_path(job_dir.parent)
    if not db_path.exists():
        return
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "DELETE FROM review_draft_history WHERE job_dir = ?",
            (str(job_dir),),
        )
        conn.commit()


@dataclass
class JobWorkspace:
    job_dir: Path
    downloads_dir: Path
    stems_dir: Path
    renders_dir: Path
    previews_dir: Path
    outputs_dir: Path

    @property
    def review_segments_path(self) -> Path:
        return self.outputs_dir / "review_segments.json"

    @property
    def source_subtitles_path(self) -> Path:
        return self.outputs_dir / "source_en.srt"

    @property
    def draft_subtitles_path(self) -> Path:
        return self.outputs_dir / "draft_zh.srt"

    @property
    def review_metadata_path(self) -> Path:
        return self.outputs_dir / "review_metadata.json"

    @property
    def dubbed_audio_path(self) -> Path:
        return self.outputs_dir / "dubbed_audio.wav"

    @property
    def dubbed_video_path(self) -> Path:
        return self.outputs_dir / "dubbed_video.mp4"

    @property
    def final_segments_path(self) -> Path:
        return self.outputs_dir / "segments.json"

    @property
    def final_subtitles_path(self) -> Path:
        return self.outputs_dir / "dubbed_zh.srt"

    @property
    def final_metadata_path(self) -> Path:
        return self.outputs_dir / "job_metadata.json"


def _create_workspace(work_root: str | Path, job_name: str) -> JobWorkspace:
    work_root = Path(work_root)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    job_slug = _safe_name(job_name or f"dub_{timestamp}_{uuid.uuid4().hex[:6]}")
    job_dir = work_root / job_slug
    return _workspace_from_job_dir(job_dir)


def _workspace_from_job_dir(job_dir: str | Path) -> JobWorkspace:
    job_dir = Path(job_dir)
    workspace = JobWorkspace(
        job_dir=job_dir,
        downloads_dir=job_dir / "downloads",
        stems_dir=job_dir / "stems",
        renders_dir=job_dir / "renders",
        previews_dir=job_dir / "previews",
        outputs_dir=job_dir / "outputs",
    )
    for directory in (
        workspace.downloads_dir,
        workspace.stems_dir,
        workspace.renders_dir,
        workspace.previews_dir,
        workspace.outputs_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    return workspace


@dataclass
class YouTubeDubConfig:
    source_url: str
    moonshot_api_key: str
    source_video_path: str = ""
    moonshot_model: str = "kimi-k2-turbo-preview"
    reference_url: str = ""
    reference_audio_path: str = ""
    reference_start_seconds: float = 0.0
    reference_duration_seconds: float = 12.0
    whisper_model: str = "small.en"
    omnivoice_model: str = "k2-fsa/OmniVoice"
    tts_steps: int = 16
    guidance_scale: float = 2.0
    keep_background_music: bool = True
    bgm_gain_db: float = 0.0
    voice_gain_db: float = 2.0
    translation_batch_size: int = 16
    # LLM auto-review: number of review-and-refine passes after initial translation.
    # Passing segments are auto-approved; 0 disables LLM review entirely.
    auto_review_passes: int = 2
    # Global coherence polish: rewrite all translations as a connected narrative.
    # 0 disables; positive value sets the chunk size (segments per polish call).
    global_coherence_polish: int = 60
    max_source_duration: float = 0.0
    max_segments: int = 0
    work_root: str = str(DEFAULT_OUTPUT_ROOT)
    job_name: str = ""
    device: str = ""


@dataclass
class YouTubeDubDraftResult:
    job_dir: str
    title: str
    source_video_path: str
    source_audio_path: str
    source_vocals_path: str
    accompaniment_path: str
    review_segments_path: str
    source_subtitles_path: str
    draft_subtitles_path: str
    metadata_path: str


@dataclass
class YouTubeDubResult:
    job_dir: str
    title: str
    dubbed_video_path: str
    dubbed_audio_path: str
    subtitles_path: str
    segments_json_path: str
    review_metadata_path: str
    metadata_path: str
    reference_clip_path: str
    source_video_path: str
    source_audio_path: str


class YouTubeDubber:
    def __init__(self):
        self._tts_model: OmniVoice | None = None
        self._tts_model_name: str | None = None
        self._tts_device: str | None = None
        self._voice_prompt_cache: dict[tuple[object, ...], object] = {}

    def _load_tts_model(self, model_name: str, device: str) -> OmniVoice:
        if (
            self._tts_model is not None
            and self._tts_model_name == model_name
            and self._tts_device == device
        ):
            return self._tts_model

        dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
        logger.info("Loading OmniVoice model %s on %s", model_name, device)
        self._tts_model = OmniVoice.from_pretrained(
            model_name,
            device_map=device,
            dtype=dtype,
            load_asr=False,
        )
        self._tts_model_name = model_name
        self._tts_device = device
        return self._tts_model

    def _notify(
        self,
        progress: float,
        message: str,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
    ):
        logger.info(message)
        if log_callback is not None:
            log_callback(message)
        if progress_callback is not None:
            progress_callback(progress, message)

    def load_review_draft(self, job_dir: str | Path) -> YouTubeDubDraftResult:
        workspace = _workspace_from_job_dir(job_dir)
        metadata = _read_json(workspace.review_metadata_path)
        paths = metadata.get("paths", {})
        if not workspace.review_segments_path.exists():
            raise FileNotFoundError(
                f"Review segments are missing for cached draft: {workspace.review_segments_path}"
            )
        if not workspace.source_subtitles_path.exists():
            raise FileNotFoundError(
                f"Source subtitles are missing for cached draft: {workspace.source_subtitles_path}"
            )
        if not workspace.draft_subtitles_path.exists():
            raise FileNotFoundError(
                f"Draft subtitles are missing for cached draft: {workspace.draft_subtitles_path}"
            )
        return YouTubeDubDraftResult(
            job_dir=str(workspace.job_dir),
            title=metadata.get("title", workspace.job_dir.name),
            source_video_path=paths.get("source_video_path", ""),
            source_audio_path=paths.get("source_audio_path", ""),
            source_vocals_path=paths.get("source_vocals_path", ""),
            accompaniment_path=paths.get("accompaniment_path", ""),
            review_segments_path=str(workspace.review_segments_path),
            source_subtitles_path=str(workspace.source_subtitles_path),
            draft_subtitles_path=str(workspace.draft_subtitles_path),
            metadata_path=str(workspace.review_metadata_path),
        )

    def find_cached_review_draft(
        self,
        config: YouTubeDubConfig,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
    ) -> YouTubeDubDraftResult | None:
        source_key, _source_kind, source_label = _review_source_signature(config)
        config_key = _review_config_key(config)
        row = _lookup_review_cache_entry(
            config.work_root,
            source_key=source_key,
            config_key=config_key,
        )
        if row is None:
            return None
        job_dir = row["job_dir"]
        try:
            draft = self.load_review_draft(job_dir)
        except Exception:
            _delete_review_cache_entry(job_dir)
            return None
        self._notify(
            1.0,
            f"Loaded saved review draft from local database for {source_label}.",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        _mark_review_cache_loaded(job_dir)
        return draft

    def record_review_draft(self, config: YouTubeDubConfig, draft: YouTubeDubDraftResult) -> Path:
        source_key, source_kind, source_label = _review_source_signature(config)
        config_key = _review_config_key(config)
        return _record_review_cache_entry(
            config.work_root,
            source_key=source_key,
            source_kind=source_kind,
            source_label=source_label,
            config_key=config_key,
            draft=draft,
        )

    def _ensure_source_assets(
        self,
        config: YouTubeDubConfig,
        workspace: JobWorkspace,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
    ) -> tuple[dict, str, Path, Path, Path, Path]:
        source_video_input = (
            Path(config.source_video_path).expanduser()
            if config.source_video_path
            else None
        )
        if not config.source_url.strip() and source_video_input is None:
            raise ValueError("Source YouTube URL or local video file is required.")

        if source_video_input is not None:
            if not source_video_input.exists():
                raise FileNotFoundError(
                    f"Local source video not found: {source_video_input}"
                )
            self._notify(
                0.02,
                "Copying local source video into the job workspace ...",
                progress_callback=progress_callback,
                log_callback=log_callback,
            )
            source_suffix = source_video_input.suffix or ".mp4"
            source_video_path = workspace.downloads_dir / f"source_local{source_suffix}"
            if source_video_input.resolve() != source_video_path.resolve():
                shutil.copy2(source_video_input, source_video_path)
            else:
                source_video_path = source_video_input
            source_title = source_video_input.stem
            source_info = {
                "title": source_title,
                "source_type": "local_file",
                "source_path": str(source_video_input),
            }
        else:
            self._notify(
                0.02,
                "Downloading source video from YouTube ...",
                progress_callback=progress_callback,
                log_callback=log_callback,
            )
            source_info, source_video_path = _download_youtube(
                config.source_url,
                workspace.downloads_dir,
                prefix="source",
                audio_only=False,
            )
            source_title = source_info.get("title") or source_info.get("id") or "source_video"

        self._notify(
            0.08,
            "Extracting source audio ...",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        source_audio_path = _extract_audio(
            source_video_path,
            workspace.downloads_dir / "source_audio.wav",
        )

        self._notify(
            0.16,
            "Separating source vocals and background music ...",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        vocals_path, accompaniment_path = _separate_stems(
            source_audio_path,
            workspace.stems_dir / "source",
        )
        return (
            source_info,
            source_title,
            source_video_path,
            source_audio_path,
            vocals_path,
            accompaniment_path,
        )

    def _resolve_reference_assets(
        self,
        config: YouTubeDubConfig,
        workspace: JobWorkspace,
        review_metadata: dict,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
    ) -> tuple[Path, str]:
        current_signature = _reference_signature_from_config(config)
        cached_signature = _cached_reference_signature(review_metadata)
        cached_clip = review_metadata.get("paths", {}).get("reference_clip_path", "")
        cached_text = review_metadata.get("reference_text", "")
        if (
            cached_clip
            and Path(cached_clip).exists()
            and cached_text
            and cached_signature == current_signature
        ):
            return Path(cached_clip), cached_text

        reference_clip_path = (
            Path(config.reference_audio_path).expanduser()
            if config.reference_audio_path
            else None
        )
        if reference_clip_path and not reference_clip_path.exists():
            raise FileNotFoundError(f"Reference audio not found: {reference_clip_path}")

        if reference_clip_path is None:
            reference_url = (config.reference_url or "").strip()
            if not reference_url:
                raise ValueError(
                    "Reference voice is required before preview or final render. "
                    "Upload a local reference audio file or provide a reference voice URL."
                )
            self._notify(
                0.58,
                "Downloading reference voice source ...",
                progress_callback=progress_callback,
                log_callback=log_callback,
            )
            try:
                _, reference_media_path = _download_youtube(
                    reference_url,
                    workspace.downloads_dir,
                    prefix="reference",
                    audio_only=True,
                )
            except Exception as exc:
                details = str(exc)
                lowered = details.lower()
                if "not a bot" in lowered or "--cookies-from-browser" in lowered:
                    raise RuntimeError(
                        "Reference voice download failed because YouTube blocked automated access. "
                        "Upload a local reference audio file, or configure yt-dlp cookies if you must use this YouTube URL."
                    ) from exc
                raise RuntimeError(
                    "Reference voice download failed. "
                    f"URL: {reference_url}. Details: {details}"
                ) from exc
            reference_audio_path = _extract_audio(
                reference_media_path,
                workspace.downloads_dir / "reference_audio.wav",
            )
            self._notify(
                0.63,
                "Separating reference voice from the background music ...",
                progress_callback=progress_callback,
                log_callback=log_callback,
            )
            reference_vocals_path, _ = _separate_stems(
                reference_audio_path,
                workspace.stems_dir / "reference",
            )
            reference_clip_path = _extract_audio(
                reference_vocals_path,
                workspace.downloads_dir / "reference_clip.wav",
                start_seconds=config.reference_start_seconds,
                duration_seconds=config.reference_duration_seconds,
                sample_rate=24_000,
            )
        elif reference_clip_path.suffix.lower() != ".wav":
            reference_clip_path = _extract_audio(
                reference_clip_path,
                workspace.downloads_dir / "reference_clip.wav",
                sample_rate=24_000,
            )

        self._notify(
            0.68,
            "Transcribing reference clip for voice prompt alignment ...",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        reference_text = _transcribe_reference_text(reference_clip_path, config.whisper_model)
        if not reference_text:
            raise RuntimeError("Reference clip transcription is empty.")

        review_metadata.setdefault("paths", {})["reference_clip_path"] = str(reference_clip_path)
        review_metadata["reference_text"] = reference_text
        review_metadata["reference_signature"] = current_signature
        review_metadata.setdefault("job", {})["reference_url"] = (config.reference_url or "").strip()
        review_metadata["job"]["reference_audio_path"] = config.reference_audio_path or ""
        review_metadata["job"]["reference_start_seconds"] = float(
            config.reference_start_seconds or 0.0
        )
        review_metadata["job"]["reference_duration_seconds"] = float(
            config.reference_duration_seconds or 12.0
        )
        review_metadata["job"]["whisper_model"] = config.whisper_model
        review_metadata["job"]["reference_transcribe_model"] = _reference_whisper_model_name(
            config.whisper_model
        )
        _write_metadata(workspace.review_metadata_path, review_metadata)
        return reference_clip_path, reference_text

    def _build_voice_prompt(
        self,
        config: YouTubeDubConfig,
        workspace: JobWorkspace,
        review_metadata: dict,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
    ) -> tuple[OmniVoice, object, OmniVoiceGenerationConfig, Path]:
        device = config.device or get_best_device()
        reference_clip_path, reference_text = self._resolve_reference_assets(
            config,
            workspace,
            review_metadata,
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        self._notify(
            0.74,
            "Loading OmniVoice and building the cloned voice prompt ...",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        tts_model = self._load_tts_model(config.omnivoice_model, device)
        cache_key = (
            config.omnivoice_model,
            device,
            str(reference_clip_path.resolve()),
            reference_text,
            reference_clip_path.stat().st_size,
            reference_clip_path.stat().st_mtime_ns,
        )
        if cache_key not in self._voice_prompt_cache:
            self._voice_prompt_cache[cache_key] = tts_model.create_voice_clone_prompt(
                ref_audio=str(reference_clip_path),
                ref_text=reference_text,
                preprocess_prompt=True,
            )
        generation_config = OmniVoiceGenerationConfig(
            num_step=int(config.tts_steps),
            guidance_scale=float(config.guidance_scale),
            denoise=True,
            preprocess_prompt=True,
            postprocess_output=True,
        )
        return (
            tts_model,
            self._voice_prompt_cache[cache_key],
            generation_config,
            reference_clip_path,
        )

    def _render_segment_audio(
        self,
        *,
        tts_model: OmniVoice,
        voice_prompt,
        generation_config: OmniVoiceGenerationConfig,
        segment: SubtitleSegment,
        output_path: Path,
        available_seconds: float | None = None,
    ) -> Path:
        # Use the full window as the TTS duration hint — do NOT subtract a margin.
        # The model generates at a natural speaking pace; _fit_audio_to_window
        # then handles any overrun using available_seconds (window + gap to next
        # group), avoiding rubberband stretching for under-filled clips entirely.
        tts_duration = max(0.40, segment.duration_seconds)

        # Resolve emotion cue → speed + instruct overrides
        emotion_speed: float | None = None
        emotion_instruct: str | None = None
        if segment.emotion_cue:
            cue_params = _EMOTION_CUE_PARAMS.get(segment.emotion_cue)
            if cue_params:
                speed_factor, instruct_override = cue_params
                emotion_speed = speed_factor
                emotion_instruct = instruct_override

        # Use native TTS speed only to prevent *overruns* (audio likely longer
        # than the available budget).  We no longer slow down under-filled clips
        # via native speed — natural silence padding sounds better than a
        # rubberband- or speed-slowed delivery.
        timing_speed: float | None = None
        budget = available_seconds or tts_duration
        if emotion_speed is None and budget > 0:
            est_dur = float(segment.estimated_tts_duration or 0.0)
            if est_dur > 0 and est_dur > budget * 1.10:
                # Estimated audio will overflow available space: ask TTS to speak
                # a bit faster natively before resorting to rubberband.
                # Clamp to [1.0, 1.12] — more than 12 % sounds rushed.
                timing_speed = min(1.12, est_dur / budget)

        generate_kwargs: dict = dict(
            text=segment.translated_text,
            language="zh",
            voice_clone_prompt=voice_prompt,
            duration=tts_duration,
            generation_config=generation_config,
        )
        effective_speed = emotion_speed if emotion_speed is not None else timing_speed
        if effective_speed is not None:
            generate_kwargs["speed"] = effective_speed
        if emotion_instruct is not None:
            generate_kwargs["instruct"] = emotion_instruct

        generated_audio = tts_model.generate(**generate_kwargs)[0]
        temp_render_path = output_path.with_name(f"{output_path.stem}_raw.wav")
        torchaudio.save(str(temp_render_path), generated_audio.cpu(), tts_model.sampling_rate)
        return _fit_audio_to_window(
            temp_render_path,
            output_path,
            segment.duration_seconds,
            available_seconds=available_seconds,
        )

    def prepare_review(
        self,
        config: YouTubeDubConfig,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
    ) -> YouTubeDubDraftResult:
        if not config.moonshot_api_key.strip():
            raise ValueError("Moonshot API key is required.")

        workspace = _create_workspace(config.work_root, config.job_name)
        (
            source_info,
            source_title,
            source_video_path,
            source_audio_path,
            vocals_path,
            accompaniment_path,
        ) = self._ensure_source_assets(
            config,
            workspace,
            progress_callback=progress_callback,
            log_callback=log_callback,
        )

        self._notify(
            0.24,
            "Transcribing English speech with Whisper ...",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        transcript_text, segments = _transcribe_audio(
            vocals_path,
            whisper_model_name=config.whisper_model,
            max_source_duration=config.max_source_duration,
            max_segments=config.max_segments,
        )
        if not segments:
            raise RuntimeError(
                "Whisper did not find any English speech segments in the audio. "
                "Possible causes: (1) the video has no spoken dialogue; "
                "(2) the audio track is not English; "
                "(3) demucs vocal separation removed too much signal — "
                "try re-running with background music separation disabled; "
                f"(4) the Whisper model '{config.whisper_model}' may be too small — "
                "try 'medium.en' or 'small.en' for better accuracy on quiet audio."
            )

        translator = MoonshotTranslator(
            api_key=config.moonshot_api_key,
            model=config.moonshot_model,
        )
        self._notify(
            0.38,
            "Generating Chinese draft translations for review ...",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        segments = translator.translate_segments(
            segments,
            batch_size=config.translation_batch_size,
            video_title=source_title,
        )
        segments = refresh_segments_analysis(segments)

        if config.auto_review_passes > 0:
            self._notify(
                0.46,
                f"Running {config.auto_review_passes}-pass LLM review-and-refine …",
                progress_callback=progress_callback,
                log_callback=log_callback,
            )
            segments, auto_approved, still_pending = translator.review_and_refine_segments(
                segments,
                max_passes=config.auto_review_passes,
                batch_size=config.translation_batch_size,
                video_title=source_title,
                stream_callback=log_callback,
            )
            self._notify(
                0.56,
                f"LLM review done: {auto_approved} auto-approved, {still_pending} need human review.",
                progress_callback=progress_callback,
                log_callback=log_callback,
            )

        if config.global_coherence_polish > 0:
            self._notify(
                0.62,
                "Running global coherence polish to unify tone and flow …",
                progress_callback=progress_callback,
                log_callback=log_callback,
            )
            segments, polished_count = translator.polish_segments_coherence(
                segments,
                chunk_size=config.global_coherence_polish,
                video_title=source_title,
                stream_callback=log_callback,
            )
            self._notify(
                0.72,
                f"Global polish done: {polished_count} segments rewritten for better flow.",
                progress_callback=progress_callback,
                log_callback=log_callback,
            )

        source_subtitles_path = write_srt(
            segments,
            workspace.source_subtitles_path,
            translated=False,
        )
        draft_subtitles_path = write_srt(
            segments,
            workspace.draft_subtitles_path,
            translated=True,
        )
        review_segments_path = write_segments_json(
            segments,
            workspace.review_segments_path,
        )

        metadata = {
            "stage": "review_ready",
            "job": asdict(config),
            "runtime_probe": runtime_probe(),
            "title": source_title,
            "source_info": source_info,
            "transcript": transcript_text,
            "review_counts": _status_counts(segments),
            "paths": {
                "job_dir": str(workspace.job_dir),
                "source_video_path": str(source_video_path),
                "source_audio_path": str(source_audio_path),
                "source_vocals_path": str(vocals_path),
                "accompaniment_path": str(accompaniment_path),
                "review_segments_path": str(review_segments_path),
                "source_subtitles_path": str(source_subtitles_path),
                "draft_subtitles_path": str(draft_subtitles_path),
            },
        }
        metadata_path = _write_metadata(workspace.review_metadata_path, metadata)
        self._notify(
            1.0,
            "Draft translation is ready for timeline review.",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        return YouTubeDubDraftResult(
            job_dir=str(workspace.job_dir),
            title=source_title,
            source_video_path=str(source_video_path),
            source_audio_path=str(source_audio_path),
            source_vocals_path=str(vocals_path),
            accompaniment_path=str(accompaniment_path),
            review_segments_path=str(review_segments_path),
            source_subtitles_path=str(source_subtitles_path),
            draft_subtitles_path=str(draft_subtitles_path),
            metadata_path=str(metadata_path),
        )

    def load_review_segments(self, job_dir: str | Path) -> list[SubtitleSegment]:
        workspace = _workspace_from_job_dir(job_dir)
        return load_segments_json(workspace.review_segments_path)

    def save_review_segments(
        self,
        job_dir: str | Path,
        segments: Sequence[SubtitleSegment],
    ) -> Path:
        workspace = _workspace_from_job_dir(job_dir)
        refreshed = refresh_segments_analysis(list(segments))
        path = write_segments_json(refreshed, workspace.review_segments_path)
        write_srt(refreshed, workspace.draft_subtitles_path, translated=True)
        if workspace.review_metadata_path.exists():
            metadata = _read_json(workspace.review_metadata_path)
            metadata["review_counts"] = _status_counts(refreshed)
            _write_metadata(workspace.review_metadata_path, metadata)
        _touch_review_cache_entry(workspace.job_dir)
        return path

    def export_source_preview(
        self,
        job_dir: str | Path,
        segment: SubtitleSegment,
    ) -> Path:
        workspace = _workspace_from_job_dir(job_dir)
        metadata = _read_json(workspace.review_metadata_path)
        source_vocals_path = Path(metadata["paths"]["source_vocals_path"])
        return _export_audio_excerpt(
            source_vocals_path,
            workspace.previews_dir / f"source_segment_{segment.index:04d}.wav",
            start_seconds=segment.start_seconds,
            end_seconds=segment.end_seconds,
        )

    def render_segment_preview(
        self,
        config: YouTubeDubConfig,
        job_dir: str | Path,
        segment: SubtitleSegment,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
    ) -> Path:
        workspace = _workspace_from_job_dir(job_dir)
        review_metadata = _read_json(workspace.review_metadata_path)
        segment = refresh_segments_analysis([segment])[0]
        if has_blocking_warnings(segment):
            raise ValueError(
                f"Segment {segment.index} has blocking warnings: {warning_summary(segment)}"
            )
        (
            tts_model,
            voice_prompt,
            generation_config,
            _reference_clip_path,
        ) = self._build_voice_prompt(
            config,
            workspace,
            review_metadata,
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        self._notify(
            0.92,
            f"Rendering preview audio for segment {segment.index} ...",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        preview_path = self._render_segment_audio(
            tts_model=tts_model,
            voice_prompt=voice_prompt,
            generation_config=generation_config,
            segment=segment,
            output_path=workspace.previews_dir / f"segment_{segment.index:04d}_preview.wav",
        )
        self._notify(
            1.0,
            f"Preview audio for segment {segment.index} is ready.",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        return preview_path

    def render_final(
        self,
        config: YouTubeDubConfig,
        job_dir: str | Path,
        *,
        segments: Sequence[SubtitleSegment] | None = None,
        progress_callback: Callable[[float, str], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
        require_approval: bool = True,
    ) -> YouTubeDubResult:
        workspace = _workspace_from_job_dir(job_dir)
        review_metadata = _read_json(workspace.review_metadata_path)
        review_segments = (
            refresh_segments_analysis(list(segments))
            if segments is not None
            else load_segments_json(workspace.review_segments_path)
        )
        if not review_segments:
            raise RuntimeError("Review segment list is empty.")

        if require_approval:
            unapproved = [segment.index for segment in review_segments if not segment.approved]
            if unapproved:
                raise ValueError(
                    "All segments must be approved before final render. "
                    f"Unapproved segments: {', '.join(map(str, unapproved[:12]))}"
                )
            blocking = [segment for segment in review_segments if has_blocking_warnings(segment)]
            if blocking:
                details = ", ".join(
                    f"#{segment.index}({warning_summary(segment)})" for segment in blocking[:8]
                )
                raise ValueError(f"Review still has blocking timeline issues: {details}")

        self.save_review_segments(workspace.job_dir, review_segments)
        (
            tts_model,
            voice_prompt,
            generation_config,
            reference_clip_path,
        ) = self._build_voice_prompt(
            config,
            workspace,
            review_metadata,
            progress_callback=progress_callback,
            log_callback=log_callback,
        )

        rendered_segments: list[SubtitleSegment] = [
            _clone_segment_for_output(segment) for segment in review_segments
        ]
        rendered_segment_map = {segment.index: segment for segment in rendered_segments}
        render_events: list[RenderedAudioEvent] = []
        render_groups = _build_render_groups(review_segments)
        render_groups_metadata: list[dict] = []
        total_groups = len(render_groups)
        for idx, group in enumerate(render_groups, start=1):
            first_segment = group[0]
            last_segment = group[-1]
            # How much silence exists between this group's end and the next
            # group's start?  We let the TTS audio spill into up to 80 % of
            # that gap (capped at 2 s) before triggering rubberband compression.
            _next_groups = render_groups[idx:]  # idx == current 0-based index
            _next_start = _next_groups[0][0].start_seconds if _next_groups else None
            _gap = max(0.0, (_next_start - last_segment.end_seconds) if _next_start is not None else 0.0)
            _group_window = last_segment.end_seconds - first_segment.start_seconds
            group_available_seconds = _group_window + min(_gap * 0.80, 2.0)
            self._notify(
                0.76 + 0.16 * (idx / max(1, total_groups)),
                (
                    f"Rendering dubbed clip {idx}/{total_groups} "
                    f"(segments {first_segment.index}-{last_segment.index}) ..."
                ),
                progress_callback=progress_callback,
                log_callback=log_callback,
            )

            group_text = _join_translated_segments_for_render(group)
            # Skip groups with no translated text (avoids TTS on empty input)
            if not group_text:
                logger.warning(
                    "Render group #%d [%d-%d] has no translated text — skipping TTS.",
                    idx,
                    first_segment.index,
                    last_segment.index,
                )
                continue

            if len(group) == 1:
                render_output_path = workspace.renders_dir / f"segment_{first_segment.index:04d}.wav"
            else:
                render_output_path = (
                    workspace.renders_dir
                    / f"group_{first_segment.index:04d}_{last_segment.index:04d}.wav"
                )
            render_cache_path = render_output_path.with_suffix(".json")
            render_source_segment = SubtitleSegment(
                index=first_segment.index,
                start_seconds=first_segment.start_seconds,
                end_seconds=last_segment.end_seconds,
                text=" ".join((segment.text or "").strip() for segment in group if segment.text),
                translated_text=group_text,
                draft_translated_text=group_text,
                emotion_cue=_pick_group_emotion_cue(group),
            )
            render_cache_payload = _render_cache_payload(
                segment=render_source_segment,
                config=config,
                review_metadata=review_metadata,
            )

            reuse_cached_render = False
            if (
                render_output_path.exists()
                and render_output_path.stat().st_size > 0
                and render_cache_path.exists()
            ):
                try:
                    cached_payload = _read_json(render_cache_path)
                    reuse_cached_render = cached_payload == render_cache_payload
                except Exception:
                    reuse_cached_render = False

            # Resume checkpoint: reuse only when the render settings and text match.
            if reuse_cached_render:
                logger.info(
                    "Reusing cached render for group %d-%d at %s",
                    first_segment.index,
                    last_segment.index,
                    render_output_path,
                )
                exact_render_path = render_output_path
            else:
                exact_render_path = self._render_segment_audio(
                    tts_model=tts_model,
                    voice_prompt=voice_prompt,
                    generation_config=generation_config,
                    segment=render_source_segment,
                    output_path=render_output_path,
                    available_seconds=group_available_seconds,
                )
                _write_metadata(render_cache_path, render_cache_payload)
            exact_render_path_str = str(exact_render_path)
            render_events.append(
                RenderedAudioEvent(
                    start_seconds=render_source_segment.start_seconds,
                    end_seconds=render_source_segment.end_seconds,
                    rendered_audio_path=exact_render_path_str,
                    source_segment_indices=[segment.index for segment in group],
                )
            )
            render_groups_metadata.append(
                {
                    "group_index": idx,
                    "segment_indices": [segment.index for segment in group],
                    "start_seconds": round(render_source_segment.start_seconds, 3),
                    "end_seconds": round(render_source_segment.end_seconds, 3),
                    "translated_text": group_text,
                    "rendered_audio_path": exact_render_path_str,
                    "emotion_cue": render_source_segment.emotion_cue,
                }
            )
            for segment in group:
                rendered_segment_map[segment.index].rendered_audio_path = exact_render_path_str

        bgm_source = (
            Path(review_metadata["paths"]["accompaniment_path"])
            if config.keep_background_music
            else None
        )
        self._notify(
            0.94,
            "Mixing Chinese voice-over back with the background music ...",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        dubbed_audio_path = _overlay_segments(
            bgm_source,
            render_events,
            workspace.dubbed_audio_path,
            voice_gain_db=config.voice_gain_db,
            bgm_gain_db=config.bgm_gain_db,
        )

        self._notify(
            0.97,
            "Muxing mixed audio back into the original video ...",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        dubbed_video_path = _mux_video(
            Path(review_metadata["paths"]["source_video_path"]),
            dubbed_audio_path,
            workspace.dubbed_video_path,
        )

        subtitles_path = write_srt(
            rendered_segments,
            workspace.final_subtitles_path,
            translated=True,
        )
        segments_json_path = write_segments_json(
            rendered_segments,
            workspace.final_segments_path,
        )
        final_metadata_path = _write_metadata(
            workspace.final_metadata_path,
            {
                "stage": "completed",
                "job": asdict(config),
                "render_audio_version": RENDER_AUDIO_VERSION,
                "runtime_probe": runtime_probe(),
                "title": review_metadata.get("title", ""),
                "transcript": review_metadata.get("transcript", ""),
                "review_counts": _status_counts(rendered_segments),
                "segments": [segment.to_dict() for segment in rendered_segments],
                "render_groups": render_groups_metadata,
                "paths": {
                    **review_metadata.get("paths", {}),
                    "job_dir": str(workspace.job_dir),
                    "reference_clip_path": str(reference_clip_path),
                    "dubbed_audio_path": str(dubbed_audio_path),
                    "dubbed_video_path": str(dubbed_video_path),
                    "subtitles_path": str(subtitles_path),
                    "segments_json_path": str(segments_json_path),
                },
            },
        )
        self._notify(
            1.0,
            "YouTube Chinese dubbing job finished.",
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        return YouTubeDubResult(
            job_dir=str(workspace.job_dir),
            title=review_metadata.get("title", ""),
            dubbed_video_path=str(dubbed_video_path),
            dubbed_audio_path=str(dubbed_audio_path),
            subtitles_path=str(subtitles_path),
            segments_json_path=str(segments_json_path),
            review_metadata_path=str(workspace.review_metadata_path),
            metadata_path=str(final_metadata_path),
            reference_clip_path=str(reference_clip_path),
            source_video_path=review_metadata["paths"]["source_video_path"],
            source_audio_path=review_metadata["paths"]["source_audio_path"],
        )

    def run(
        self,
        config: YouTubeDubConfig,
        *,
        progress_callback: Callable[[float, str], None] | None = None,
        log_callback: Callable[[str], None] | None = None,
    ) -> YouTubeDubResult:
        draft = self.prepare_review(
            config,
            progress_callback=progress_callback,
            log_callback=log_callback,
        )
        segments = load_segments_json(draft.review_segments_path)
        for segment in segments:
            segment.approved = True
        self.save_review_segments(draft.job_dir, segments)
        return self.render_final(
            config,
            draft.job_dir,
            segments=segments,
            progress_callback=progress_callback,
            log_callback=log_callback,
            require_approval=False,
        )
