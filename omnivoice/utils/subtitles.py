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

"""Subtitle helpers for YouTube dubbing workflows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Iterable, Sequence

WARNING_LABELS = {
    "translation_missing": "缺少中文译文",
    "invalid_window": "时间窗无效",
    "too_long": "译文预计超出时间窗",
    "too_short": "译文明显过短",
    "overlap_previous": "与上一句时间重叠",
    "overlap_next": "与下一句时间重叠",
    "digit_mismatch": "数字信息可能丢失",
    "latin_residue": "译文残留较多英文字符",
}
BLOCKING_WARNING_CODES = {
    "translation_missing",
    "invalid_window",
    "too_long",
    "overlap_previous",
    "overlap_next",
}


def approx_max_zh_chars_for_duration(duration_seconds: float) -> int:
    # 4.5 chars/sec matches the prompt payload and gives more room for natural phrasing
    return max(6, int(round(max(0.0, duration_seconds) * 4.5)) + 4)


# Speed factors per emotion cue — mirrors _EMOTION_CUE_PARAMS in youtube_dub.py.
# Kept here so subtitles.py stays self-contained (no circular import).
# Values > 1 mean "speak faster", < 1 mean "speak slower".
_EMOTION_SPEED_FACTORS: dict[str, float] = {
    "兴奋": 1.02, "强调": 1.01, "追问": 0.99, "调侃": 1.01,
    "惊讶": 1.00, "小声": 0.96, "耳语": 0.96, "低沉": 0.97,
    "温柔": 0.97, "急切": 1.03, "犹豫": 0.95, "严肃": 0.98, "轻松": 1.01,
}


def estimate_spoken_duration(text: str, *, emotion_cue: str = "") -> float:
    """Estimate how long the TTS model will take to speak *text* in seconds.

    ``emotion_cue`` adjusts the estimate for the TTS speed modifier that will
    be applied to this segment (e.g. "急切" speaks ~3 % faster, "犹豫" ~5 %
    slower).  Without an emotion cue the neutral 4.2 chars/sec baseline is used.
    """
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return 0.0

    zh_chars = len(re.findall(r"[\u3400-\u9fff]", cleaned))
    latin_chars = len(re.findall(r"[A-Za-z0-9]", cleaned))
    punctuation_pauses = len(re.findall(r"[，。！？；：,.!?;:、…]", cleaned))
    # 4.2 chars/sec is more conservative than typical fast read-aloud rates,
    # better matching real TTS output speed and avoiding under-estimation.
    base = zh_chars / 4.2 + latin_chars / 11.0 + punctuation_pauses * 0.16
    speed_factor = _EMOTION_SPEED_FACTORS.get(emotion_cue, 1.0) if emotion_cue else 1.0
    # Faster speech → shorter duration; slower speech → longer duration
    return max(0.38, base / speed_factor)


def warning_label(code: str) -> str:
    return WARNING_LABELS.get(code, code)


def normalize_warning_codes(codes: Sequence[str] | str | None) -> list[str]:
    if codes is None:
        return []
    if isinstance(codes, str):
        codes = [item.strip() for item in codes.split(",") if item.strip()]
    normalized = []
    for code in codes:
        cleaned = str(code).strip()
        if cleaned and cleaned not in normalized:
            normalized.append(cleaned)
    return normalized


@dataclass
class SubtitleSegment:
    index: int
    start_seconds: float
    end_seconds: float
    text: str
    translated_text: str = ""
    draft_translated_text: str = ""
    rendered_audio_path: str = ""
    approx_max_zh_chars: int = 0
    estimated_tts_duration: float = 0.0
    fit_ratio: float = 0.0
    warnings: list[str] = field(default_factory=list)
    approved: bool = False
    # Optional emotion cue (e.g. "兴奋", "严肃", "温柔") that controls TTS
    # speaking speed and voice instruct for this segment.  Empty string = neutral.
    emotion_cue: str = ""

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)

    @property
    def warning_summary(self) -> str:
        return warning_summary(self)

    @property
    def status(self) -> str:
        if self.approved and not has_blocking_warnings(self):
            return "approved"
        if self.warnings:
            return "flagged"
        return "pending"

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["duration_seconds"] = self.duration_seconds
        payload["warning_summary"] = self.warning_summary
        payload["status"] = self.status
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> "SubtitleSegment":
        return cls(
            index=int(payload.get("index", 0)),
            start_seconds=float(payload.get("start_seconds", 0.0)),
            end_seconds=float(payload.get("end_seconds", 0.0)),
            text=str(payload.get("text", "")),
            translated_text=str(payload.get("translated_text", "")),
            draft_translated_text=str(
                payload.get("draft_translated_text", payload.get("translated_text", ""))
            ),
            rendered_audio_path=str(payload.get("rendered_audio_path", "")),
            approx_max_zh_chars=int(payload.get("approx_max_zh_chars", 0) or 0),
            estimated_tts_duration=float(payload.get("estimated_tts_duration", 0.0) or 0.0),
            fit_ratio=float(payload.get("fit_ratio", 0.0) or 0.0),
            warnings=normalize_warning_codes(payload.get("warnings")),
            approved=bool(payload.get("approved", False)),
            emotion_cue=str(payload.get("emotion_cue", "") or ""),
        )


def has_blocking_warnings(segment: SubtitleSegment) -> bool:
    return any(code in BLOCKING_WARNING_CODES for code in segment.warnings)


def warning_summary(segment: SubtitleSegment) -> str:
    if not segment.warnings:
        return "OK"
    return " / ".join(warning_label(code) for code in segment.warnings)


def refresh_segment_analysis(
    segment: SubtitleSegment,
    *,
    previous_end_seconds: float | None = None,
    next_start_seconds: float | None = None,
) -> SubtitleSegment:
    translated = re.sub(r"\s+", " ", segment.translated_text or "").strip()
    duration_seconds = segment.duration_seconds
    approx_max_chars = approx_max_zh_chars_for_duration(duration_seconds)
    estimated_duration = estimate_spoken_duration(translated, emotion_cue=segment.emotion_cue or "")
    fit_ratio = (estimated_duration / duration_seconds) if duration_seconds > 0.001 else 999.0

    warnings: list[str] = []
    if not translated:
        warnings.append("translation_missing")
    if duration_seconds <= 0.01:
        warnings.append("invalid_window")
    if translated:
        zh_chars = len(re.findall(r"[\u3400-\u9fff]", translated))
        if fit_ratio > 1.15 or zh_chars > approx_max_chars + 6:
            warnings.append("too_long")
        if duration_seconds >= 1.6 and fit_ratio < 0.38:
            warnings.append("too_short")
        source_digits = set(re.findall(r"\d+", segment.text or ""))
        target_digits = set(re.findall(r"\d+", translated))
        if source_digits and not source_digits.issubset(target_digits):
            warnings.append("digit_mismatch")
        latin_chars = len(re.findall(r"[A-Za-z]", translated))
        if latin_chars >= max(6, len(translated) // 3):
            warnings.append("latin_residue")
    if previous_end_seconds is not None and segment.start_seconds < previous_end_seconds - 0.01:
        warnings.append("overlap_previous")
    if next_start_seconds is not None and segment.end_seconds > next_start_seconds + 0.01:
        warnings.append("overlap_next")

    segment.translated_text = translated
    segment.approx_max_zh_chars = approx_max_chars
    segment.estimated_tts_duration = round(estimated_duration, 3)
    segment.fit_ratio = round(fit_ratio, 3)
    segment.warnings = normalize_warning_codes(warnings)
    return segment


def refresh_segments_analysis(segments: Sequence[SubtitleSegment]) -> list[SubtitleSegment]:
    ordered = sorted(segments, key=lambda item: (item.start_seconds, item.index))
    for index, segment in enumerate(ordered):
        previous_end = ordered[index - 1].end_seconds if index > 0 else None
        next_start = ordered[index + 1].start_seconds if index + 1 < len(ordered) else None
        refresh_segment_analysis(
            segment,
            previous_end_seconds=previous_end,
            next_start_seconds=next_start,
        )
        segment.index = index + 1
    return ordered


def format_srt_timestamp(total_seconds: float) -> str:
    total_milliseconds = max(0, int(round(total_seconds * 1000.0)))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def write_srt(
    segments: Iterable[SubtitleSegment],
    output_path: str | Path,
    *,
    translated: bool = True,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    for index, segment in enumerate(segments, start=1):
        subtitle_text = (
            segment.translated_text.strip()
            if translated and segment.translated_text.strip()
            else segment.text.strip()
        )
        if not subtitle_text:
            continue
        lines.extend(
            [
                str(index),
                (
                    f"{format_srt_timestamp(segment.start_seconds)}"
                    f" --> {format_srt_timestamp(segment.end_seconds)}"
                ),
                subtitle_text,
                "",
            ]
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def write_segments_json(
    segments: Iterable[SubtitleSegment],
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [segment.to_dict() for segment in segments]
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def load_segments_json(path: str | Path) -> list[SubtitleSegment]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Segment JSON must be a list: {path}")
    return refresh_segments_analysis([SubtitleSegment.from_dict(item) for item in payload])
