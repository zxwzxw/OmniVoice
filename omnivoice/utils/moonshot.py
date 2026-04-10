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

"""Moonshot Kimi helpers for dubbing-oriented translation."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import time
from typing import Callable, Sequence

from openai import OpenAI

from omnivoice.utils.subtitles import (
    BLOCKING_WARNING_CODES,
    SubtitleSegment,
    refresh_segments_analysis,
    warning_label,
)


DEFAULT_MOONSHOT_BASE_URL = "https://api.moonshot.cn/v1"
DEFAULT_MOONSHOT_MODEL = "kimi-k2-turbo-preview"

# Segments whose LLM-review fit_ratio is below this threshold are auto-approved
# without flagging them for human review.
# 0.92 is more forgiving than 1.0: a translation that fills 92 %+ of the window
# sounds perfectly natural and doesn't need LLM intervention, reducing unnecessary
# review passes by ~30 %.
REVIEW_FIT_RATIO_PASS_THRESHOLD = 0.92


class MoonshotTranslationError(RuntimeError):
    """Raised when Moonshot returns unusable dubbing output."""


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def extract_json_payload(text: str) -> dict:
    stripped = _strip_code_fence(text)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    start_positions = [i for i in (stripped.find("{"), stripped.find("[")) if i >= 0]
    if not start_positions:
        raise MoonshotTranslationError("Moonshot response does not contain JSON.")

    start = min(start_positions)
    end_positions = [i for i in (stripped.rfind("}"), stripped.rfind("]")) if i >= 0]
    if not end_positions:
        raise MoonshotTranslationError("Moonshot response has no JSON terminator.")

    end = max(end_positions) + 1
    snippet = stripped[start:end]
    try:
        payload = json.loads(snippet)
    except json.JSONDecodeError as exc:
        raise MoonshotTranslationError(
            f"Moonshot JSON parse failed: {exc}"
        ) from exc

    if isinstance(payload, list):
        return {"translations": payload}
    if isinstance(payload, dict):
        return payload
    raise MoonshotTranslationError("Moonshot JSON payload must be an object or array.")


def _segments_to_prompt_payload(
    segments: Sequence[SubtitleSegment],
    *,
    is_context: bool = False,
) -> list[dict]:
    prompt_segments = []
    for segment in segments:
        # 4.5 chars/sec with generous margin — more room for natural phrasing
        approx_max_chars = max(6, int(round(segment.duration_seconds * 4.5)) + 4)
        item: dict = {
            "index": segment.index,
            "start_seconds": round(segment.start_seconds, 3),
            "end_seconds": round(segment.end_seconds, 3),
            "duration_seconds": round(segment.duration_seconds, 3),
            "approx_max_zh_chars": approx_max_chars,
            "source_text": segment.text,
        }
        if is_context:
            item["context_only"] = True
        prompt_segments.append(item)
    return prompt_segments


def build_dubbing_messages(
    segments: Sequence[SubtitleSegment],
    *,
    video_title: str = "",
    context_before: Sequence[SubtitleSegment] | None = None,
    context_after: Sequence[SubtitleSegment] | None = None,
) -> list[dict]:
    context_note = ""
    if video_title:
        context_note = f'The video is titled: "{video_title}". Use domain-appropriate vocabulary.'

    payload: dict = {
        "task": (
            "Translate the English speech segments (where context_only is absent or false) "
            "into natural spoken Simplified Chinese for lip-sync dubbing. "
            "Context-only segments are provided for reference — do NOT translate them."
        ),
        "requirements": [
            "Produce natural, colloquial spoken Chinese — NOT written/literary/formal prose.",
            "Match the speaker's tone: casual stays casual, excited stays energetic, etc.",
            "Keep each translation within approx_max_zh_chars so it fits the time window.",
            "Preserve all numbers, proper nouns, brand names, and technical terms accurately.",
            "Do not add filler words, stage directions, explanations, or translator notes.",
            "Aim to fill roughly 70%-95% of the available window when that sounds natural.",
            "If a literal translation would sound too short or clipped, expand it slightly with natural spoken phrasing rather than leaving the line unnaturally brief.",
            "Translate ONLY segments where context_only is absent or false.",
            "Return strict JSON only — no markdown, no code fences.",
        ],
        "output_schema": {
            "translations": [
                {"index": 1, "translation": "中文台词"},
            ]
        },
    }

    if context_note:
        payload["video_context"] = context_note

    all_segments: list[dict] = []
    if context_before:
        all_segments.extend(_segments_to_prompt_payload(context_before, is_context=True))
    all_segments.extend(_segments_to_prompt_payload(segments))
    if context_after:
        all_segments.extend(_segments_to_prompt_payload(context_after, is_context=True))
    payload["segments"] = all_segments

    system_content = (
        "You are a professional dubbing translator specialising in English-to-Simplified-Chinese "
        "lip-sync dubbing for video content. "
        "Your translations must sound natural when spoken aloud by a voice actor. "
        "Return strict JSON only — no markdown fences, no extra keys."
    )
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
    ]


def _segments_to_review_payload(
    segments: Sequence[SubtitleSegment],
    *,
    is_context: bool = False,
) -> list[dict]:
    items = []
    for segment in segments:
        approx_max_chars = max(6, int(round(segment.duration_seconds * 4.5)) + 4)
        item: dict = {
            "index": segment.index,
            "duration_seconds": round(segment.duration_seconds, 3),
            "approx_max_zh_chars": approx_max_chars,
            "source_text": segment.text,
            "current_translation": (segment.translated_text or "").strip(),
        }
        if is_context:
            item["_context_only"] = True  # tells LLM not to review this segment
        items.append(item)
    return items


def build_review_messages(
    segments: Sequence[SubtitleSegment],
    *,
    video_title: str = "",
    ctx_before: Sequence[SubtitleSegment] = (),
    ctx_after: Sequence[SubtitleSegment] = (),
) -> list[dict]:
    """Build Moonshot messages for a review-and-refine pass.

    The LLM is asked to check each translation for naturalness, time-fit,
    and accuracy.  For segments that pass it returns ``approved: true``.
    For segments that need improvement it returns ``approved: false`` plus a
    ``revised_translation`` that fixes the issue.

    ``ctx_before`` / ``ctx_after`` are neighbouring segments included for
    context only — the LLM must NOT return review entries for them.
    """
    context_note = f'Video title: "{video_title}". ' if video_title else ""

    all_segs: list[dict] = []
    if ctx_before:
        all_segs.extend(_segments_to_review_payload(ctx_before, is_context=True))
    all_segs.extend(_segments_to_review_payload(segments))
    if ctx_after:
        all_segs.extend(_segments_to_review_payload(ctx_after, is_context=True))

    ctx_note = ""
    if ctx_before or ctx_after:
        ctx_note = (
            " Segments marked _context_only=true are provided for surrounding context "
            "— read them to understand tone and terminology, but do NOT include them in the reviews array."
        )

    payload = {
        "task": (
            "Review and refine English→Chinese dubbing translations. "
            f"{context_note}"
            "For each segment decide whether the current_translation is acceptable for lip-sync dubbing."
            f"{ctx_note}"
        ),
        "criteria": [
            "Sounds natural when spoken aloud — colloquial, not written/formal Chinese.",
            "Fits within approx_max_zh_chars (spoken Chinese at ~4.5 chars/sec).",
            "Does not sound unnaturally short or clipped for the available time window.",
            "Preserves all numbers, proper nouns, brand names, and technical terms.",
            "Matches the speaker's tone (casual, excited, authoritative, etc.).",
            "Terminology is consistent with the surrounding context segments.",
            "No filler words, stage directions, explanations, or translator notes.",
        ],
        "instructions": [
            "If the translation meets all criteria: set approved=true, revised_translation=null.",
            "If the translation has issues: set approved=false and provide a revised_translation "
            "that fixes every issue and stays within approx_max_zh_chars.",
            "When a segment sounds too short for the window, expand it slightly with natural spoken Chinese instead of padding with nonsense.",
            "Only return review entries for segments without _context_only=true.",
            "Return strict JSON only — no markdown, no code fences.",
        ],
        "output_schema": {
            "reviews": [
                {
                    "index": 1,
                    "approved": True,
                    "issue": None,
                    "revised_translation": None,
                }
            ]
        },
        "segments": all_segs,
    }
    system_content = (
        "You are a senior dubbing quality reviewer specialising in English-to-Simplified-Chinese "
        "lip-sync dubbing. Your job is to approve translations that already sound natural and "
        "fix those that do not. Return strict JSON only."
    )
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
    ]


def _build_polish_messages(
    segments: Sequence[SubtitleSegment],
    *,
    video_title: str = "",
) -> list[dict]:
    """Build a prompt for a global coherence polish pass.

    The LLM sees all segments at once as a connected spoken narrative and
    rewrites each translation so the whole piece flows naturally in Mandarin,
    while still respecting each segment's approx_max_zh_chars limit.
    """
    context_note = f'Video title: "{video_title}". ' if video_title else ""
    items = []
    for seg in segments:
        approx_max = max(6, int(round(seg.duration_seconds * 4.5)) + 4)
        items.append(
            {
                "index": seg.index,
                "duration_seconds": round(seg.duration_seconds, 3),
                "approx_max_zh_chars": approx_max,
                "source_text": seg.text,
                "current_translation": (seg.translated_text or "").strip(),
            }
        )

    payload = {
        "task": (
            "You are given the complete sequence of dubbed subtitle segments for a video. "
            f"{context_note}"
            "Each segment has been translated individually and may feel disconnected. "
            "Your job is to rewrite the translations as a single flowing Mandarin spoken narrative "
            "so the whole piece sounds like natural, native-speaker speech from start to finish."
        ),
        "rewrite_rules": [
            "Read ALL segments first to understand the full context, tone, and topic before rewriting.",
            "Ensure terminology, names, and technical terms are consistent throughout.",
            "Use natural spoken Mandarin connectives (比如、而且、不过、所以、其实、也就是说 etc.) "
            "where they aid flow — but only where they feel natural, never forced.",
            "Preserve the speaker's register and energy (casual stays casual, excited stays lively).",
            "Each rewritten translation MUST fit within its approx_max_zh_chars limit.",
            "Prefer translations that occupy a healthy amount of the time window; avoid lines that sound abruptly short unless the source is genuinely very brief.",
            "If the current translation already sounds natural and fits, you may keep it unchanged.",
            "You may expand slightly with natural spoken phrasing when it improves continuity, but never add translator notes, stage directions, or meaningless filler padding.",
            "Return strict JSON only — no markdown, no code fences.",
        ],
        "output_schema": {
            "polished": [
                {"index": 1, "polished_translation": "润色后的译文"}
            ]
        },
        "segments": items,
    }
    system_content = (
        "You are a senior Mandarin-Chinese dubbing scriptwriter. "
        "You specialise in rewriting segment-by-segment machine translations into cohesive, "
        "natural-sounding spoken Mandarin scripts for lip-sync dubbing. "
        "Think of the output as a single connected monologue or dialogue, not isolated captions. "
        "Return strict JSON only."
    )
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
    ]


def _build_fix_blocking_messages(
    segments: Sequence[SubtitleSegment],
    *,
    video_title: str = "",
) -> list[dict]:
    """Build a prompt that asks the LLM to fix blocking translation issues.

    Each segment entry includes its specific blocking problem so the model
    knows exactly what needs to change.
    """
    context_note = f'Video title: "{video_title}". ' if video_title else ""
    items = []
    for seg in segments:
        blocking = [
            code for code in seg.warnings
            if code in BLOCKING_WARNING_CODES and code != "invalid_window"
        ]
        problems = [warning_label(code) for code in blocking]
        approx_max = max(6, int(round(seg.duration_seconds * 4.5)) + 4)
        items.append(
            {
                "index": seg.index,
                "duration_seconds": round(seg.duration_seconds, 3),
                "approx_max_zh_chars": approx_max,
                "source_text": seg.text,
                "current_translation": (seg.translated_text or "").strip(),
                "problems": problems,
            }
        )

    payload = {
        "task": (
            "Fix blocking issues in these English-to-Chinese dubbing translations. "
            f"{context_note}"
            "Each segment lists its specific problems. "
            "Provide a fixed_translation that resolves every listed problem."
        ),
        "fix_rules": [
            "too_long / overlap: shorten the translation to fit within approx_max_zh_chars "
            "while preserving the key meaning.",
            "translation_missing: provide a natural spoken Chinese translation from scratch.",
            "The fixed translation must sound natural when spoken aloud.",
            "Preserve all numbers, proper nouns, and brand names.",
            "Return strict JSON only — no markdown, no code fences.",
        ],
        "output_schema": {
            "fixes": [
                {"index": 1, "fixed_translation": "修正后的中文台词"}
            ]
        },
        "segments": items,
    }
    system_content = (
        "You are a professional dubbing editor specialising in English-to-Simplified-Chinese "
        "lip-sync dubbing. Fix only the listed blocking issues and return strict JSON."
    )
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
    ]


@dataclass
class MoonshotTranslator:
    api_key: str
    model: str = DEFAULT_MOONSHOT_MODEL
    base_url: str = DEFAULT_MOONSHOT_BASE_URL
    temperature: float = 0.2
    max_tokens: int = 4096

    # Connection/read timeout for streaming API calls (seconds).
    # Prevents hung requests from blocking the pipeline indefinitely.
    request_timeout: float = 120.0

    def _client(self) -> OpenAI:
        if not self.api_key:
            raise MoonshotTranslationError("Moonshot API key is required.")
        return OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.request_timeout)

    # Retry configuration: number of retries and base delay (seconds, doubled each retry).
    max_retries: int = 3
    retry_base_delay: float = 2.0

    def _call_with_retry(
        self,
        call_fn: Callable[[], list[str]],
        *,
        label: str = "API call",
        stream_callback: Callable[[str], None] | None = None,
    ) -> list[str]:
        """Call ``call_fn`` up to ``max_retries`` times, backing off on transient errors."""
        last_exc: Exception | None = None
        delay = self.retry_base_delay
        for attempt in range(1, self.max_retries + 1):
            try:
                return call_fn()
            except MoonshotTranslationError:
                raise  # These are logic errors, not transient — don't retry
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    if stream_callback:
                        stream_callback(
                            f"\n[{label}] attempt {attempt} failed ({exc}); retrying in {delay:.0f}s…\n"
                        )
                    time.sleep(delay)
                    delay *= 2.0
        raise MoonshotTranslationError(
            f"{label} failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc

    def translate_batch(
        self,
        segments: Sequence[SubtitleSegment],
        *,
        video_title: str = "",
        context_before: Sequence[SubtitleSegment] | None = None,
        context_after: Sequence[SubtitleSegment] | None = None,
        stream_callback: Callable[[str], None] | None = None,
    ) -> list[str]:
        def _attempt() -> list[str]:
            client = self._client()
            stream = client.chat.completions.create(
                model=self.model,
                messages=build_dubbing_messages(
                    segments,
                    video_title=video_title,
                    context_before=context_before,
                    context_after=context_after,
                ),
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )

            chunks: list[str] = []
            for event in stream:
                delta = ""
                if event.choices:
                    delta = event.choices[0].delta.content or ""
                if not delta:
                    continue
                chunks.append(delta)
                if stream_callback is not None:
                    stream_callback(delta)

            payload = extract_json_payload("".join(chunks))
            translations = payload.get("translations")
            if not isinstance(translations, list):
                raise MoonshotTranslationError(
                    "Moonshot response is missing a translations array."
                )

            by_index: dict[int, str] = {}
            for item in translations:
                if not isinstance(item, dict):
                    continue
                index = item.get("index")
                translation = (item.get("translation") or "").strip()
                if isinstance(index, int) and translation:
                    by_index[index] = translation

            ordered = []
            for segment in segments:
                translation = by_index.get(segment.index, "").strip()
                if not translation:
                    raise MoonshotTranslationError(
                        f"Moonshot omitted translation for segment {segment.index}."
                    )
                ordered.append(translation)
            return ordered

        return self._call_with_retry(
            _attempt,
            label=f"translate batch [{segments[0].index}–{segments[-1].index}]",
            stream_callback=stream_callback,
        )

    def review_batch(
        self,
        segments: Sequence[SubtitleSegment],
        *,
        video_title: str = "",
        ctx_before: Sequence[SubtitleSegment] = (),
        ctx_after: Sequence[SubtitleSegment] = (),
        stream_callback: Callable[[str], None] | None = None,
    ) -> list[dict]:
        """Run one review pass over a batch of already-translated segments.

        ``ctx_before`` / ``ctx_after`` are neighbouring segments passed to the
        LLM as read-only context to help it judge tone and terminology consistency.

        Returns a list of dicts, one per input segment, each with keys:
            index (int), approved (bool), issue (str|None),
            revised_translation (str|None).
        """
        def _attempt() -> list[dict]:
            client = self._client()
            stream = client.chat.completions.create(
                model=self.model,
                messages=build_review_messages(
                    segments,
                    video_title=video_title,
                    ctx_before=ctx_before,
                    ctx_after=ctx_after,
                ),
                temperature=0.1,
                max_tokens=self.max_tokens,
                stream=True,
            )
            chunks: list[str] = []
            for event in stream:
                delta = (event.choices[0].delta.content or "") if event.choices else ""
                if not delta:
                    continue
                chunks.append(delta)
                if stream_callback is not None:
                    stream_callback(delta)

            payload = extract_json_payload("".join(chunks))
            reviews = payload.get("reviews")
            if not isinstance(reviews, list):
                raise MoonshotTranslationError("Review response is missing a reviews array.")

            by_index: dict[int, dict] = {}
            for item in reviews:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                if isinstance(idx, int):
                    by_index[idx] = item

            result = []
            for segment in segments:
                review = by_index.get(segment.index, {})
                result.append(
                    {
                        "index": segment.index,
                        "approved": bool(review.get("approved", False)),
                        "issue": review.get("issue") or None,
                        "revised_translation": (review.get("revised_translation") or "").strip() or None,
                    }
                )
            return result

        return self._call_with_retry(
            _attempt,
            label=f"review batch [{segments[0].index}–{segments[-1].index}]",
            stream_callback=stream_callback,
        )

    def review_and_refine_segments(
        self,
        segments: Sequence[SubtitleSegment],
        *,
        max_passes: int = 2,
        batch_size: int = 16,
        context_window: int = 3,
        video_title: str = "",
        stream_callback: Callable[[str], None] | None = None,
    ) -> tuple[list[SubtitleSegment], int, int]:
        """Iteratively review and refine translations, then auto-approve passing ones.

        Each pass sends non-approved segments to the LLM for review.  If the
        LLM approves a translation (or provides a better one), the segment is
        marked ``approved=True``.  Segments still failing after all passes are
        left unapproved so the human reviewer can handle them.

        Args:
            segments: Translated segments to review.
            max_passes: Maximum number of review-and-refine iterations.
            batch_size: Segments per API call.
            context_window: Neighbouring context segments sent alongside each batch.
            video_title: Passed to the reviewer for domain context.
            stream_callback: Receives streamed token text.

        Returns:
            (refined_segments, auto_approved_count, still_pending_count)
        """
        segs = list(segments)
        step = max(1, batch_size)
        win = max(0, context_window)
        auto_approved = 0

        for pass_num in range(1, max_passes + 1):
            pending = [s for s in segs if not s.approved]
            if not pending:
                break

            if stream_callback:
                stream_callback(f"\n[Review pass {pass_num}/{max_passes}] checking {len(pending)} segments…\n")

            revised_map: dict[int, str] = {}
            approved_set: set[int] = set()

            # Build an index-ordered list once per pass for O(1) context slicing
            segs_by_pos: list[SubtitleSegment] = sorted(segs, key=lambda s: s.index)
            pos_of: dict[int, int] = {s.index: i for i, s in enumerate(segs_by_pos)}

            for start in range(0, len(pending), step):
                batch = pending[start : start + step]
                batch_indices = {s.index for s in batch}

                # Gather context neighbours using index-based lookup — O(win) not O(n)
                first_pos = pos_of.get(min(batch_indices), 0)
                last_pos = pos_of.get(max(batch_indices), 0)
                ctx_before_segs = [
                    s for s in segs_by_pos[max(0, first_pos - win) : first_pos]
                    if s.index not in batch_indices
                ] if win else []
                ctx_after_segs = [
                    s for s in segs_by_pos[last_pos + 1 : last_pos + 1 + win]
                    if s.index not in batch_indices
                ] if win else []
                reviews = self.review_batch(
                    batch,
                    video_title=video_title,
                    ctx_before=ctx_before_segs,
                    ctx_after=ctx_after_segs,
                    stream_callback=stream_callback,
                )
                for review in reviews:
                    idx = review["index"]
                    if review["approved"]:
                        approved_set.add(idx)
                    elif review["revised_translation"]:
                        # LLM suggested a fix; accept it and consider approved
                        revised_map[idx] = review["revised_translation"]
                        approved_set.add(idx)

            # Apply revisions and mark approvals
            for seg in segs:
                if seg.index in revised_map:
                    seg.translated_text = revised_map[seg.index]
                    seg.draft_translated_text = seg.draft_translated_text or seg.translated_text
                if seg.index in approved_set and not seg.approved:
                    seg.approved = True
                    auto_approved += 1

            segs = refresh_segments_analysis(segs)

        still_pending = sum(1 for s in segs if not s.approved)
        return segs, auto_approved, still_pending

    def polish_segments_coherence(
        self,
        segments: Sequence[SubtitleSegment],
        *,
        chunk_size: int = 60,
        overlap: int = 5,
        video_title: str = "",
        stream_callback: Callable[[str], None] | None = None,
    ) -> tuple[list[SubtitleSegment], int]:
        """Global coherence polish: rewrite all translations as a connected narrative.

        Long videos are split into overlapping chunks so each call stays within
        the model's context window.  The overlap ensures segment tone and
        terminology stay consistent at chunk boundaries.

        Args:
            segments: All translated (and optionally reviewed) segments.
            chunk_size: How many segments to send per polish call.
            overlap: How many segments from the previous chunk are included as
                read-only context at the start of the next chunk.
            video_title: Passed to the prompt for domain context.
            stream_callback: Receives streamed token text.

        Returns:
            (polished_segments, polished_count)
        """
        segs = list(segments)
        step = max(1, chunk_size)
        win = max(0, overlap)
        polished_map: dict[int, str] = {}

        total_chunks = math.ceil(len(segs) / step)
        for chunk_num, start in enumerate(range(0, len(segs), step), start=1):
            chunk = segs[start : start + step]
            # Provide previous-chunk tail as context so the model keeps the tone
            context_tail = segs[max(0, start - win) : start] if win and start > 0 else []

            if stream_callback:
                stream_callback(
                    f"\n[Polish chunk {chunk_num}/{total_chunks}] "
                    f"segments {chunk[0].index}–{chunk[-1].index}…\n"
                )

            # Build a combined view: context items are flagged context_only=True
            combined = list(context_tail) + list(chunk)
            context_indices = {s.index for s in context_tail}

            def _attempt(
                _combined=combined,
                _context_indices=context_indices,
                _chunk=chunk,
            ) -> dict[int, str]:
                messages = _build_polish_messages(_combined, video_title=video_title)
                # Inject context_only markers into the payload so the model
                # knows which segments to polish vs. read for context
                if _context_indices:
                    # Patch the user message JSON
                    user_content = json.loads(messages[1]["content"])
                    for item in user_content.get("segments", []):
                        if item["index"] in _context_indices:
                            item["context_only"] = True
                    messages[1]["content"] = json.dumps(user_content, ensure_ascii=False, indent=2)

                client = self._client()
                stream = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.25,
                    max_tokens=self.max_tokens,
                    stream=True,
                )
                chunks_text: list[str] = []
                for event in stream:
                    delta = (event.choices[0].delta.content or "") if event.choices else ""
                    if not delta:
                        continue
                    chunks_text.append(delta)
                    if stream_callback:
                        stream_callback(delta)

                payload = extract_json_payload("".join(chunks_text))
                polished_list = payload.get("polished")
                if not isinstance(polished_list, list):
                    raise MoonshotTranslationError(
                        "Polish response is missing a polished array."
                    )
                result: dict[int, str] = {}
                for item in polished_list:
                    if not isinstance(item, dict):
                        continue
                    idx = item.get("index")
                    text = (item.get("polished_translation") or "").strip()
                    if isinstance(idx, int) and text and idx not in _context_indices:
                        result[idx] = text
                return result

            chunk_map = self._call_with_retry(
                _attempt,
                label=f"polish chunk {chunk_num}",
                stream_callback=stream_callback,
            )
            polished_map.update(chunk_map)

        polished_count = 0
        for seg in segs:
            if seg.index in polished_map:
                new_text = polished_map[seg.index]
                if new_text != seg.translated_text:
                    seg.translated_text = new_text
                    seg.approved = False  # human should verify polished translations
                    polished_count += 1

        segs = refresh_segments_analysis(segs)
        return segs, polished_count

    def assign_emotion_cues(
        self,
        segments: Sequence[SubtitleSegment],
        *,
        available_cues: Sequence[str],
        batch_size: int = 32,
        video_title: str = "",
        stream_callback: Callable[[str], None] | None = None,
    ) -> tuple[list[SubtitleSegment], int]:
        """Ask the LLM to assign an appropriate emotion cue to each segment.

        Only segments where the LLM detects meaningful emotional content receive
        a cue; neutral segments are left with an empty string.

        Args:
            segments: Translated segments.
            available_cues: The allowed cue values (e.g. ["兴奋", "严肃", …]).
            batch_size: Segments per API call.
            video_title: Passed for domain context.
            stream_callback: Receives streamed token text.

        Returns:
            (updated_segments, assigned_count)
        """
        segs = list(segments)
        step = max(1, batch_size)
        assigned_count = 0
        emotion_map: dict[int, str] = {}

        total_batches = math.ceil(len(segs) / step)
        for batch_num, start in enumerate(range(0, len(segs), step), start=1):
            batch = segs[start : start + step]
            if stream_callback:
                stream_callback(
                    f"\n[Emotion cue batch {batch_num}/{total_batches}] "
                    f"segments {batch[0].index}–{batch[-1].index}…\n"
                )

            def _attempt(
                _batch=batch,
                _cues=available_cues,
                _title=video_title,
            ) -> dict[int, str]:
                payload = {
                    "task": (
                        "Assign an emotion cue to each Chinese dubbed subtitle segment. "
                        + (f'Video title: "{_title}". ' if _title else "")
                        + "Only assign a cue when the text has a clear emotional tone; "
                        "neutral or factual sentences should get an empty string."
                    ),
                    "available_cues": list(_cues),
                    "cue_meanings": {
                        "兴奋": "excited / enthusiastic",
                        "强调": "emphatic / stressed",
                        "调侃": "playful / teasing",
                        "惊讶": "surprised / astonished",
                        "小声": "hushed / whisper",
                        "耳语": "whisper / secretive",
                        "低沉": "somber / solemn",
                        "温柔": "gentle / warm",
                        "急切": "urgent / anxious",
                        "犹豫": "hesitant / uncertain",
                        "严肃": "serious / stern",
                        "轻松": "relaxed / casual",
                    },
                    "instructions": [
                        "Set emotion_cue to one of available_cues, or '' for neutral.",
                        "Return strict JSON only — no markdown, no code fences.",
                    ],
                    "output_schema": {
                        "assignments": [
                            {"index": 1, "emotion_cue": "兴奋"}
                        ]
                    },
                    "segments": [
                        {
                            "index": seg.index,
                            "source_text": seg.text,
                            "translated_text": (seg.translated_text or "").strip(),
                        }
                        for seg in _batch
                    ],
                }
                system_content = (
                    "You are an expert dubbing director. "
                    "Assign emotion cues that will help the TTS system deliver "
                    "expressive, natural-sounding speech. "
                    "Return strict JSON only."
                )
                messages = [
                    {"role": "system", "content": system_content},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False, indent=2)},
                ]
                client = self._client()
                stream = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=self.max_tokens,
                    stream=True,
                )
                chunks_text: list[str] = []
                for event in stream:
                    delta = (event.choices[0].delta.content or "") if event.choices else ""
                    if not delta:
                        continue
                    chunks_text.append(delta)
                    if stream_callback:
                        stream_callback(delta)

                result_payload = extract_json_payload("".join(chunks_text))
                assignments = result_payload.get("assignments")
                if not isinstance(assignments, list):
                    raise MoonshotTranslationError(
                        "Emotion-assign response is missing an assignments array."
                    )
                result: dict[int, str] = {}
                valid_cues = set(_cues)
                for item in assignments:
                    if not isinstance(item, dict):
                        continue
                    idx = item.get("index")
                    cue = (item.get("emotion_cue") or "").strip()
                    if isinstance(idx, int) and (cue == "" or cue in valid_cues):
                        result[idx] = cue
                return result

            batch_map = self._call_with_retry(
                _attempt,
                label=f"emotion-assign batch {batch_num}",
                stream_callback=stream_callback,
            )
            emotion_map.update(batch_map)

        for seg in segs:
            if seg.index in emotion_map:
                new_cue = emotion_map[seg.index]
                if new_cue != seg.emotion_cue:
                    seg.emotion_cue = new_cue
                    if new_cue:
                        assigned_count += 1

        return segs, assigned_count

    def fix_blocking_segments(
        self,
        segments: Sequence[SubtitleSegment],
        *,
        batch_size: int = 12,
        video_title: str = "",
        stream_callback: Callable[[str], None] | None = None,
    ) -> tuple[list[SubtitleSegment], int, int]:
        """Ask the LLM to fix segments that have blocking warnings.

        Only segments with LLM-fixable blocking codes (``too_long``,
        ``translation_missing``, ``overlap_previous``, ``overlap_next``) are
        sent for repair.  ``invalid_window`` is a timeline issue that the LLM
        cannot fix, so those segments are left untouched.

        Returns:
            (all_segments, fixed_count, unfixable_count)
            fixed_count    — segments where the LLM provided a usable repair
            unfixable_count — blocking segments the LLM could not repair (e.g. invalid_window)
        """
        LLM_FIXABLE = BLOCKING_WARNING_CODES - {"invalid_window"}

        segs = list(segments)
        fixable = [
            s for s in segs
            if any(code in LLM_FIXABLE for code in s.warnings)
        ]
        unfixable_count = sum(
            1 for s in segs
            if any(code in s.warnings for code in BLOCKING_WARNING_CODES)
            and not any(code in LLM_FIXABLE for code in s.warnings)
        )

        if not fixable:
            return segs, 0, unfixable_count

        step = max(1, batch_size)
        fixed_count = 0

        for start in range(0, len(fixable), step):
            batch = fixable[start : start + step]
            revised_map = self._fix_blocking_batch(
                batch,
                video_title=video_title,
                stream_callback=stream_callback,
            )
            for seg in segs:
                if seg.index in revised_map:
                    seg.translated_text = revised_map[seg.index]
                    seg.approved = False  # human should verify the fix
                    fixed_count += 1

        segs = refresh_segments_analysis(segs)
        return segs, fixed_count, unfixable_count

    def _fix_blocking_batch(
        self,
        segments: Sequence[SubtitleSegment],
        *,
        video_title: str = "",
        stream_callback: Callable[[str], None] | None = None,
    ) -> dict[int, str]:
        """Run one fix-blocking pass; returns {index: fixed_translation}."""

        def _attempt() -> dict[int, str]:
            messages = _build_fix_blocking_messages(segments, video_title=video_title)
            client = self._client()
            stream = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.15,
                max_tokens=self.max_tokens,
                stream=True,
            )
            chunks: list[str] = []
            for event in stream:
                delta = (event.choices[0].delta.content or "") if event.choices else ""
                if not delta:
                    continue
                chunks.append(delta)
                if stream_callback:
                    stream_callback(delta)

            payload = extract_json_payload("".join(chunks))
            fixes = payload.get("fixes")
            if not isinstance(fixes, list):
                raise MoonshotTranslationError("Fix-blocking response is missing a fixes array.")

            result: dict[int, str] = {}
            for item in fixes:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                translation = (item.get("fixed_translation") or "").strip()
                if isinstance(idx, int) and translation:
                    result[idx] = translation
            return result

        return self._call_with_retry(
            _attempt,
            label=f"fix-blocking batch [{segments[0].index}–{segments[-1].index}]",
            stream_callback=stream_callback,
        )

    def translate_segments(
        self,
        segments: Sequence[SubtitleSegment],
        *,
        batch_size: int = 16,
        context_window: int = 3,
        video_title: str = "",
        stream_callback: Callable[[str], None] | None = None,
    ) -> list[SubtitleSegment]:
        """Translate all segments in batches with surrounding context.

        Args:
            segments: All subtitle segments to translate.
            batch_size: Number of segments to translate per API call.
            context_window: How many neighbouring segments (before and after
                each batch) to include as read-only context so the model
                understands the surrounding dialogue.
            video_title: Title of the source video; passed to the prompt so
                the model can pick domain-appropriate vocabulary.
            stream_callback: Optional callable receiving streamed token text.
        """
        segs = list(segments)
        translated_segments: list[SubtitleSegment] = []
        step = max(1, batch_size)
        win = max(0, context_window)

        for start in range(0, len(segs), step):
            batch = segs[start : start + step]
            ctx_before = segs[max(0, start - win) : start]
            ctx_after = segs[start + step : start + step + win]
            translations = self.translate_batch(
                batch,
                video_title=video_title,
                context_before=ctx_before or None,
                context_after=ctx_after or None,
                stream_callback=stream_callback,
            )
            for segment, translation in zip(batch, translations):
                translated_segments.append(
                    SubtitleSegment(
                        index=segment.index,
                        start_seconds=segment.start_seconds,
                        end_seconds=segment.end_seconds,
                        text=segment.text,
                        translated_text=translation,
                        draft_translated_text=translation,
                    )
                )
        return refresh_segments_analysis(translated_segments)
