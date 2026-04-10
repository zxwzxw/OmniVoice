#!/usr/bin/env python3
# Copyright    2026  Xiaomi Corp.        (authors:  Han Zhu)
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

"""Utilities for parsing JSON dialogue scripts and rendering dual-speaker audio."""

from __future__ import annotations

import json
import random
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import torch
import torchaudio


_SPEAKER_RE = re.compile(r"^Speaker\s*(\d+)\s*:\s*(.+?)\s*$")
_CUE_RE = re.compile(r"^\s*[（(]\s*([^()（）]+?)\s*[)）]\s*(.*)$")
_TAG_RE = re.compile(r"\[[^\[\]]+\]")

_TAG_BY_CUE = {
    "追问": "[question-oh]",
}

_INSTRUCT_BY_CUE = {
    "小声": "whisper",
    "耳语": "whisper",
}

_SPEED_BY_CUE = {
    "兴奋": 1.02,
    "强调": 1.01,
    "追问": 0.99,
    "调侃": 1.01,
    "惊讶": 1.00,
    "小声": 0.96,
    "低沉": 0.97,
    "温柔": 0.97,
    "急切": 1.03,
    "犹豫": 0.95,
    "严肃": 0.98,
    "轻松": 1.01,
}

_SOFT_PUNCT = "，,、；;：:"
_HARD_PUNCT = "。！？!?…"
_BACKCHANNEL_PREFIXES = (
    "嗯",
    "啊",
    "哦",
    "哈",
    "哎",
    "欸",
    "诶",
    "行",
    "好",
    "成",
    "对",
    "冲",
    "滚",
    "别啊",
    "我扣了",
)


@dataclass
class DialogueTurn:
    index: int
    speaker: int
    raw_text: str
    text: str
    cue: Optional[str] = None
    instruct: Optional[str] = None
    speed: Optional[float] = None


@dataclass
class DialogueScript:
    source_field: str
    generated_at: Optional[str]
    turns: list[DialogueTurn]


@dataclass
class DialogueRenderResult:
    output_path: str
    transcript_path: str
    line_count: int
    duration_seconds: float
    line_cues: list[dict[str, float | int | str]]


def _slugify_filename(name: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip())
    value = value.strip("._")
    return value or "dialogue_mix"


def _safe_audio_copy(audio_path: str, target_dir: Path, alias: str) -> str:
    src = Path(audio_path)
    suffix = src.suffix or ".wav"
    dst = target_dir / f"{alias}{suffix}"
    shutil.copy2(src, dst)
    return str(dst)


def load_dialogue_script(
    json_path: str,
    preferred_field: str = "expressive_dialogue",
    apply_expressive_cues: bool = True,
) -> DialogueScript:
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    source_field = preferred_field
    text = data.get(preferred_field)
    if not isinstance(text, str) or not text.strip():
        source_field = "clean_dialogue"
        text = data.get("clean_dialogue")

    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            "JSON must contain either 'expressive_dialogue' or 'clean_dialogue'."
        )

    turns = parse_dialogue_text(text, apply_expressive_cues=apply_expressive_cues)
    if not turns:
        raise ValueError("No valid dialogue turns found in the selected script field.")

    return DialogueScript(
        source_field=source_field,
        generated_at=data.get("generated_at"),
        turns=turns,
    )


def parse_dialogue_text(
    text: str,
    apply_expressive_cues: bool = True,
) -> list[DialogueTurn]:
    turns: list[DialogueTurn] = []
    for line_no, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        match = _SPEAKER_RE.match(line)
        if not match:
            continue

        speaker = int(match.group(1))
        if speaker not in (1, 2):
            raise ValueError(
                f"Only Speaker 1 and Speaker 2 are supported, got Speaker {speaker}."
            )

        body = match.group(2).strip()
        cue = None
        instruct = None
        speed = None
        processed = body

        cue_match = _CUE_RE.match(body)
        if cue_match:
            cue = cue_match.group(1).strip()
            processed = cue_match.group(2).strip()

        if apply_expressive_cues and cue:
            tag = _TAG_BY_CUE.get(cue)
            if tag and not processed.startswith(tag):
                processed = f"{tag} {processed}".strip()
            instruct = _INSTRUCT_BY_CUE.get(cue)
            speed = _SPEED_BY_CUE.get(cue)

        turns.append(
            DialogueTurn(
                index=len(turns) + 1,
                speaker=speaker,
                raw_text=body,
                text=processed,
                cue=cue,
                instruct=instruct,
                speed=speed,
            )
        )
    return turns


def turns_to_preview_rows(turns: list[DialogueTurn]) -> list[list[str]]:
    rows = []
    for turn in turns:
        rows.append(
            [
                str(turn.index),
                f"说话人 {turn.speaker}",
                turn.cue or "",
                turn.instruct or "",
                turn.text,
            ]
        )
    return rows


def _strip_tags(text: str) -> str:
    return _TAG_RE.sub("", text).strip()


def _visible_len(text: str) -> int:
    return len(re.sub(r"\s+", "", _strip_tags(text)))


def _split_turn_text(text: str, natural_dialogue: bool) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    if not natural_dialogue or _visible_len(stripped) <= 26:
        return [stripped]

    segments: list[str] = []
    buf = ""
    visible = 0
    i = 0

    while i < len(stripped):
        if stripped[i] == "[":
            end = stripped.find("]", i)
            if end != -1:
                token = stripped[i : end + 1]
                if buf and not buf.endswith(" "):
                    buf += " "
                buf += token
                i = end + 1
                continue

        ch = stripped[i]
        buf += ch
        if not ch.isspace():
            visible += 1

        should_break = False
        if ch in _HARD_PUNCT:
            should_break = True
        elif ch in _SOFT_PUNCT and visible >= 12:
            should_break = True
        elif visible >= 28 and ch in (_SOFT_PUNCT + _HARD_PUNCT + "—- "):
            should_break = True

        if should_break and buf.strip():
            segments.append(buf.strip())
            buf = ""
            visible = 0
        i += 1

    if buf.strip():
        segments.append(buf.strip())

    merged: list[str] = []
    for seg in segments:
        if merged and _visible_len(seg) <= 5 and not merged[-1].endswith(tuple(_HARD_PUNCT)):
            merged[-1] = f"{merged[-1]}{seg}"
        else:
            merged.append(seg)
    result = merged or [stripped]

    # Propagate leading tags (e.g. [surprise-oh]) to all sub-segments so
    # emotion context is not lost after the first clause.
    if len(result) > 1:
        leading_tags: list[str] = []
        probe = stripped
        while True:
            tm = re.match(r"^\s*(\[[^\[\]]+\])\s*", probe)
            if not tm:
                break
            leading_tags.append(tm.group(1))
            probe = probe[tm.end():]
        if leading_tags:
            tag_prefix = " ".join(leading_tags)
            for ri in range(1, len(result)):
                if not any(t in result[ri] for t in leading_tags):
                    result[ri] = f"{tag_prefix} {result[ri]}"

    return result


def _segment_pause_ms(segment_text: str, natural_dialogue: bool) -> int:
    if not natural_dialogue:
        return 0
    plain = _strip_tags(segment_text)
    if not plain:
        return 0
    last = plain[-1]
    if last in "，,、":
        return 95
    if last in "；;：:":
        return 130
    if last in "？?":
        return 180
    if last in "！!":
        return 150
    if last in "。…":
        return 170
    return 90


def _is_backchannel(turn: DialogueTurn) -> bool:
    plain = _strip_tags(turn.text)
    if not plain:
        return False
    compact = re.sub(r"\s+", "", plain)
    if len(compact) <= 4:
        return True
    return compact.startswith(_BACKCHANNEL_PREFIXES) and len(compact) <= 6


def _compute_turn_gap_ms(
    current_turn: DialogueTurn,
    next_turn: Optional[DialogueTurn],
    base_gap_ms: int,
    natural_dialogue: bool,
    max_reply_overlap_ms: int,
) -> int:
    if next_turn is None:
        return 0
    if not natural_dialogue:
        return max(0, base_gap_ms)
    allow_overlap = max_reply_overlap_ms > 0

    gap = int(base_gap_ms)
    current_plain = _strip_tags(current_turn.text)
    next_plain = _strip_tags(next_turn.text)

    if current_turn.speaker == next_turn.speaker:
        gap += 45
    else:
        gap -= 15

    if current_plain.endswith(("？", "?")) and current_turn.speaker != next_turn.speaker:
        gap -= 40
    if current_plain.endswith(("！", "!")):
        gap -= 25
    if _visible_len(current_turn.text) >= 34:
        gap += 30
    if next_turn.cue in ("惊讶", "追问", "小声"):
        gap -= 20

    if current_turn.speaker != next_turn.speaker and _is_backchannel(next_turn):
        gap = min(gap, 60)
        if allow_overlap:
            gap -= max_reply_overlap_ms

    if next_plain.startswith(("哈哈", "呵呵")):
        gap -= 15

    # Small random jitter to avoid mechanical rhythm
    gap += random.randint(-15, 15)

    min_gap = -max_reply_overlap_ms if allow_overlap else 0
    return max(min_gap, min(gap, 450))


def _trim_edge_silence(
    audio: torch.Tensor,
    sample_rate: int,
    threshold: float = 0.0035,
    keep_ms: int = 24,
) -> torch.Tensor:
    if audio.numel() == 0:
        return audio

    envelope = audio.abs().mean(dim=0)
    active = torch.nonzero(envelope > threshold, as_tuple=False).squeeze(-1)
    if active.numel() == 0:
        return audio

    keep = int(sample_rate * keep_ms / 1000.0)
    start = max(0, int(active[0].item()) - keep)
    end = min(audio.shape[-1], int(active[-1].item()) + keep + 1)
    return audio[:, start:end]


def _fade_edges(audio: torch.Tensor, sample_rate: int, fade_ms: int = 22) -> torch.Tensor:
    if audio.numel() == 0:
        return audio
    fade = int(sample_rate * fade_ms / 1000.0)
    if fade <= 0:
        return audio

    out = audio.clone()
    fade = min(fade, max(1, out.shape[-1] // 2))
    fade_in = torch.linspace(0.0, 1.0, fade, dtype=out.dtype, device=out.device)[None, :]
    fade_out = torch.linspace(1.0, 0.0, fade, dtype=out.dtype, device=out.device)[None, :]
    out[:, :fade] *= fade_in
    out[:, -fade:] *= fade_out
    return out


def _target_rms_from_prompt(ref_rms: Optional[float]) -> float:
    if ref_rms is None or ref_rms <= 0:
        return 0.048
    return float(min(max(ref_rms, 0.038), 0.062))


def _match_rms(audio: torch.Tensor, target_rms: float) -> torch.Tensor:
    rms = torch.sqrt(torch.mean(torch.square(audio))).item()
    if rms <= 1e-6:
        return audio
    scale = target_rms / rms
    scale = min(max(scale, 0.88), 1.14)
    audio = audio * scale
    peak = float(audio.abs().max().item())
    if peak > 0.96:
        audio = audio / peak * 0.96
    return audio


def _soft_limit(
    audio: torch.Tensor,
    drive: float = 1.08,
    ceiling: float = 0.92,
) -> torch.Tensor:
    if audio.numel() == 0:
        return audio
    norm = torch.tanh(torch.tensor(drive, dtype=audio.dtype, device=audio.device))
    limited = torch.tanh(audio * drive) / torch.clamp(norm, min=1e-6)
    peak = float(limited.abs().max().item())
    if peak > ceiling:
        limited = limited / peak * ceiling
    return limited


def _prepare_line_audio(
    audio: torch.Tensor,
    sample_rate: int,
    target_rms: float,
    natural_dialogue: bool,
    silence_threshold: float = 0.0035,
) -> torch.Tensor:
    prepared = audio
    if natural_dialogue:
        prepared = _trim_edge_silence(prepared, sample_rate, threshold=silence_threshold)
        prepared = _fade_edges(prepared, sample_rate)
    prepared = _match_rms(prepared, target_rms)
    return prepared


def _generate_breath(
    sample_rate: int,
    duration_ms: int = 180,
    amplitude: float = 0.006,
) -> torch.Tensor:
    """Synthesize a short inhale-like breath sound."""
    n = int(sample_rate * duration_ms / 1000.0)
    if n <= 0:
        return torch.zeros(1, 0)
    noise = torch.randn(1, n)
    t = torch.linspace(0, 1, n)
    envelope = (torch.sin(t * 3.14159) ** 0.7) * amplitude
    breath = noise * envelope[None, :]
    # Crude low-pass to remove harsh high frequencies
    lp_k = max(2, sample_rate // 3000)
    if lp_k > 1 and n > lp_k:
        kernel = torch.ones(1, 1, lp_k, dtype=breath.dtype) / lp_k
        padded = torch.nn.functional.pad(
            breath.unsqueeze(0), (lp_k // 2, lp_k // 2), mode="reflect",
        )
        breath = torch.nn.functional.conv1d(padded, kernel).squeeze(0)[:, :n]
    return breath


def _apply_room_reverb(
    audio: torch.Tensor,
    sample_rate: int,
    wet: float = 0.06,
) -> torch.Tensor:
    """Apply simple multi-tap early-reflection reverb for shared room feel."""
    if wet <= 0:
        return audio
    taps = [(23, 0.35), (41, 0.25), (53, 0.20), (71, 0.14), (97, 0.09)]
    reverb = torch.zeros_like(audio)
    for delay_ms, gain in taps:
        d = int(sample_rate * delay_ms / 1000.0)
        if 0 < d < audio.shape[-1]:
            reverb[..., d:] += audio[..., :-d] * gain
    mixed = audio * (1.0 - wet) + reverb * wet
    peak = float(mixed.abs().max().item())
    if peak > 0.98:
        mixed = mixed / peak * 0.98
    return mixed


def _merge_segments_with_pauses(
    segments: list[torch.Tensor],
    pauses_ms: list[int],
    sample_rate: int,
    crossfade_ms: int = 10,
) -> torch.Tensor:
    if not segments:
        return torch.zeros(1, 0)
    parts: list[torch.Tensor] = []
    last_speech_idx = -1
    for idx, segment in enumerate(segments):
        # Crossfade with the previous speech segment for smoother transitions
        if crossfade_ms > 0 and last_speech_idx >= 0 and segment.shape[-1] > 0:
            prev = parts[last_speech_idx]
            xf = min(
                int(sample_rate * crossfade_ms / 1000.0),
                max(1, prev.shape[-1] // 2),
                max(1, segment.shape[-1] // 2),
            )
            if xf > 1:
                fade_out = torch.linspace(
                    1.0, 0.0, xf, dtype=segment.dtype, device=segment.device,
                )[None, :]
                fade_in = torch.linspace(
                    0.0, 1.0, xf, dtype=segment.dtype, device=segment.device,
                )[None, :]
                parts[last_speech_idx] = prev.clone()
                parts[last_speech_idx][:, -xf:] *= fade_out
                segment = segment.clone()
                segment[:, :xf] *= fade_in

        parts.append(segment)
        last_speech_idx = len(parts) - 1

        if idx < len(pauses_ms):
            pause_ms = pauses_ms[idx]
            if pause_ms > 0:
                n_samples = int(sample_rate * pause_ms / 1000.0)
                # Low-level noise floor instead of pure silence for acoustic
                # continuity (avoids perceptible "dead air" holes).
                noise_floor = torch.randn(
                    1, n_samples, dtype=segment.dtype,
                ) * 0.0008
                parts.append(noise_floor)
    return torch.cat(parts, dim=1)


def _mix_timeline(
    events: list[tuple[int, torch.Tensor, int]],
    duck_factor: float = 0.72,
    stereo_pan: float = 0.0,
) -> torch.Tensor:
    """Mix events into a timeline with ducking and optional stereo panning.

    Each event is ``(start_sample, audio_1xT, speaker_id)``.
    When *stereo_pan* > 0 the output has 2 channels; otherwise 1.
    Overlapping regions use a quadratic duck curve (interruption trail-off).
    """
    channels = 2 if stereo_pan > 0 else 1
    if not events:
        return torch.zeros(channels, 0)

    total = max(start + audio.shape[-1] for start, audio, _ in events)
    mix = torch.zeros(channels, total, dtype=events[0][1].dtype)

    pan_gains = {
        1: (1.0, max(0.0, 1.0 - stereo_pan)),
        2: (max(0.0, 1.0 - stereo_pan), 1.0),
    }

    for i, (start, audio, speaker) in enumerate(events):
        end = start + audio.shape[-1]

        # Quadratic duck curve — fast initial drop simulates being cut off
        if i > 0:
            prev_start, prev_audio, _ = events[i - 1]
            prev_end = prev_start + prev_audio.shape[-1]
            if start < prev_end:
                overlap_len = prev_end - start
                t = torch.linspace(
                    0.0, 1.0, overlap_len,
                    dtype=mix.dtype, device=mix.device,
                )
                duck = duck_factor + (1.0 - duck_factor) * (1.0 - t) ** 2
                duck = duck[None, :].expand(channels, -1)
                mix[:, start:prev_end] *= duck

        if channels == 2:
            left_g, right_g = pan_gains.get(speaker, (1.0, 1.0))
            mix[0:1, start:end] += audio * left_g
            mix[1:2, start:end] += audio * right_g
        else:
            mix[:, start:end] += audio

    peak = float(mix.abs().max().item())
    if peak > 0.98:
        mix = mix / peak * 0.98
    return mix


def render_dialogue_audio(
    model,
    turns: list[DialogueTurn],
    speaker1_audio: str,
    speaker2_audio: str,
    speaker1_ref_text: Optional[str],
    speaker2_ref_text: Optional[str],
    language: Optional[str],
    num_step: int,
    guidance_scale: float,
    gap_ms: int,
    natural_dialogue: bool,
    max_reply_overlap_ms: int,
    preprocess_prompt: bool,
    postprocess_output: bool,
    output_name: str,
    output_dir: str,
    class_temperature: float = 0.0,
    stereo_pan: float = 0.0,
    room_reverb_wet: float = 0.0,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> DialogueRenderResult:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    work_dir = out_dir / f"{_slugify_filename(output_name)}_assets"
    work_dir.mkdir(parents=True, exist_ok=True)

    safe_speaker1_audio = _safe_audio_copy(speaker1_audio, work_dir, "speaker1_ref")
    safe_speaker2_audio = _safe_audio_copy(speaker2_audio, work_dir, "speaker2_ref")

    prompts = {
        1: model.create_voice_clone_prompt(
            ref_audio=safe_speaker1_audio,
            ref_text=speaker1_ref_text or None,
            preprocess_prompt=preprocess_prompt,
        ),
        2: model.create_voice_clone_prompt(
            ref_audio=safe_speaker2_audio,
            ref_text=speaker2_ref_text or None,
            preprocess_prompt=preprocess_prompt,
        ),
    }
    speaker_target_rms = {
        speaker: _target_rms_from_prompt(prompt.ref_rms)
        for speaker, prompt in prompts.items()
    }

    # -- Pre-pass: detect backchannels that can be moved mid-turn ----------
    mid_backchannels: dict[int, tuple[int, DialogueTurn]] = {}
    skip_indices: set[int] = set()
    if natural_dialogue and max_reply_overlap_ms > 0:
        for ti in range(len(turns) - 1):
            if ti in skip_indices:
                continue
            curr = turns[ti]
            nxt = turns[ti + 1]
            if (
                curr.speaker != nxt.speaker
                and _is_backchannel(nxt)
                and _visible_len(nxt.text) <= 4
                and _visible_len(curr.text) >= 30
            ):
                segs = _split_turn_text(curr.text, natural_dialogue=True)
                if len(segs) >= 2:
                    mid_backchannels[ti] = (len(segs) // 2 - 1, nxt)
                    skip_indices.add(ti + 1)

    # -- Main render loop --------------------------------------------------
    events: list[tuple[int, torch.Tensor, int]] = []
    line_cues: list[dict[str, float | int | str]] = []
    cursor = 0
    last_turn_end = 0
    prev_actual_rms: Optional[float] = None
    prev_rendered_turn: Optional[DialogueTurn] = None
    render_total = len(turns) - len(skip_indices)
    rendered_count = 0

    for ti, turn in enumerate(turns):
        if ti in skip_indices:
            continue
        rendered_count += 1

        if progress_callback is not None:
            progress_callback(
                rendered_count / max(render_total, 1),
                f"Rendering line {rendered_count}/{render_total}: "
                f"Speaker {turn.speaker}",
            )

        segment_texts = _split_turn_text(
            turn.text, natural_dialogue=natural_dialogue,
        )

        # --- Render mid-turn backchannel if scheduled for this turn -------
        bc_info = mid_backchannels.get(ti)
        bc_audio: Optional[torch.Tensor] = None
        bc_inject_after = -1
        if bc_info is not None:
            bc_inject_after, bc_turn = bc_info
            bc_kwargs: dict = {
                "text": bc_turn.text,
                "language": language,
                "voice_clone_prompt": prompts[bc_turn.speaker],
                "num_step": num_step,
                "guidance_scale": guidance_scale,
                "postprocess_output": postprocess_output,
                "class_temperature": class_temperature,
            }
            if bc_turn.instruct:
                bc_kwargs["instruct"] = bc_turn.instruct
            if bc_turn.speed is not None:
                bc_kwargs["speed"] = bc_turn.speed
            bc_raw = model.generate(**bc_kwargs)[0].cpu()
            bc_audio = _prepare_line_audio(
                bc_raw,
                sample_rate=model.sampling_rate,
                target_rms=speaker_target_rms[bc_turn.speaker] * 0.72,
                natural_dialogue=natural_dialogue,
            )
            max_bc_samples = int(model.sampling_rate * 0.42)
            if bc_audio.shape[-1] > max_bc_samples:
                bc_audio = bc_audio[:, :max_bc_samples]

        # --- Emotional momentum: carry previous turn's energy forward -----
        momentum_scale = 1.0
        if natural_dialogue and prev_actual_rms is not None:
            base_rms = speaker_target_rms[turn.speaker]
            if base_rms > 0:
                ratio = prev_actual_rms / base_rms
                if ratio > 1.1:
                    momentum_scale = min(
                        1.0 + (ratio - 1.0) * 0.10, 1.04,
                    )
                elif ratio < 0.9:
                    momentum_scale = max(
                        1.0 - (1.0 - ratio) * 0.10, 0.96,
                    )

        # --- Generate each sub-segment -----------------------------------
        segment_audios: list[torch.Tensor] = []
        pauses_ms: list[int] = []
        for seg_idx, segment_text in enumerate(segment_texts):
            kwargs: dict = {
                "text": segment_text,
                "language": language,
                "voice_clone_prompt": prompts[turn.speaker],
                "num_step": num_step,
                "guidance_scale": guidance_scale,
                "postprocess_output": postprocess_output,
                "class_temperature": class_temperature,
            }
            if turn.instruct:
                kwargs["instruct"] = turn.instruct
            if turn.speed is not None:
                seg_speed = turn.speed
                if natural_dialogue and len(segment_texts) > 1:
                    if seg_idx == 0:
                        seg_speed *= 1.02
                    elif seg_idx == len(segment_texts) - 1:
                        seg_speed *= 0.97
                kwargs["speed"] = seg_speed

            audio = model.generate(**kwargs)[0].cpu()
            turn_target_rms = (
                speaker_target_rms[turn.speaker] * momentum_scale
            )
            if natural_dialogue and _is_backchannel(turn):
                turn_target_rms *= 0.82
            silence_thresh = (
                0.0012 if turn.instruct == "whisper" else 0.0035
            )
            audio = _prepare_line_audio(
                audio,
                sample_rate=model.sampling_rate,
                target_rms=turn_target_rms,
                natural_dialogue=natural_dialogue,
                silence_threshold=silence_thresh,
            )
            segment_audios.append(audio)
            if seg_idx != len(segment_texts) - 1:
                pauses_ms.append(
                    _segment_pause_ms(segment_text, natural_dialogue),
                )

        line_audio = _merge_segments_with_pauses(
            segment_audios, pauses_ms, sample_rate=model.sampling_rate,
        )

        # --- Inject mid-turn backchannel into line audio ------------------
        if bc_audio is not None and bc_inject_after >= 0:
            inject_pos = 0
            for si in range(bc_inject_after + 1):
                inject_pos += segment_audios[si].shape[-1]
                if si < len(pauses_ms):
                    inject_pos += int(
                        model.sampling_rate * pauses_ms[si] / 1000.0,
                    )
            bc_len = bc_audio.shape[-1]
            bc_end = inject_pos + bc_len
            if bc_end > line_audio.shape[-1]:
                pad = bc_end - line_audio.shape[-1]
                line_audio = torch.cat(
                    [line_audio, torch.zeros(1, pad, dtype=line_audio.dtype)],
                    dim=-1,
                )
            # V-shaped duck: main speaker dips then recovers
            half = bc_len // 2
            duck_down = torch.linspace(
                1.0, 0.84, half, dtype=line_audio.dtype,
            )
            duck_up = torch.linspace(
                0.84, 1.0, bc_len - half, dtype=line_audio.dtype,
            )
            duck_v = torch.cat([duck_down, duck_up])[None, :]
            line_audio[:, inject_pos : inject_pos + bc_len] *= duck_v
            line_audio[:, inject_pos : inject_pos + bc_len] += bc_audio[
                :, :bc_len
            ]

        # --- Track energy for emotional momentum --------------------------
        prev_actual_rms = torch.sqrt(
            torch.mean(torch.square(line_audio)),
        ).item()

        # --- Place on timeline --------------------------------------------
        if events:
            turn_gap_ms = _compute_turn_gap_ms(
                prev_rendered_turn,
                turn,
                base_gap_ms=gap_ms,
                natural_dialogue=natural_dialogue,
                max_reply_overlap_ms=max_reply_overlap_ms,
            )
            start = max(
                0,
                last_turn_end
                + int(model.sampling_rate * turn_gap_ms / 1000.0),
            )
        else:
            start = 0

        # --- Breath injection before long turns ---------------------------
        if (
            natural_dialogue
            and start > last_turn_end
            and not _is_backchannel(turn)
            and _visible_len(turn.text) >= 10
            and random.random() < 0.6
        ):
            breath = _generate_breath(sample_rate=model.sampling_rate)
            margin = int(model.sampling_rate * 25 / 1000.0)
            breath_start = start - breath.shape[-1] - margin
            if breath_start >= last_turn_end:
                events.append((breath_start, breath, turn.speaker))

        if bc_audio is not None and bc_inject_after >= 0:
            bc_start = start + inject_pos
            bc_end = bc_start + bc_audio.shape[-1]
            line_cues.append(
                {
                    "index": bc_turn.index,
                    "speaker": bc_turn.speaker,
                    "start": bc_start / model.sampling_rate,
                    "end": bc_end / model.sampling_rate,
                    "text": _strip_tags(bc_turn.text),
                }
            )

        events.append((start, line_audio, turn.speaker))
        line_cues.append(
            {
                "index": turn.index,
                "speaker": turn.speaker,
                "start": start / model.sampling_rate,
                "end": (start + line_audio.shape[-1]) / model.sampling_rate,
                "text": _strip_tags(turn.text),
            }
        )
        last_turn_end = start + line_audio.shape[-1]
        cursor = max(cursor, last_turn_end)
        prev_rendered_turn = turn

    # -- Final mix with optional stereo panning and room reverb ------------
    events.sort(key=lambda e: e[0])
    mixed = _mix_timeline(events, stereo_pan=stereo_pan)

    if room_reverb_wet > 0:
        mixed = _apply_room_reverb(
            mixed, model.sampling_rate, wet=room_reverb_wet,
        )
    mixed = _soft_limit(mixed)

    basename = _slugify_filename(output_name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    wav_path = out_dir / f"{basename}_{timestamp}.wav"
    transcript_path = out_dir / f"{basename}_{timestamp}.txt"

    torchaudio.save(str(wav_path), mixed, model.sampling_rate)

    transcript_lines = []
    for turn in turns:
        transcript_lines.append(f"说话人 {turn.speaker}: {turn.raw_text}")
    transcript_path.write_text("\n".join(transcript_lines), encoding="utf-8")
    line_cues.sort(key=lambda cue: (float(cue["start"]), int(cue["index"])))

    return DialogueRenderResult(
        output_path=str(wav_path),
        transcript_path=str(transcript_path),
        line_count=len(turns),
        duration_seconds=mixed.shape[-1] / model.sampling_rate,
        line_cues=line_cues,
    )
