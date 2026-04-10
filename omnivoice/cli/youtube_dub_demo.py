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

"""Gradio app for English-to-Chinese YouTube dubbing."""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
from pathlib import Path

from omnivoice.utils.cache_paths import configure_local_cache_env, get_local_cache_paths

configure_local_cache_env(__file__)

import gradio as gr

from omnivoice.pipeline.youtube_dub import (
    DEFAULT_REVIEW_CACHE_DB,
    EMOTION_CUE_CHOICES,
    YouTubeDubConfig,
    YouTubeDubber,
    get_best_device,
    runtime_probe,
)
from omnivoice.utils.gradio_launcher import launch_with_startup_fallback
from omnivoice.utils.moonshot import MoonshotTranslator
from omnivoice.utils.subtitles import (
    SubtitleSegment,
    has_blocking_warnings,
    load_segments_json,
    refresh_segments_analysis,
    warning_summary,
)

_DUBBER = YouTubeDubber()
_UI_CONFIG_PATH = Path("local/youtube_dub/ui_config.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnivoice-youtube-dub-demo",
        description="Launch a Gradio demo for YouTube Chinese dubbing.",
    )
    parser.add_argument("--model", default="k2-fsa/OmniVoice")
    parser.add_argument("--ip", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7863)
    parser.add_argument("--root-path", default=None)
    parser.add_argument("--share", action="store_true", default=False)
    parser.add_argument(
        "--work-root",
        default="local/youtube_dub/jobs",
        help="Directory used to store downloads, stems, and outputs.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device for OmniVoice. Auto-detected when omitted.",
    )
    return parser


def _env_status_markdown() -> str:
    probe = runtime_probe()
    cache_paths = get_local_cache_paths(__file__)
    lines = [
        "### Runtime Status",
        f"- `Cache root`: `{cache_paths['root']}`",
        f"- `Gradio temp`: `{os.getenv('GRADIO_TEMP_DIR', '')}`",
        f"- `ffmpeg`: {probe['ffmpeg']}",
        f"- `yt-dlp`: {probe['yt_dlp']}",
        f"- `demucs`: {probe['demucs']}",
        f"- `MOONSHOT_API_KEY` in env: {'YES' if os.getenv('MOONSHOT_API_KEY') else 'NO'}",
        f"- Suggested device: `{get_best_device()}`",
    ]
    return "\n".join(lines)


def _format_runtime_error(exc: Exception) -> str:
    message = str(exc).strip()
    lowered = message.lower()
    if "reference voice is required before preview or final render" in lowered:
        return (
            "缺少参考音色。请先上传本地参考音频，或者填写 `Reference Voice URL`，"
            "然后再试听或最终渲染。"
        )
    if "reference audio not found" in lowered:
        return f"参考音频文件不存在：{message.split(':', 1)[-1].strip()}"
    if "youtube blocked automated access" in lowered or "not a bot" in lowered:
        return (
            "参考音色下载失败：YouTube 拦截了这个链接。"
            "优先使用 `Reference Audio Upload` 上传本地音频；"
            "如果必须使用该 YouTube 链接，需要给 `yt-dlp` 配置 cookies。"
        )
    return message or exc.__class__.__name__


def _load_ui_config() -> dict:
    if not _UI_CONFIG_PATH.exists():
        return {}
    try:
        return json.loads(_UI_CONFIG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_ui_config(config: dict):
    _UI_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _UI_CONFIG_PATH.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _persist_api_settings(api_key: str, remember_api_key: bool) -> dict:
    stored = _load_ui_config()
    stored["moonshot_api_key"] = api_key if remember_api_key else ""
    stored["remember_api_key"] = bool(remember_api_key)
    _save_ui_config(stored)
    return stored


def _persist_reference_path(path: str) -> None:
    """Save the reference audio path for next-session recall."""
    if not (path or "").strip():
        return
    stored = _load_ui_config()
    stored["last_reference_path"] = path.strip()
    _save_ui_config(stored)


def _segments_from_state(payload: list[dict] | None) -> list[SubtitleSegment]:
    if not payload:
        return []
    return refresh_segments_analysis([SubtitleSegment.from_dict(item) for item in payload])


def _segments_to_state(segments: list[SubtitleSegment]) -> list[dict]:
    return [segment.to_dict() for segment in refresh_segments_analysis(segments)]


def _format_seconds_label(total_seconds: float) -> str:
    total_seconds = max(0.0, float(total_seconds))
    minutes, seconds = divmod(total_seconds, 60.0)
    return f"{int(minutes):02d}:{seconds:06.3f}"


def _segment_choice_label(segment: SubtitleSegment) -> str:
    preview = (segment.translated_text or segment.text).strip()
    preview = preview[:28] + ("..." if len(preview) > 28 else "")
    return (
        f"#{segment.index} "
        f"{_format_seconds_label(segment.start_seconds)}-{_format_seconds_label(segment.end_seconds)} "
        f"{preview or '[empty]'}"
    )


def _filter_segments(
    segments: list[SubtitleSegment],
    query: str,
    filter_mode: str,
) -> list[SubtitleSegment]:
    query = (query or "").strip().lower()
    filtered = segments
    if filter_mode == "flagged":
        filtered = [segment for segment in filtered if segment.warnings]
    elif filter_mode == "blocking":
        filtered = [segment for segment in filtered if has_blocking_warnings(segment)]
    elif filter_mode == "approved":
        filtered = [segment for segment in filtered if segment.approved]
    elif filter_mode == "unapproved":
        filtered = [segment for segment in filtered if not segment.approved]

    if not query:
        return filtered

    result = []
    for segment in filtered:
        haystacks = [
            str(segment.index),
            segment.text.lower(),
            (segment.draft_translated_text or "").lower(),
            (segment.translated_text or "").lower(),
            warning_summary(segment).lower(),
        ]
        if any(query in item for item in haystacks):
            result.append(segment)
    return result


def _build_comparison_cards_html(
    segments: list[SubtitleSegment],
    *,
    selected_index: int | None = None,
) -> str:
    if not segments:
        return "<div class='dub-empty'>No segments match the current filter.</div>"

    cards: list[str] = []
    for segment in segments:
        # Card status class
        card_cls = "cmp-card"
        if segment.index == selected_index:
            card_cls += " selected"
        if has_blocking_warnings(segment):
            card_cls += " cmp-danger"
        elif segment.warnings:
            card_cls += " cmp-warn"
        elif segment.approved:
            card_cls += " cmp-approved"

        # Fit badge — thresholds aligned with REVIEW_FIT_RATIO_PASS_THRESHOLD (0.92)
        fit = segment.fit_ratio
        if fit <= 0.92:
            fit_cls = "cmp-badge-fit-ok"       # auto-approved zone: deep green
        elif fit <= 1.0:
            fit_cls = "cmp-badge-fit-safe"     # review needed but comfortable: blue
        elif fit <= 1.15:
            fit_cls = "cmp-badge-fit-tight"    # borderline: amber
        else:
            fit_cls = "cmp-badge-fit-over"     # too long: red
        fit_badge = f"<span class='cmp-badge {fit_cls}'>fit:{fit:.2f}</span>"

        # Approved badge
        approved_badge = ""
        if segment.approved:
            approved_badge = "<span class='cmp-badge cmp-badge-approved'>approved</span>"

        # Edited badge
        edited_badge = ""
        if (
            segment.draft_translated_text
            and segment.translated_text
            and segment.draft_translated_text != segment.translated_text
        ):
            edited_badge = "<span class='cmp-badge cmp-badge-edited'>edited</span>"

        # Warning badges
        warn_badges = ""
        if segment.warnings:
            for warn in segment.warnings:
                warn_badges += f"<span class='cmp-badge cmp-badge-warn'>{html.escape(warn)}</span>"

        # Approve button text
        approve_label = "unapprove" if segment.approved else "approve"

        # Text content
        en_text = html.escape((segment.text or "[empty]").replace("\n", " "))
        zh_text = html.escape(
            (segment.translated_text or segment.draft_translated_text or "[empty]").replace("\n", " ")
        )

        time_range = (
            f"{_format_seconds_label(segment.start_seconds)}"
            f" - {_format_seconds_label(segment.end_seconds)}"
        )

        cards.append(
            f"""<div class="{card_cls}" data-index="{segment.index}">
              <div class="cmp-header">
                <strong>#{segment.index}</strong>
                <span>{html.escape(time_range)}</span>
                <span>dur:{segment.duration_seconds:.1f}s</span>
                {fit_badge}{approved_badge}{edited_badge}{warn_badges}
                <button class="cmp-approve-btn" data-index="{segment.index}">{approve_label}</button>
              </div>
              <div class="cmp-body">
                <div class="cmp-col">
                  <div class="cmp-label">EN Original</div>
                  <div class="cmp-text">{en_text}</div>
                </div>
                <div class="cmp-col">
                  <div class="cmp-label">ZH Translation</div>
                  <div class="cmp-text cmp-text-zh">{zh_text}</div>
                </div>
              </div>
            </div>"""
        )

    return "<div class='cmp-container'>" + "".join(cards) + "</div>"


def _build_review_summary(segments: list[SubtitleSegment], visible_segments: list[SubtitleSegment]) -> str:
    total = len(segments)
    approved = sum(1 for segment in segments if segment.approved)
    flagged = sum(1 for segment in segments if segment.warnings and not has_blocking_warnings(segment))
    blocking = sum(1 for segment in segments if has_blocking_warnings(segment))
    pending = total - approved - flagged - blocking
    visible = len(visible_segments)
    readiness = (
        "Ready for final render"
        if total > 0 and approved == total and blocking == 0
        else "Review still required"
    )

    # Progress bar percentages
    if total > 0:
        pct_ok = (approved / total) * 100.0
        pct_warn = (flagged / total) * 100.0
        pct_danger = (blocking / total) * 100.0
    else:
        pct_ok = pct_warn = pct_danger = 0.0

    ready_color = "#166534" if readiness == "Ready for final render" else "#92400e"
    blocking_segments = [segment for segment in segments if has_blocking_warnings(segment)]
    unapproved_segments = [segment for segment in segments if not segment.approved]

    detail_lines: list[str] = []
    if blocking_segments:
        detail_lines.append(
            "Blocking now: "
            + ", ".join(
                f"#{segment.index} ({html.escape(warning_summary(segment))})"
                for segment in blocking_segments[:4]
            )
        )
    if unapproved_segments:
        detail_lines.append(
            "Still not approved: "
            + ", ".join(f"#{segment.index}" for segment in unapproved_segments[:6])
        )

    detail_html = ""
    if detail_lines:
        items = "".join(f"<li>{line}</li>" for line in detail_lines)
        detail_html = f"<ul class='review-hints'>{items}</ul>"

    return f"""<div>
<h3 style="margin:0 0 6px 0;">Review Summary</h3>
<div class="review-progress">
  <div class="review-progress-bar">
    <div class="review-progress-fill-ok" style="width:{pct_ok:.1f}%"></div>
    <div class="review-progress-fill-warn" style="width:{pct_warn:.1f}%"></div>
    <div class="review-progress-fill-danger" style="width:{pct_danger:.1f}%"></div>
  </div>
  <div class="review-progress-label">{approved}/{total} approved</div>
</div>
<div class="review-stats">
  <span><span class="dot dot-approved"></span> Approved: {approved}</span>
  <span><span class="dot dot-flagged"></span> Flagged: {flagged}</span>
  <span><span class="dot dot-blocking"></span> Blocking: {blocking}</span>
  <span><span class="dot dot-pending"></span> Pending: {pending}</span>
  <span>Visible: {visible}</span>
  <span style="font-weight:600; color:{ready_color};">{readiness}</span>
</div>
{detail_html}
</div>"""


def _build_final_gate_html(segments: list[SubtitleSegment]) -> str:
    if not segments:
        return (
            "<div class='gate-card gate-muted'>"
            "<strong>最终渲染已锁定</strong>"
            "<p>先生成一份可审核草案，然后这里会告诉你还差什么。</p>"
            "</div>"
        )

    approved = sum(1 for segment in segments if segment.approved)
    total = len(segments)
    blocking_segments = [segment for segment in segments if has_blocking_warnings(segment)]
    unapproved_segments = [segment for segment in segments if not segment.approved]

    is_ready = total > 0 and not blocking_segments and not unapproved_segments
    title = "可以开始最终渲染" if is_ready else "还不能最终渲染"
    card_class = "gate-card gate-ready" if is_ready else "gate-card gate-blocked"

    bullets: list[str] = []
    bullets.append(f"当前批准进度：{approved}/{total}")
    bullets.append(
        f"当前 blocking 数量：{len(blocking_segments)}"
    )
    if blocking_segments:
        bullets.append(
            "需要先修复这些 blocking 句子："
            + ", ".join(
                f"#{segment.index} ({html.escape(warning_summary(segment))})"
                for segment in blocking_segments[:6]
            )
        )
    if unapproved_segments:
        bullets.append(
            "这些句子还没有批准："
            + ", ".join(f"#{segment.index}" for segment in unapproved_segments[:8])
        )
    if is_ready:
        bullets.append("下一步：勾选确认框，然后点击 `2. Render Final Dubbed Video`。")
    else:
        if blocking_segments:
            bullets.append("下一步：先去 Review Workspace 修掉上面这些 blocking 句子。")
        else:
            bullets.append("下一步：确认自动批准已经完成，或手动批准剩余句子。")

    items = "".join(f"<li>{item}</li>" for item in bullets)
    return (
        f"<div class='{card_class}'>"
        f"<strong>{title}</strong>"
        f"<ul>{items}</ul>"
        "</div>"
    )


def _pick_priority_segment(segments: list[SubtitleSegment]) -> SubtitleSegment | None:
    if not segments:
        return None
    for predicate in (
        has_blocking_warnings,
        lambda item: not item.approved,
        lambda item: bool(item.warnings),
    ):
        match = next((segment for segment in segments if predicate(segment)), None)
        if match is not None:
            return match
    return segments[0]


def _auto_approve_non_blocking_segments(
    segments: list[SubtitleSegment],
) -> tuple[list[SubtitleSegment], int, list[int]]:
    approved_now = 0
    skipped_blocking: list[int] = []
    for segment in segments:
        if has_blocking_warnings(segment):
            skipped_blocking.append(segment.index)
            continue
        if not segment.approved:
            segment.approved = True
            approved_now += 1
    return segments, approved_now, skipped_blocking


def _auto_approve_summary(
    approved_now: int,
    skipped_blocking: list[int],
    *,
    prefix: str,
) -> str:
    parts: list[str] = []
    if approved_now:
        parts.append(f"{prefix}: auto-approved {approved_now} non-blocking segments.")
    else:
        parts.append(f"{prefix}: no additional non-blocking segments needed approval.")
    if skipped_blocking:
        parts.append(
            "Blocking segments still need manual fixes: "
            + ", ".join(f"#{index}" for index in skipped_blocking[:8])
        )
    return " ".join(parts)


def _build_dual_track_timeline_html(
    visible_segments: list[SubtitleSegment],
    *,
    selected_index: int | None = None,
) -> str:
    if not visible_segments:
        return (
            "<div class='dub-empty'>No segments match the current filter. "
            "Adjust the search or status filter.</div>"
        )

    total_duration = max(segment.end_seconds for segment in visible_segments)
    total_duration = max(total_duration, 0.001)
    marker_items = []
    for ratio in (0.0, 0.25, 0.5, 0.75, 1.0):
        marker_items.append(
            "<div class='dub-marker' style='left:"
            f"{ratio * 100:.2f}%'><span>{html.escape(_format_seconds_label(total_duration * ratio))}</span></div>"
        )

    rows = []
    for segment in visible_segments:
        # EN bar: positioned by actual source window
        en_left = (segment.start_seconds / total_duration) * 100.0
        en_width = max(1.8, (segment.duration_seconds / total_duration) * 100.0)
        en_label = html.escape((segment.text or "[empty]").replace("\n", " "))

        # ZH bar: same left, width from estimated TTS duration
        zh_duration = segment.estimated_tts_duration
        zh_width = max(1.8, (zh_duration / total_duration) * 100.0)
        zh_label = html.escape(
            (segment.translated_text or segment.draft_translated_text or "[empty]").replace("\n", " ")
        )

        # Determine ZH tone
        zh_tone = "ok"
        if has_blocking_warnings(segment):
            zh_tone = "danger"
        elif segment.warnings:
            zh_tone = "warn"
        elif segment.approved:
            zh_tone = "approved"

        # Overflow: if ZH extends beyond EN
        overflow_html = ""
        if zh_duration > segment.duration_seconds and segment.duration_seconds > 0:
            overflow_left = en_left + en_width
            overflow_width = max(0.5, ((zh_duration - segment.duration_seconds) / total_duration) * 100.0)
            overflow_html = (
                f"<div class='dub-overflow' style='left:{overflow_left:.3f}%; width:{overflow_width:.3f}%;'></div>"
            )

        selected_class = " selected" if segment.index == selected_index else ""
        fit_label = f"fit:{segment.fit_ratio:.2f}"

        rows.append(
            f"""<div class="dub-row{selected_class}" data-index="{segment.index}">
              <div class="dub-meta">
                <strong>#{segment.index}</strong>
                <span>{html.escape(_format_seconds_label(segment.start_seconds))} - {html.escape(_format_seconds_label(segment.end_seconds))}</span>
                <span>{fit_label}</span>
              </div>
              <div class="dub-tracks">
                <div class="dub-track">
                  <div class="dub-track-label">EN</div>
                  <div class="dub-bar dub-en" style="left:{en_left:.3f}%; width:{en_width:.3f}%;">
                    <span>{en_label}</span>
                  </div>
                </div>
                <div class="dub-track">
                  <div class="dub-track-label">ZH</div>
                  <div class="dub-bar dub-zh-{zh_tone}" style="left:{en_left:.3f}%; width:{min(zh_width, en_width):.3f}%;">
                    <span>{zh_label}</span>
                  </div>
                  {overflow_html}
                </div>
              </div>
            </div>"""
        )
    return (
        "<div class='dub-timeline'>"
        "<div class='dub-legend'>"
        "<span class='dub-pill dub-approved'>已通过</span>"
        "<span class='dub-pill dub-ok'>正常</span>"
        "<span class='dub-pill dub-warn'>需关注</span>"
        "<span class='dub-pill dub-danger'>阻塞问题</span>"
        "<span style='margin-left:8px; font-size:11px; color:#64748b;'>EN = 原始时间窗 &nbsp; ZH = 预估语音时长 &nbsp; <span style=\"background:repeating-linear-gradient(-45deg,rgba(239,68,68,0.25),rgba(239,68,68,0.25) 4px,rgba(239,68,68,0.08) 4px,rgba(239,68,68,0.08) 8px); padding:2px 8px; border-radius:4px;\">溢出</span></span>"
        "</div>"
        "<div class='dub-ruler'>"
        + "".join(marker_items)
        + "</div>"
        + "".join(rows)
        + "</div>"
    )


def _empty_review_outputs():
    return (
        "<div><h3>Review Summary</h3><p style='color:#64748b;'>No draft has been prepared yet.</p></div>",
        "<div class='gate-card gate-muted'><strong>Final render is locked.</strong><p>Generate a draft first.</p></div>",
        "<div class='dub-empty'>Generate a draft first.</div>",
        "<div class='dub-empty'>Generate a draft first.</div>",
        gr.update(choices=[], value=None),
        "",
        "",
        "",
        0.0,
        0.0,
        False,
        "",   # edited_emotion_cue
        "### Segment Inspector\n- No segment selected.",
        None,
    )


def build_demo(model_name: str, work_root: str, default_device: str | None) -> gr.Blocks:
    ui_config = _load_ui_config()
    theme = gr.themes.Base(
        primary_hue="emerald",
        secondary_hue="slate",
        neutral_hue="slate",
        font=["IBM Plex Sans", "Arial", "sans-serif"],
        font_mono=["IBM Plex Mono", "Consolas", "monospace"],
    ).set(
        body_background_fill="#030712",
        body_background_fill_dark="#030712",
        body_text_color="#f8fafc",
        body_text_color_dark="#f8fafc",
        background_fill_primary="#030712",
        background_fill_primary_dark="#030712",
        background_fill_secondary="#0b1120",
        background_fill_secondary_dark="#0b1120",
        block_background_fill="#0f172a",
        block_background_fill_dark="#0f172a",
        block_border_color="#233248",
        block_border_color_dark="#233248",
        block_title_text_color="#f8fafc",
        block_title_text_color_dark="#f8fafc",
        block_label_text_color="#dbe7f5",
        block_label_text_color_dark="#dbe7f5",
        input_background_fill="#0b1325",
        input_background_fill_dark="#0b1325",
        input_border_color="#334155",
        input_border_color_dark="#334155",
        input_placeholder_color="#64748b",
        input_placeholder_color_dark="#64748b",
        button_primary_background_fill="#34d399",
        button_primary_background_fill_hover="#6ee7b7",
        button_primary_text_color="#03120d",
        button_secondary_background_fill="#1e293b",
        button_secondary_background_fill_hover="#334155",
        button_secondary_text_color="#f8fafc",
    )
    css = """
    .gradio-container {
        max-width: 1500px !important;
        background:
            radial-gradient(circle at top left, rgba(16, 185, 129, 0.12), transparent 28%),
            radial-gradient(circle at top right, rgba(14, 165, 233, 0.08), transparent 24%),
            linear-gradient(180deg, #f8fafc 0%, #eef6f3 100%);
    }
    .app-hero {
        display: grid;
        grid-template-columns: minmax(0, 2.4fr) minmax(260px, 1fr);
        gap: 18px;
        padding: 24px 28px;
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 28px;
        background: linear-gradient(135deg, rgba(255,255,255,0.98), rgba(236,253,245,0.95));
        box-shadow: 0 18px 50px rgba(15, 23, 42, 0.08);
        margin-bottom: 12px;
    }
    .app-hero h1 {margin: 0; font-size: 34px; line-height: 1.1; color: #06281d;}
    .app-hero p {margin: 0; color: #3f4c5a; line-height: 1.65;}
    .app-hero-copy {display: grid; gap: 10px;}
    .app-eyebrow {
        display: inline-flex;
        width: fit-content;
        align-items: center;
        gap: 8px;
        padding: 6px 12px;
        border-radius: 999px;
        background: rgba(5, 150, 105, 0.12);
        color: #047857;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .hero-steps {display: grid; gap: 10px;}
    .hero-step {
        padding: 14px 16px;
        border-radius: 18px;
        background: rgba(255,255,255,0.82);
        border: 1px solid rgba(15, 23, 42, 0.08);
    }
    .hero-step strong {display: block; font-size: 13px; color: #0f172a; margin-bottom: 4px;}
    .hero-step span {font-size: 12px; color: #475569; line-height: 1.5;}
    .section-card,
    .status-card {
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 24px;
        padding: 18px;
        background: rgba(255,255,255,0.92);
        box-shadow: 0 10px 32px rgba(15, 23, 42, 0.05);
    }
    .section-title {margin: 0 0 4px 0; font-size: 22px; color: #0f172a;}
    .section-kicker {
        margin: 0 0 16px 0;
        color: #64748b;
        font-size: 13px;
        line-height: 1.6;
    }
    .step-banner {
        display: flex;
        justify-content: space-between;
        gap: 16px;
        align-items: center;
        margin-bottom: 14px;
    }
    .step-chip {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 6px 12px;
        border-radius: 999px;
        background: #dcfce7;
        color: #166534;
        font-size: 12px;
        font-weight: 700;
    }
    .action-note {
        margin: 0;
        font-size: 12px;
        color: #64748b;
        line-height: 1.6;
    }
    .compact-tools .gr-button {min-height: 40px;}
    .dub-empty {border: 1px dashed rgba(0,0,0,0.15); border-radius: 16px; padding: 18px; color: #475569; background: #f8fafc;}

    /* --- Dual-track timeline --- */
    .dub-timeline {display: grid; gap: 6px;}
    .dub-legend {display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 4px;}
    .dub-pill {padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;}
    .dub-approved {background: #dcfce7; color: #166534;}
    .dub-ok {background: #dbeafe; color: #1d4ed8;}
    .dub-warn {background: #fef3c7; color: #92400e;}
    .dub-danger {background: #fee2e2; color: #991b1b;}
    .dub-ruler {position: relative; height: 28px; border-bottom: 1px solid rgba(0,0,0,0.08);}
    .dub-marker {position: absolute; top: 0; bottom: 0; width: 1px; background: rgba(15,23,42,0.14);}
    .dub-marker span {position: absolute; top: 0; left: 6px; font-size: 11px; color: #475569;}
    .dub-row {display: grid; grid-template-columns: 160px 1fr; gap: 8px; align-items: start; padding: 4px 0; cursor: pointer; border-radius: 10px; transition: background 0.15s;}
    .dub-row:hover {background: rgba(15,23,42,0.03);}
    .dub-row.selected {background: rgba(59,130,246,0.08); outline: 2px solid rgba(59,130,246,0.25); outline-offset: -1px;}
    .dub-row.selected .dub-meta {font-weight: 700; color: #0f172a;}
    .dub-meta {display: grid; gap: 2px; color: #475569; font-size: 11px; padding-top: 4px;}
    .dub-tracks {display: grid; gap: 3px;}
    .dub-track {position: relative; height: 28px; border-radius: 10px; background: linear-gradient(90deg, #e2e8f0, #f8fafc); overflow: hidden;}
    .dub-track-label {position: absolute; left: 0; top: 0; bottom: 0; width: 28px; display: flex; align-items: center; justify-content: center; font-size: 10px; font-weight: 700; color: #64748b; z-index: 2; background: rgba(255,255,255,0.7);}
    .dub-bar {position: absolute; top: 3px; bottom: 3px; border-radius: 8px; padding: 0 32px 0 32px; display: flex; align-items: center; overflow: hidden;}
    .dub-bar span {white-space: nowrap; overflow: hidden; text-overflow: ellipsis; font-size: 11px; font-weight: 600;}
    .dub-bar.dub-en {background: linear-gradient(90deg, #bfdbfe, #93c5fd); color: #1e3a5f;}
    .dub-bar.dub-en span {color: #1e3a5f;}
    .dub-bar.dub-zh-approved {background: linear-gradient(90deg, #86efac, #4ade80);}
    .dub-bar.dub-zh-ok {background: linear-gradient(90deg, #93c5fd, #60a5fa);}
    .dub-bar.dub-zh-warn {background: linear-gradient(90deg, #fcd34d, #f59e0b);}
    .dub-bar.dub-zh-danger {background: linear-gradient(90deg, #fca5a5, #ef4444);}
    .dub-bar.dub-zh-approved span, .dub-bar.dub-zh-ok span, .dub-bar.dub-zh-warn span, .dub-bar.dub-zh-danger span {color: #0f172a;}
    .dub-overflow {position: absolute; top: 3px; bottom: 3px; border-radius: 0 8px 8px 0; background: repeating-linear-gradient(-45deg, rgba(239,68,68,0.25), rgba(239,68,68,0.25) 4px, rgba(239,68,68,0.08) 4px, rgba(239,68,68,0.08) 8px);}

    /* --- Comparison cards --- */
    .cmp-container {display: grid; gap: 6px;}
    .cmp-card {border: 1px solid rgba(0,0,0,0.08); border-radius: 12px; padding: 10px 14px; cursor: pointer; transition: all 0.15s; border-left: 4px solid #93c5fd; background: #fff;}
    .cmp-card:hover {box-shadow: 0 2px 8px rgba(0,0,0,0.06); border-color: rgba(0,0,0,0.12);}
    .cmp-card.selected {background: #eff6ff; border-left-color: #3b82f6; box-shadow: 0 0 0 2px rgba(59,130,246,0.2);}
    .cmp-card.cmp-approved {border-left-color: #4ade80;}
    .cmp-card.cmp-warn {border-left-color: #f59e0b;}
    .cmp-card.cmp-danger {border-left-color: #ef4444;}
    .cmp-header {display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; font-size: 12px; color: #475569;}
    .cmp-header strong {color: #0f172a; font-size: 13px;}
    .cmp-badge {padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; flex-shrink: 0;}
    .cmp-badge-fit-ok   {background: #dcfce7; color: #166534;}
    .cmp-badge-fit-safe {background: #dbeafe; color: #1e40af;}
    .cmp-badge-fit-tight{background: #fef3c7; color: #92400e;}
    .cmp-badge-fit-over {background: #fee2e2; color: #991b1b;}
    .cmp-badge-approved {background: #dcfce7; color: #166534;}
    .cmp-badge-edited {background: #ede9fe; color: #5b21b6;}
    .cmp-badge-warn {background: #fee2e2; color: #991b1b; font-size: 10px;}
    .cmp-approve-btn {margin-left: auto; padding: 2px 10px; border-radius: 999px; border: 1px solid #d1d5db; background: #fff; font-size: 11px; font-weight: 600; color: #475569; cursor: pointer; opacity: 0; transition: opacity 0.15s;}
    .cmp-card:hover .cmp-approve-btn {opacity: 1;}
    .cmp-approve-btn:hover {background: #dcfce7; border-color: #4ade80; color: #166534;}
    .cmp-body {display: grid; grid-template-columns: 1fr 1fr; gap: 10px;}
    .cmp-col {min-width: 0;}
    .cmp-label {font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #94a3b8; margin-bottom: 2px;}
    .cmp-text {font-size: 13px; line-height: 1.5; color: #1e293b; word-break: break-word;}
    .cmp-text-zh {font-family: 'Noto Sans SC', 'PingFang SC', 'Microsoft YaHei', sans-serif;}

    /* --- Progress summary --- */
    .review-progress {display: flex; align-items: center; gap: 12px; margin: 8px 0;}
    .review-progress-bar {flex: 1; height: 10px; border-radius: 999px; background: #e2e8f0; overflow: hidden; display: flex;}
    .review-progress-fill-ok {background: #4ade80; height: 100%;}
    .review-progress-fill-warn {background: #f59e0b; height: 100%;}
    .review-progress-fill-danger {background: #ef4444; height: 100%;}
    .review-progress-label {font-size: 13px; font-weight: 600; color: #334155; white-space: nowrap;}
    .review-stats {display: flex; gap: 16px; flex-wrap: wrap; font-size: 12px; color: #475569;}
    .review-stats span {display: flex; align-items: center; gap: 4px;}
    .review-stats .dot {width: 8px; height: 8px; border-radius: 50%; display: inline-block;}
    .review-stats .dot-approved {background: #4ade80;}
    .review-stats .dot-flagged {background: #f59e0b;}
    .review-stats .dot-blocking {background: #ef4444;}
    .review-stats .dot-pending {background: #94a3b8;}
    .review-hints {
        margin: 10px 0 0 18px;
        padding: 0;
        color: #475569;
        font-size: 12px;
        line-height: 1.6;
    }
    .gate-card {
        border-radius: 18px;
        padding: 14px 16px;
        border: 1px solid rgba(15, 23, 42, 0.08);
        margin-bottom: 14px;
    }
    .gate-card strong {
        display: block;
        font-size: 15px;
        margin-bottom: 8px;
    }
    .gate-card ul {
        margin: 0 0 0 18px;
        padding: 0;
        color: #475569;
        font-size: 12px;
        line-height: 1.6;
    }
    .gate-card p {
        margin: 0;
        color: #64748b;
        font-size: 12px;
        line-height: 1.6;
    }
    .gate-ready {
        background: linear-gradient(135deg, rgba(220,252,231,0.95), rgba(240,253,244,0.95));
        border-color: rgba(34, 197, 94, 0.25);
    }
    .gate-ready strong {color: #166534;}
    .gate-blocked {
        background: linear-gradient(135deg, rgba(255,247,237,0.95), rgba(254,242,242,0.95));
        border-color: rgba(245, 158, 11, 0.28);
    }
    .gate-blocked strong {color: #9a3412;}
    .gate-muted {
        background: #f8fafc;
        border-style: dashed;
        color: #475569;
    }
    /* --- Dark mode override --- */
    :root { color-scheme: dark; }
    .gradio-container {
        --bg-0: #030712;
        --bg-1: #081121;
        --panel-0: rgba(10, 15, 28, 0.94);
        --panel-1: rgba(15, 23, 42, 0.94);
        --panel-2: rgba(30, 41, 59, 0.88);
        --border-0: rgba(148, 163, 184, 0.18);
        --border-1: rgba(148, 163, 184, 0.28);
        --text-0: #f8fafc;
        --text-1: #dbe7f5;
        --text-2: #94a3b8;
        background:
            radial-gradient(circle at top left, rgba(52, 211, 153, 0.18), transparent 24%),
            radial-gradient(circle at top right, rgba(34, 211, 238, 0.14), transparent 20%),
            linear-gradient(180deg, var(--bg-0) 0%, var(--bg-1) 52%, #0a1325 100%) !important;
        color: var(--text-0);
    }
    .gradio-container .gr-button {
        border-radius: 14px !important;
    }
    .layout-row {
        align-items: stretch !important;
        gap: 16px !important;
        margin-top: 14px !important;
    }
    .layout-row > .gr-column,
    .panel-stack {
        min-width: 0;
    }
    .panel-stack {
        display: grid;
        gap: 16px;
        align-content: start;
    }
    .gradio-container input:not([type="checkbox"]):not([type="radio"]),
    .gradio-container textarea,
    .gradio-container select {
        background: #0b1325 !important;
        color: var(--text-0) !important;
        border-color: #334155 !important;
    }
    .gradio-container input:not([type="checkbox"]):not([type="radio"]),
    .gradio-container textarea {
        border-radius: 14px !important;
    }
    .gradio-container input[type="checkbox"],
    .gradio-container input[type="radio"] {
        appearance: auto !important;
        accent-color: #34d399 !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        cursor: pointer !important;
        inline-size: 18px !important;
        block-size: 18px !important;
    }
    .gradio-container label:has(input[type="checkbox"]),
    .gradio-container label:has(input[type="radio"]) {
        color: var(--text-1) !important;
    }
    .gradio-container button[role="tab"] {
        background: rgba(15, 23, 42, 0.72) !important;
        color: var(--text-2) !important;
        border: 1px solid transparent !important;
        border-radius: 14px 14px 0 0 !important;
        padding: 10px 14px !important;
    }
    .gradio-container button[role="tab"][aria-selected="true"] {
        background: rgba(8, 13, 24, 0.96) !important;
        color: var(--text-0) !important;
        border-color: var(--border-0) !important;
    }
    .gradio-container [role="tablist"] {
        gap: 8px !important;
        margin-bottom: 10px !important;
    }
    .gradio-container input::placeholder,
    .gradio-container textarea::placeholder {
        color: var(--text-2) !important;
    }
    .app-hero {
        background: linear-gradient(135deg, rgba(8, 13, 24, 0.98), rgba(9, 22, 38, 0.96)) !important;
        border: 1px solid var(--border-0) !important;
        box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45) !important;
    }
    .app-hero h1 {color: var(--text-0) !important;}
    .app-hero p {color: var(--text-1) !important;}
    .app-eyebrow {
        background: rgba(52, 211, 153, 0.14) !important;
        color: #a7f3d0 !important;
        box-shadow: inset 0 0 0 1px rgba(52, 211, 153, 0.18);
    }
    .hero-step {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.96), rgba(9, 13, 24, 0.96)) !important;
        border: 1px solid var(--border-0) !important;
    }
    .hero-step strong {color: var(--text-0) !important;}
    .hero-step span {color: var(--text-2) !important;}
    .section-card,
    .status-card {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.94), rgba(8, 14, 24, 0.94)) !important;
        border: 1px solid var(--border-0) !important;
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.32) !important;
        display: flex;
        flex-direction: column;
        gap: 14px;
        height: 100%;
        padding: 20px !important;
    }
    .section-card > *,
    .status-card > * {
        width: 100%;
    }
    .section-title {color: var(--text-0) !important;}
    .section-kicker,
    .action-note {color: var(--text-2) !important;}
    .step-chip {
        background: rgba(52, 211, 153, 0.16) !important;
        color: #a7f3d0 !important;
        box-shadow: inset 0 0 0 1px rgba(52, 211, 153, 0.18);
    }
    .compact-tools {align-items: end;}
    /* LLM 操作行 */
    .llm-toolbar {
        gap: 8px !important;
        align-items: stretch !important;
        flex-wrap: wrap !important;
    }
    .llm-toolbar > div { flex: 1 1 140px !important; }
    .toolbar-label {
        font-size: 12px;
        font-weight: 600;
        color: var(--text-1, #94a3b8);
        margin: 12px 0 4px;
        padding: 0 2px;
    }
    /* LLM 日志框 */
    .review-log-box textarea {
        font-size: 12px !important;
        font-family: var(--font-mono, monospace) !important;
        color: #94a3b8 !important;
        background: rgba(15,23,42,0.6) !important;
    }
    /* 搜索筛选行 */
    .review-toolbar {
        gap: 8px !important;
        align-items: flex-end !important;
        flex-wrap: wrap !important;
        margin-top: 6px !important;
    }
    .review-toolbar > div {
        flex: 1 1 140px !important;
        min-width: 120px;
    }
    .review-toolbar > div:first-child {
        flex: 2 1 220px !important;
    }
    .review-toolbar > div:nth-child(2) {
        flex: 1.2 1 160px !important;
    }
    .editor-actions {
        gap: 12px !important;
        align-items: stretch !important;
    }
    .editor-actions > div {
        flex: 1 1 180px !important;
    }
    .split-row,
    .editor-metrics,
    .asset-grid {
        gap: 12px !important;
        align-items: stretch !important;
    }
    .dub-empty {
        background: rgba(9, 13, 24, 0.82) !important;
        border: 1px dashed var(--border-1) !important;
        color: var(--text-2) !important;
    }
    .primary-action-button,
    .primary-action-button button {
        min-height: 50px !important;
        font-weight: 700 !important;
        letter-spacing: 0.01em;
    }
    .secondary-action-button,
    .secondary-action-button button {
        min-height: 44px !important;
    }
    .accent-action-button,
    .accent-action-button button {
        min-height: 44px !important;
        background: rgba(14, 165, 233, 0.16) !important;
        border-color: rgba(34, 211, 238, 0.22) !important;
        color: #e0f2fe !important;
    }
    .accent-action-button:hover,
    .accent-action-button button:hover {
        background: rgba(14, 165, 233, 0.22) !important;
        border-color: rgba(34, 211, 238, 0.32) !important;
    }
    .editor-panel textarea {
        min-height: 112px !important;
    }
    .gradio-container .gr-file,
    .gradio-container .gr-video,
    .gradio-container .gr-audio {
        border-radius: 18px !important;
        border: 1px solid var(--border-0) !important;
        background: rgba(8, 14, 24, 0.82) !important;
        box-shadow: inset 0 0 0 1px rgba(148, 163, 184, 0.04);
    }
    /* 参考音色单选 */
    .ref-source-radio .wrap { gap: 8px !important; }
    .ref-source-radio label { cursor: pointer; }
    .ref-local-group, .ref-url-group, .ref-last-group {
        border: 1px solid rgba(148,163,184,0.12);
        border-radius: 12px;
        padding: 10px 12px 4px;
        margin-top: 4px;
    }
    .advanced-panel {
        border: 1px solid var(--border-0) !important;
        border-radius: 18px !important;
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.94), rgba(8, 14, 24, 0.94)) !important;
        box-shadow: 0 12px 28px rgba(0, 0, 0, 0.24) !important;
        overflow: hidden !important;
    }
    .advanced-panel summary,
    .advanced-panel .label-wrap,
    .advanced-panel button {
        color: var(--text-1) !important;
    }
    .advanced-panel .icon-button-wrapper,
    .advanced-panel .gr-block {
        background: transparent !important;
    }
    .dub-approved {
        background: rgba(16, 185, 129, 0.18) !important;
        color: #a7f3d0 !important;
    }
    .dub-ok {
        background: rgba(59, 130, 246, 0.18) !important;
        color: #bfdbfe !important;
    }
    .dub-warn {
        background: rgba(245, 158, 11, 0.18) !important;
        color: #fcd34d !important;
    }
    .dub-danger {
        background: rgba(239, 68, 68, 0.18) !important;
        color: #fda4af !important;
    }
    .dub-ruler {border-bottom: 1px solid var(--border-0) !important;}
    .dub-marker {background: rgba(148, 163, 184, 0.18) !important;}
    .dub-marker span {color: var(--text-2) !important;}
    .dub-row:hover {background: rgba(30, 41, 59, 0.56) !important;}
    .dub-row.selected {
        background: rgba(14, 165, 233, 0.16) !important;
        outline: 2px solid rgba(34, 211, 238, 0.24) !important;
    }
    .dub-row.selected .dub-meta {color: var(--text-0) !important;}
    .dub-meta {color: var(--text-2) !important;}
    .dub-track {
        background: linear-gradient(90deg, rgba(15, 23, 42, 0.98), rgba(12, 20, 36, 0.98)) !important;
        box-shadow: inset 0 0 0 1px rgba(148, 163, 184, 0.08);
    }
    .dub-track-label {
        color: var(--text-2) !important;
        background: rgba(2, 6, 23, 0.62) !important;
    }
    .dub-bar.dub-en {
        background: linear-gradient(90deg, #1d4ed8, #2563eb) !important;
        color: #eff6ff !important;
    }
    .dub-bar.dub-en span {color: #eff6ff !important;}
    .dub-bar.dub-zh-approved {background: linear-gradient(90deg, #047857, #10b981) !important;}
    .dub-bar.dub-zh-ok {background: linear-gradient(90deg, #0f766e, #06b6d4) !important;}
    .dub-bar.dub-zh-warn {background: linear-gradient(90deg, #b45309, #f59e0b) !important;}
    .dub-bar.dub-zh-danger {background: linear-gradient(90deg, #b91c1c, #ef4444) !important;}
    .dub-bar.dub-zh-approved span,
    .dub-bar.dub-zh-ok span,
    .dub-bar.dub-zh-warn span,
    .dub-bar.dub-zh-danger span {color: #f8fafc !important;}
    .cmp-card {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.96), rgba(8, 12, 22, 0.96)) !important;
        border: 1px solid var(--border-0) !important;
        border-left-color: #1d4ed8 !important;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.22) !important;
    }
    .cmp-card:hover {
        box-shadow: 0 14px 30px rgba(0, 0, 0, 0.28) !important;
        border-color: var(--border-1) !important;
    }
    .cmp-card.selected {
        background: rgba(8, 47, 73, 0.88) !important;
        border-left-color: #22d3ee !important;
        box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.18) !important;
    }
    .cmp-card.cmp-approved {border-left-color: #10b981 !important;}
    .cmp-card.cmp-warn {border-left-color: #f59e0b !important;}
    .cmp-card.cmp-danger {border-left-color: #ef4444 !important;}
    .cmp-header {color: var(--text-2) !important;}
    .cmp-header strong {color: var(--text-0) !important;}
    .cmp-badge-fit-ok {
        background: rgba(16, 185, 129, 0.16) !important;
        color: #a7f3d0 !important;
    }
    .cmp-badge-fit-safe {
        background: rgba(59, 130, 246, 0.16) !important;
        color: #93c5fd !important;
    }
    .cmp-badge-fit-tight {
        background: rgba(245, 158, 11, 0.16) !important;
        color: #fcd34d !important;
    }
    .cmp-badge-fit-over,
    .cmp-badge-warn {
        background: rgba(239, 68, 68, 0.16) !important;
        color: #fda4af !important;
    }
    .cmp-badge-approved {
        background: rgba(16, 185, 129, 0.16) !important;
        color: #a7f3d0 !important;
    }
    .cmp-badge-edited {
        background: rgba(99, 102, 241, 0.18) !important;
        color: #c7d2fe !important;
    }
    .cmp-approve-btn {
        border-color: var(--border-1) !important;
        background: rgba(15, 23, 42, 0.94) !important;
        color: var(--text-1) !important;
    }
    .cmp-approve-btn:hover {
        background: rgba(16, 185, 129, 0.16) !important;
        border-color: rgba(52, 211, 153, 0.32) !important;
        color: #a7f3d0 !important;
    }
    .cmp-label {color: var(--text-2) !important;}
    .cmp-text {color: var(--text-1) !important;}
    .review-progress-bar {background: rgba(30, 41, 59, 0.8) !important;}
    .review-progress-label {color: var(--text-1) !important;}
    .review-stats,
    .review-hints {color: var(--text-2) !important;}
    .gate-card {
        border-color: var(--border-0) !important;
        box-shadow: inset 0 0 0 1px rgba(148, 163, 184, 0.05);
    }
    .gate-card ul,
    .gate-card p {color: var(--text-1) !important;}
    .gate-ready {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.88), rgba(6, 95, 70, 0.82)) !important;
    }
    .gate-ready strong {color: #d1fae5 !important;}
    .gate-blocked {
        background: linear-gradient(135deg, rgba(69, 26, 3, 0.9), rgba(127, 29, 29, 0.84)) !important;
    }
    .gate-blocked strong {color: #ffedd5 !important;}
    .gate-muted {
        background: rgba(15, 23, 42, 0.82) !important;
        color: var(--text-2) !important;
        border-style: dashed;
    }
    @media (min-width: 1180px) {
        .editor-panel {
            position: sticky;
            top: 14px;
            align-self: start;
        }
    }
    @media (max-width: 1100px) {
        .app-hero {grid-template-columns: 1fr;}
        .review-toolbar > div,
        .editor-actions > div {
            flex-basis: calc(50% - 8px) !important;
        }
    }
    @media (max-width: 760px) {
        .layout-row {
            gap: 12px !important;
        }
        .section-card,
        .status-card {
            padding: 16px !important;
            border-radius: 20px !important;
        }
        .review-toolbar > div,
        .editor-actions > div {
            flex-basis: 100% !important;
        }
    }
    """

    def build_config(
        source_url,
        local_video_upload,
        local_video_path,
        moonshot_api_key,
        moonshot_model,
        reference_audio_path,
        reference_last_path,
        reference_url,
        reference_start_seconds,
        reference_duration_seconds,
        whisper_model,
        tts_steps,
        guidance_scale,
        voice_gain_db,
        bgm_gain_db,
        keep_background_music,
        max_source_duration,
        max_segments,
        job_name,
        auto_review_passes,
        global_coherence_polish=60,
    ) -> YouTubeDubConfig:
        source_video_path = local_video_upload or local_video_path or ""
        # Fall back to the remembered path when no file is actively uploaded
        effective_ref_path = (reference_audio_path or "").strip() or (reference_last_path or "").strip()
        return YouTubeDubConfig(
            source_url=source_url or "",
            source_video_path=source_video_path,
            moonshot_api_key=moonshot_api_key or "",
            moonshot_model=moonshot_model,
            reference_audio_path=effective_ref_path,
            reference_url=(reference_url or "").strip(),
            reference_start_seconds=float(reference_start_seconds or 0.0),
            reference_duration_seconds=float(reference_duration_seconds or 12.0),
            whisper_model=whisper_model,
            omnivoice_model=model_name,
            tts_steps=int(tts_steps),
            guidance_scale=float(guidance_scale),
            keep_background_music=bool(keep_background_music),
            bgm_gain_db=float(bgm_gain_db),
            voice_gain_db=float(voice_gain_db),
            max_source_duration=float(max_source_duration or 0.0),
            max_segments=int(max_segments or 0),
            work_root=work_root,
            job_name=job_name or "",
            device=default_device or "",
            auto_review_passes=int(auto_review_passes or 0),
            global_coherence_polish=int(global_coherence_polish or 0),
        )

    def render_review_view(
        review_payload,
        job_payload,
        search_query,
        filter_mode,
        selected_value,
    ):
        segments = _segments_from_state(review_payload)
        if not segments:
            return _empty_review_outputs()

        visible_segments = _filter_segments(segments, search_query, filter_mode)
        sel_idx = int(selected_value) if selected_value else None
        summary_html = _build_review_summary(segments, visible_segments)
        final_gate_html = _build_final_gate_html(segments)
        timeline_html = _build_dual_track_timeline_html(
            visible_segments,
            selected_index=sel_idx,
        )
        comparison_html = _build_comparison_cards_html(
            visible_segments,
            selected_index=sel_idx,
        )
        selector_choices = [
            (_segment_choice_label(segment), str(segment.index)) for segment in visible_segments
        ]
        if not visible_segments:
            return (
                summary_html,
                final_gate_html,
                timeline_html,
                "<div class='dub-empty'>No segments match the current filter.</div>",
                gr.update(choices=[], value=None),
                "",
                "",
                "",
                0.0,
                0.0,
                False,
                "",   # edited_emotion_cue
                "### Segment Inspector\n- No segment matches the current filter.",
                None,
            )

        available_values = {str(segment.index) for segment in visible_segments}
        if selected_value and str(selected_value) in available_values:
            active_value = str(selected_value)
        else:
            preferred = _pick_priority_segment(visible_segments)
            active_value = str(preferred.index if preferred is not None else visible_segments[0].index)
        active_segment = next(segment for segment in visible_segments if str(segment.index) == active_value)
        source_preview = None
        if job_payload and job_payload.get("job_dir"):
            source_preview = str(_DUBBER.export_source_preview(job_payload["job_dir"], active_segment))
        metrics_md = "\n".join(
            [
                "### Segment Inspector",
                f"- Segment: `#{active_segment.index}`",
                f"- Source window: `{_format_seconds_label(active_segment.start_seconds)} -> {_format_seconds_label(active_segment.end_seconds)}`",
                f"- Source text: `{active_segment.text}`",
                f"- Draft translation: `{active_segment.draft_translated_text or active_segment.translated_text}`",
                f"- Estimated Chinese duration: `{active_segment.estimated_tts_duration:.3f}s`",
                f"- Fit ratio: `{active_segment.fit_ratio:.3f}`",
                f"- Warnings: `{warning_summary(active_segment)}`",
                f"- Approved: `{'YES' if active_segment.approved else 'NO'}`",
                f"- Emotion cue: `{active_segment.emotion_cue or '(neutral)'}`",
            ]
        )
        return (
            summary_html,
            final_gate_html,
            timeline_html,
            comparison_html,
            gr.update(choices=selector_choices, value=active_value),
            active_segment.text,
            active_segment.draft_translated_text or active_segment.translated_text,
            active_segment.translated_text,
            active_segment.start_seconds,
            active_segment.end_seconds,
            active_segment.approved,
            active_segment.emotion_cue or "",
            metrics_md,
            source_preview,
        )

    def prepare_review_job(
        source_url,
        local_video_upload,
        local_video_path,
        moonshot_api_key,
        remember_api_key,
        moonshot_model,
        reference_audio_path,
        reference_last_path,
        reference_url,
        reference_start_seconds,
        reference_duration_seconds,
        whisper_model,
        tts_steps,
        guidance_scale,
        voice_gain_db,
        bgm_gain_db,
        keep_background_music,
        max_source_duration,
        max_segments,
        job_name,
        auto_approve_safe_segments,
        reuse_saved_draft,
        auto_review_passes,
        global_coherence_polish,
        search_query,
        filter_mode,
        progress=gr.Progress(track_tqdm=False),
    ):
        entered_api_key = moonshot_api_key or os.getenv("MOONSHOT_API_KEY") or ""
        _persist_api_settings(entered_api_key, remember_api_key)
        config = build_config(
            source_url,
            local_video_upload,
            local_video_path,
            entered_api_key,
            moonshot_model,
            reference_audio_path,
            reference_last_path,
            reference_url,
            reference_start_seconds,
            reference_duration_seconds,
            whisper_model,
            tts_steps,
            guidance_scale,
            voice_gain_db,
            bgm_gain_db,
            keep_background_music,
            max_source_duration,
            max_segments,
            job_name,
            auto_review_passes,
            global_coherence_polish,
        )
        if config.reference_audio_path:
            _persist_reference_path(config.reference_audio_path)
        log_lines: list[str] = []
        cache_db_path = Path(config.work_root).parent / DEFAULT_REVIEW_CACHE_DB
        loaded_from_cache = False

        def on_log(message: str):
            log_lines.append(message)

        result = None
        if reuse_saved_draft:
            result = _DUBBER.find_cached_review_draft(
                config,
                progress_callback=lambda value, desc: progress(value, desc=desc),
                log_callback=on_log,
            )
            loaded_from_cache = result is not None
        if result is None:
            result = _DUBBER.prepare_review(
                config,
                progress_callback=lambda value, desc: progress(value, desc=desc),
                log_callback=on_log,
            )
            try:
                _DUBBER.record_review_draft(config, result)
                log_lines.append(f"Recorded review draft in local database: {cache_db_path}")
            except Exception as exc:
                log_lines.append(
                    f"Warning: failed to record review draft in local database: {exc}"
                )
        else:
            log_lines.append(f"Loaded review draft from local database: {cache_db_path}")
        segments = load_segments_json(result.review_segments_path)
        auto_approve_note = ""
        if auto_approve_safe_segments:
            segments, approved_now, skipped_blocking = _auto_approve_non_blocking_segments(
                segments
            )
            auto_approve_note = _auto_approve_summary(
                approved_now,
                skipped_blocking,
                prefix="Review automation",
            )
            log_lines.append(auto_approve_note)
            if approved_now:
                _DUBBER.save_review_segments(result.job_dir, segments)
        segments_payload = [segment.to_dict() for segment in segments]
        job_payload = {
            "job_dir": result.job_dir,
            "title": result.title,
            "source_video_path": result.source_video_path,
            "review_segments_path": result.review_segments_path,
            "review_metadata_path": result.metadata_path,
            "source_subtitles_path": result.source_subtitles_path,
            "draft_subtitles_path": result.draft_subtitles_path,
        }
        review_outputs = render_review_view(
            segments_payload,
            job_payload,
            search_query,
            filter_mode,
            None,
        )
        summary_text = "\n".join(
            [
                "Mode: Loaded saved review draft from local database."
                if loaded_from_cache
                else "Mode: Generated a new review draft and recorded it locally.",
                f"Title: {result.title}",
                f"Job directory: {result.job_dir}",
                f"Local database: {cache_db_path}",
                auto_approve_note or "Review automation: disabled.",
                f"Review metadata: {result.metadata_path}",
                f"Review segments: {result.review_segments_path}",
            ]
        )
        return (
            result.source_video_path,
            result.source_subtitles_path,
            result.draft_subtitles_path,
            result.review_segments_path,
            result.metadata_path,
            summary_text,
            *review_outputs,
            False,
            job_payload,
            segments_payload,
            "\n".join(log_lines),
        )

    def refresh_review(search_query, filter_mode, selected_segment, review_state, job_state):
        return render_review_view(
            review_state,
            job_state,
            search_query,
            filter_mode,
            selected_segment,
        )

    def focus_priority_segment(review_state, job_state, search_query, filter_mode):
        segments = _segments_from_state(review_state)
        visible_segments = _filter_segments(segments, search_query, filter_mode)
        target = _pick_priority_segment(visible_segments)
        selected_value = str(target.index) if target is not None else None
        outputs = render_review_view(
            review_state,
            job_state,
            search_query,
            filter_mode,
            selected_value,
        )
        if target is None:
            return *outputs, False, "No segment is available under the current filter."
        if has_blocking_warnings(target):
            reason = f"Focused blocking segment #{target.index}."
        elif not target.approved:
            reason = f"Focused unapproved segment #{target.index}."
        elif target.warnings:
            reason = f"Focused warning segment #{target.index}."
        else:
            reason = f"Focused segment #{target.index}."
        return *outputs, False, reason

    def apply_selected_segment(
        selected_segment,
        edited_translation,
        edited_start_seconds,
        edited_end_seconds,
        edited_approved,
        edited_emotion_cue,
        review_state,
        job_state,
        search_query,
        filter_mode,
    ):
        if not job_state or not job_state.get("job_dir"):
            raise ValueError("Prepare a review draft first.")
        if not selected_segment:
            raise ValueError("Select a segment to edit.")
        segments = _segments_from_state(review_state)
        target_value = str(selected_segment)
        for segment in segments:
            if str(segment.index) != target_value:
                continue
            segment.translated_text = (edited_translation or "").strip()
            segment.start_seconds = float(edited_start_seconds)
            segment.end_seconds = float(edited_end_seconds)
            segment.approved = bool(edited_approved)
            segment.emotion_cue = (edited_emotion_cue or "").strip()
            break
        else:
            raise ValueError(f"Segment not found: {selected_segment}")

        segments = refresh_segments_analysis(segments)
        _DUBBER.save_review_segments(job_state["job_dir"], segments)
        payload = _segments_to_state(segments)
        outputs = render_review_view(
            payload,
            job_state,
            search_query,
            filter_mode,
            selected_segment,
        )
        return payload, *outputs, False, f"Saved changes for segment #{selected_segment}."

    def retranslate_selected_segment(
        selected_segment,
        review_state,
        job_state,
        search_query,
        filter_mode,
        moonshot_api_key,
        moonshot_model,
    ):
        if not moonshot_api_key and not os.getenv("MOONSHOT_API_KEY"):
            raise ValueError("Moonshot API key is required for re-translation.")
        if not selected_segment:
            raise ValueError("Select a segment to re-translate.")
        segments = _segments_from_state(review_state)
        target = next(
            (segment for segment in segments if str(segment.index) == str(selected_segment)),
            None,
        )
        if target is None:
            raise ValueError(f"Segment not found: {selected_segment}")
        translator = MoonshotTranslator(
            api_key=moonshot_api_key or os.getenv("MOONSHOT_API_KEY", ""),
            model=moonshot_model,
        )
        translation = translator.translate_batch([target])[0]
        target.translated_text = translation
        target.approved = False
        segments = refresh_segments_analysis(segments)
        _DUBBER.save_review_segments(job_state["job_dir"], segments)
        payload = _segments_to_state(segments)
        outputs = render_review_view(
            payload,
            job_state,
            search_query,
            filter_mode,
            selected_segment,
        )
        return payload, *outputs, False, f"Re-translated segment #{selected_segment} with Moonshot."

    def preview_selected_segment(
        selected_segment,
        review_state,
        job_state,
        source_url,
        local_video_upload,
        local_video_path,
        moonshot_api_key,
        moonshot_model,
        reference_audio_path,
        reference_url,
        reference_start_seconds,
        reference_duration_seconds,
        whisper_model,
        tts_steps,
        guidance_scale,
        voice_gain_db,
        bgm_gain_db,
        keep_background_music,
        max_source_duration,
        max_segments,
        job_name,
        progress=gr.Progress(track_tqdm=False),
    ):
        if not selected_segment:
            raise ValueError("Select a segment first.")
        segments = _segments_from_state(review_state)
        segment = next(
            (item for item in segments if str(item.index) == str(selected_segment)),
            None,
        )
        if segment is None:
            raise ValueError(f"Segment not found: {selected_segment}")
        config = build_config(
            source_url,
            local_video_upload,
            local_video_path,
            moonshot_api_key or os.getenv("MOONSHOT_API_KEY", ""),
            moonshot_model,
            reference_audio_path,
            reference_url,
            reference_start_seconds,
            reference_duration_seconds,
            whisper_model,
            tts_steps,
            guidance_scale,
            voice_gain_db,
            bgm_gain_db,
            keep_background_music,
            max_source_duration,
            max_segments,
            job_name,
            0,  # no re-review for preview renders
        )
        log_lines: list[str] = []

        def on_log(message: str):
            log_lines.append(message)

        try:
            preview_path = _DUBBER.render_segment_preview(
                config,
                job_state["job_dir"],
                segment,
                progress_callback=lambda value, desc: progress(value, desc=desc),
                log_callback=on_log,
            )
            return str(preview_path), "\n".join(log_lines)
        except Exception as exc:
            log_lines.append(f"Preview failed: {_format_runtime_error(exc)}")
            return None, "\n".join(log_lines)

    def auto_approve_non_blocking_segments(review_state, job_state, search_query, filter_mode):
        if not job_state or not job_state.get("job_dir"):
            raise ValueError("Prepare a review draft first.")
        segments = _segments_from_state(review_state)
        segments, approved_now, skipped_blocking = _auto_approve_non_blocking_segments(
            segments
        )
        segments = refresh_segments_analysis(segments)
        _DUBBER.save_review_segments(job_state["job_dir"], segments)
        payload = _segments_to_state(segments)
        outputs = render_review_view(
            payload,
            job_state,
            search_query,
            filter_mode,
            None,
        )
        message = _auto_approve_summary(
            approved_now,
            skipped_blocking,
            prefix="Review automation",
        )
        return payload, *outputs, False, message

    def handle_select_from_html(evt: gr.EventData, search_query, filter_mode, review_state, job_state):
        index = None
        if hasattr(evt, "index"):
            index = evt.index
        elif hasattr(evt, "_data") and isinstance(evt._data, dict):
            index = evt._data.get("index")
        return render_review_view(
            review_state,
            job_state,
            search_query,
            filter_mode,
            index,
        )

    def handle_quick_approve(evt: gr.EventData, review_state, job_state, search_query, filter_mode):
        index = None
        if hasattr(evt, "index"):
            index = evt.index
        elif hasattr(evt, "_data") and isinstance(evt._data, dict):
            index = evt._data.get("index")
        if not index or not job_state or not job_state.get("job_dir"):
            return review_state, *render_review_view(review_state, job_state, search_query, filter_mode, None), False, ""
        segments = _segments_from_state(review_state)
        target = next((s for s in segments if str(s.index) == str(index)), None)
        if target is None:
            return review_state, *render_review_view(review_state, job_state, search_query, filter_mode, index), False, ""
        target.approved = not target.approved
        segments = refresh_segments_analysis(segments)
        _DUBBER.save_review_segments(job_state["job_dir"], segments)
        payload = _segments_to_state(segments)
        outputs = render_review_view(payload, job_state, search_query, filter_mode, index)
        action = "Approved" if target.approved else "Unapproved"
        return payload, *outputs, False, f"{action} segment #{index}."

    def llm_polish_all_segments(
        review_state,
        job_state,
        moonshot_api_key,
        moonshot_model,
        global_coherence_polish,
        search_query,
        filter_mode,
        progress=gr.Progress(track_tqdm=False),
    ):
        """Run a global coherence polish pass on all translated segments."""
        if not job_state or not job_state.get("job_dir"):
            raise ValueError("Prepare a review draft first.")
        api_key = moonshot_api_key or os.getenv("MOONSHOT_API_KEY", "")
        if not api_key:
            raise ValueError("Moonshot API key is required for polish.")
        chunk_size = int(global_coherence_polish or 60)
        if chunk_size <= 0:
            raise ValueError("全局润色 chunk 大小必须大于 0。")

        segments = _segments_from_state(review_state)
        if not segments:
            raise ValueError("No segments to polish.")
        blocking_before = [s.index for s in segments if has_blocking_warnings(s)]
        if blocking_before:
            payload = _segments_to_state(segments)
            outputs = render_review_view(payload, job_state, search_query, filter_mode, None)
            return (
                payload,
                *outputs,
                False,
                f"当前仍有 {len(blocking_before)} 个 blocking 段落。请先点“🔧 1. 自动修复 Blocking”，修完再做整体润色。",
            )
        original_segment_state = {
            seg.index: {
                "translated_text": seg.translated_text,
                "approved": seg.approved,
            }
            for seg in segments
        }

        progress(0.05, desc=f"正在对 {len(segments)} 段译文进行整体润色…")
        translator = MoonshotTranslator(api_key=api_key, model=moonshot_model)

        review_metadata = None
        try:
            import json as _json
            from omnivoice.pipeline.youtube_dub import _workspace_from_job_dir
            ws = _workspace_from_job_dir(job_state["job_dir"])
            review_metadata = _json.loads(ws.review_metadata_path.read_text(encoding="utf-8"))
        except Exception:
            pass
        video_title = (review_metadata or {}).get("title", "")

        log_lines: list[str] = [f"[Polish] chunk_size={chunk_size}, {len(segments)} segments…"]

        def on_stream(text: str):
            log_lines.append(text)

        segments, polished_count = translator.polish_segments_coherence(
            segments,
            chunk_size=chunk_size,
            video_title=video_title,
            stream_callback=on_stream,
        )
        reverted_new_blocking = 0
        for seg in segments:
            original = original_segment_state.get(seg.index)
            if not original:
                continue
            if seg.translated_text != original["translated_text"] and has_blocking_warnings(seg):
                seg.translated_text = original["translated_text"]
                seg.approved = bool(original["approved"])
                reverted_new_blocking += 1
        if reverted_new_blocking:
            segments = refresh_segments_analysis(segments)
        kept_polished_count = sum(
            1
            for seg in segments
            if seg.translated_text != original_segment_state.get(seg.index, {}).get("translated_text", "")
        )
        progress(0.95, desc="保存润色结果…")
        _DUBBER.save_review_segments(job_state["job_dir"], segments)
        payload = _segments_to_state(segments)
        outputs = render_review_view(payload, job_state, search_query, filter_mode, None)
        msg_parts = [f"整体润色完成：{kept_polished_count} 段已重写"]
        if reverted_new_blocking:
            msg_parts.append(f"{reverted_new_blocking} 段因会引入 blocking 已自动回退")
        elif polished_count and kept_polished_count == polished_count:
            msg_parts.append("安全模式未发现新增 blocking")
        msg_parts.append("润色后段落需重新确认批准")
        msg_parts.append("建议下一步：检查关键句后再点“🎭 3. 自动分配情绪”")
        msg = "；".join(msg_parts) + "。"
        return payload, *outputs, False, msg

    def llm_assign_emotions(
        review_state,
        job_state,
        moonshot_api_key,
        moonshot_model,
        search_query,
        filter_mode,
        progress=gr.Progress(track_tqdm=False),
    ):
        if not job_state or not job_state.get("job_dir"):
            raise ValueError("Prepare a review draft first.")
        api_key = moonshot_api_key or os.getenv("MOONSHOT_API_KEY", "")
        if not api_key:
            raise ValueError("Moonshot API key is required.")
        segments = _segments_from_state(review_state)
        progress(0.05, desc=f"正在为 {len(segments)} 段自动分配情绪…")
        translator = MoonshotTranslator(api_key=api_key, model=moonshot_model)

        review_metadata = None
        try:
            import json as _json
            from omnivoice.pipeline.youtube_dub import _workspace_from_job_dir
            ws = _workspace_from_job_dir(job_state["job_dir"])
            review_metadata = _json.loads(ws.review_metadata_path.read_text(encoding="utf-8"))
        except Exception:
            pass
        video_title = (review_metadata or {}).get("title", "")

        log_lines: list[str] = []

        def on_stream(text: str):
            log_lines.append(text)

        cues = [c for c in EMOTION_CUE_CHOICES if c]
        segments, assigned_count = translator.assign_emotion_cues(
            segments,
            available_cues=cues,
            video_title=video_title,
            stream_callback=on_stream,
        )
        progress(0.95, desc="保存情绪标注…")
        _DUBBER.save_review_segments(job_state["job_dir"], segments)
        payload = _segments_to_state(segments)
        outputs = render_review_view(payload, job_state, search_query, filter_mode, None)
        remaining_blocking = sum(1 for seg in segments if has_blocking_warnings(seg))
        msg_parts = [f"情绪分配完成：{assigned_count} 段被标注了情绪风格"]
        if remaining_blocking:
            msg_parts.append(
                f"当前仍有 {remaining_blocking} 个 blocking 段，情绪分配不影响时长，建议在译文定稿后再点一次"
            )
        else:
            msg_parts.append("情绪分配不影响时长，适合在译文基本定稿后使用")
        return payload, *outputs, False, "；".join(msg_parts) + "。"

    def llm_fix_blocking_segments(
        review_state,
        job_state,
        moonshot_api_key,
        moonshot_model,
        search_query,
        filter_mode,
        progress=gr.Progress(track_tqdm=False),
    ):
        if not job_state or not job_state.get("job_dir"):
            raise ValueError("Prepare a review draft first.")
        api_key = moonshot_api_key or os.getenv("MOONSHOT_API_KEY", "")
        if not api_key:
            raise ValueError("Moonshot API key is required for LLM auto-fix.")
        segments = _segments_from_state(review_state)
        blocking = [s for s in segments if has_blocking_warnings(s)]
        if not blocking:
            payload = _segments_to_state(segments)
            outputs = render_review_view(payload, job_state, search_query, filter_mode, None)
            return payload, *outputs, False, "没有 blocking 段落，无需修复。"

        progress(0.1, desc=f"正在让 LLM 修复 {len(blocking)} 个 blocking 段落…")
        translator = MoonshotTranslator(api_key=api_key, model=moonshot_model)
        log_lines: list[str] = [f"[LLM Fix] 共 {len(blocking)} 个 blocking 段落需要修复…"]

        review_metadata = None
        try:
            import json as _json
            from omnivoice.pipeline.youtube_dub import _workspace_from_job_dir
            ws = _workspace_from_job_dir(job_state["job_dir"])
            review_metadata = _json.loads(ws.review_metadata_path.read_text(encoding="utf-8"))
        except Exception:
            pass
        video_title = (review_metadata or {}).get("title", "")

        def on_stream(text: str):
            log_lines.append(text)

        segments, fixed_count, unfixable_count = translator.fix_blocking_segments(
            segments,
            video_title=video_title,
            stream_callback=on_stream,
        )
        progress(0.9, desc="保存修复结果…")
        _DUBBER.save_review_segments(job_state["job_dir"], segments)
        payload = _segments_to_state(segments)
        outputs = render_review_view(payload, job_state, search_query, filter_mode, None)

        still_blocking = sum(1 for s in segments if has_blocking_warnings(s))
        msg_parts = [f"LLM 修复完成：{fixed_count} 段已修复"]
        if unfixable_count:
            msg_parts.append(f"{unfixable_count} 段因时间窗无效无法自动修复（需手动调整时间戳）")
        if still_blocking:
            msg_parts.append(f"仍有 {still_blocking} 个 blocking 段落（译文仍过长，请人工缩短）")
        else:
            msg_parts.append("当前已无 blocking，可继续做“✨ 2. 整体润色”，译文定稿后再做“🎭 3. 自动分配情绪”")
        return payload, *outputs, False, "；".join(msg_parts) + "。"

    def revert_selected_to_draft(
        selected_segment,
        review_state,
        job_state,
        search_query,
        filter_mode,
    ):
        """Reset the selected segment's translated_text to its AI draft and clear approval."""
        if not job_state or not job_state.get("job_dir"):
            raise ValueError("Prepare a review draft first.")
        if not selected_segment:
            raise ValueError("Select a segment to revert.")
        segments = _segments_from_state(review_state)
        target = next(
            (s for s in segments if str(s.index) == str(selected_segment)),
            None,
        )
        if target is None:
            raise ValueError(f"Segment not found: {selected_segment}")
        if not target.draft_translated_text:
            raise ValueError(f"Segment #{selected_segment} has no saved AI draft to revert to.")
        target.translated_text = target.draft_translated_text
        target.approved = False
        segments = refresh_segments_analysis(segments)
        _DUBBER.save_review_segments(job_state["job_dir"], segments)
        payload = _segments_to_state(segments)
        outputs = render_review_view(payload, job_state, search_query, filter_mode, selected_segment)
        return payload, *outputs, False, f"Reverted segment #{selected_segment} to AI draft."

    def batch_search_and_replace(
        search_term,
        replace_term,
        replace_mode,
        review_state,
        job_state,
        search_query,
        filter_mode,
    ):
        """Apply a find-and-replace across all translated texts."""
        if not job_state or not job_state.get("job_dir"):
            raise ValueError("Prepare a review draft first.")
        if not (search_term or "").strip():
            raise ValueError("Search term cannot be empty.")
        segments = _segments_from_state(review_state)
        replaced_count = 0
        for seg in segments:
            text = seg.translated_text or ""
            if search_term not in text:
                continue
            new_text = text.replace(search_term, (replace_term or ""))
            seg.translated_text = new_text.strip()
            if replace_mode == "替换并取消批准":
                seg.approved = False
            replaced_count += 1
        segments = refresh_segments_analysis(segments)
        _DUBBER.save_review_segments(job_state["job_dir"], segments)
        payload = _segments_to_state(segments)
        outputs = render_review_view(payload, job_state, search_query, filter_mode, None)
        return (
            payload,
            *outputs,
            False,
            f'批量替换完成：共修改 {replaced_count} 段。"{search_term}" -> "{replace_term or ""}"',
        )

    def render_final_video(
        review_confirmed,
        review_state,
        job_state,
        source_url,
        local_video_upload,
        local_video_path,
        moonshot_api_key,
        moonshot_model,
        reference_audio_path,
        reference_last_path,
        reference_url,
        reference_start_seconds,
        reference_duration_seconds,
        whisper_model,
        tts_steps,
        guidance_scale,
        voice_gain_db,
        bgm_gain_db,
        keep_background_music,
        max_source_duration,
        max_segments,
        job_name,
        auto_approve_safe_segments,
        progress=gr.Progress(track_tqdm=False),
    ):
        log_lines: list[str] = []

        def on_log(message: str):
            log_lines.append(message)

        try:
            if not review_confirmed:
                raise ValueError("Please confirm that the reviewed text and timeline are correct.")
            if not job_state or not job_state.get("job_dir"):
                raise ValueError("Prepare and review a draft first.")
            segments = _segments_from_state(review_state)
            if auto_approve_safe_segments:
                segments, approved_now, skipped_blocking = _auto_approve_non_blocking_segments(
                    segments
                )
                auto_approve_message = _auto_approve_summary(
                    approved_now,
                    skipped_blocking,
                    prefix="Final render automation",
                )
                log_lines.append(auto_approve_message)
                if approved_now:
                    _DUBBER.save_review_segments(job_state["job_dir"], segments)
            config = build_config(
                source_url,
                local_video_upload,
                local_video_path,
                moonshot_api_key or os.getenv("MOONSHOT_API_KEY", ""),
                moonshot_model,
                reference_audio_path,
                reference_last_path,
                reference_url,
                reference_start_seconds,
                reference_duration_seconds,
                whisper_model,
                tts_steps,
                guidance_scale,
                voice_gain_db,
                bgm_gain_db,
                keep_background_music,
                max_source_duration,
                max_segments,
                job_name,
                0,  # no re-review during final render
            )
            result = _DUBBER.render_final(
                config,
                job_state["job_dir"],
                segments=segments,
                progress_callback=lambda value, desc: progress(value, desc=desc),
                log_callback=on_log,
                require_approval=True,
            )
            summary_text = "\n".join(
                [
                    f"Title: {result.title}",
                    f"Job directory: {result.job_dir}",
                    f"Reference clip used: {result.reference_clip_path}",
                    f"Dubbed video: {result.dubbed_video_path}",
                    f"Dubbed audio: {result.dubbed_audio_path}",
                    f"Subtitles: {result.subtitles_path}",
                    f"Metadata: {result.metadata_path}",
                ]
            )
            return (
                result.dubbed_video_path,
                result.dubbed_audio_path,
                result.subtitles_path,
                result.segments_json_path,
                result.metadata_path,
                result.reference_clip_path,
                summary_text,
                "\n".join(log_lines),
            )
        except Exception as exc:
            message = _format_runtime_error(exc)
            log_lines.append(f"Final render blocked: {message}")
            return (
                None,
                None,
                None,
                None,
                None,
                None,
                f"Final render blocked.\n{message}",
                "\n".join(log_lines),
            )

    with gr.Blocks(title="OmniVoice YouTube Dub") as demo:
        saved_settings = gr.State(ui_config)
        review_state = gr.State([])
        job_state = gr.State({})

        gr.HTML(
            """
<div class="app-hero">
  <div class="app-hero-copy">
    <div class="app-eyebrow">OmniVoice · YouTube 中文配音</div>
    <h1>三步完成 AI 配音</h1>
    <p>填写来源和参数 → 逐句审核翻译 → 一键渲染成品视频</p>
  </div>
  <div class="hero-steps">
    <div class="hero-step"><strong>Step 1 — 设置并生成草案</strong><span>填写视频来源、API Key 和参考音色，点击生成。</span></div>
    <div class="hero-step"><strong>Step 2 — 审核与编辑</strong><span>逐句检查时间轴，修改不自然的译文，批准后继续。</span></div>
    <div class="hero-step"><strong>Step 3 — 最终渲染</strong><span>确认审核完成，点击渲染，下载配音视频。</span></div>
  </div>
</div>
"""
        )

        # ── Step 1: 设置 & 生成 ──────────────────────────────────────────────
        with gr.Row(elem_classes=["layout-row"]):
            # 左栏：所有必填输入 + 生成按钮
            with gr.Column(scale=5, elem_classes=["section-card"]):
                gr.HTML(
                    "<div class='step-banner'>"
                    "<div class='step-chip'>Step 1</div>"
                    "<h2 class='section-title' style='margin:6px 0 2px;'>设置并生成草案</h2>"
                    "<p class='section-kicker'>填写来源、API Key 和参考音色，然后点击生成按钮。</p>"
                    "</div>"
                )

                # 来源视频
                source_url = gr.Textbox(
                    label="源视频 YouTube URL",
                    placeholder="https://www.youtube.com/watch?v=...",
                )
                with gr.Accordion("上传本地视频（可选，优先级高于 URL）", open=False, elem_classes=["advanced-panel"]):
                    local_video_upload = gr.File(
                        label="本地视频文件",
                        file_types=["video", ".mp4", ".mov", ".mkv", ".webm", ".avi"],
                        type="filepath",
                    )
                    local_video_path = gr.Textbox(
                        label="本地视频文件路径",
                        placeholder=r"G:\videos\example.mp4",
                    )

                gr.HTML("<hr style='border:none;border-top:1px solid rgba(148,163,184,0.15);margin:8px 0;'>")

                # API + 模型
                with gr.Row(elem_classes=["split-row"]):
                    moonshot_api_key = gr.Textbox(
                        label="Moonshot API Key",
                        type="password",
                        value=ui_config.get("moonshot_api_key", os.getenv("MOONSHOT_API_KEY", "")),
                        placeholder="sk-...",
                    )
                    moonshot_model = gr.Dropdown(
                        label="翻译模型",
                        choices=["kimi-k2-turbo-preview", "kimi-k2-0905-preview"],
                        value="kimi-k2-turbo-preview",
                    )
                remember_api_key = gr.Checkbox(
                    label="在本机记住 API Key（存入 local/youtube_dub/ui_config.json）",
                    value=bool(ui_config.get("remember_api_key", True)),
                )

                gr.HTML("<hr style='border:none;border-top:1px solid rgba(148,163,184,0.15);margin:8px 0;'>")

                # 参考音色
                gr.HTML("<p class='section-kicker' style='margin:0 0 6px;'>参考音色</p>")
                _saved_ref = ui_config.get("last_reference_path", "")
                _default_ref_source = "沿用上次" if _saved_ref else "本地上传"
                reference_source = gr.Radio(
                    label="音色来源",
                    choices=["本地上传", "YouTube 片段", "沿用上次"],
                    value=_default_ref_source,
                    elem_classes=["ref-source-radio"],
                )
                with gr.Group(elem_classes=["ref-local-group"]) as ref_local_group:
                    reference_audio_path = gr.Audio(
                        label="上传参考音频",
                        type="filepath",
                    )
                with gr.Group(elem_classes=["ref-url-group"], visible=False) as ref_url_group:
                    with gr.Row(elem_classes=["split-row"]):
                        reference_url = gr.Textbox(
                            label="参考音色 YouTube URL",
                            placeholder="https://www.youtube.com/watch?v=...",
                        )
                        reference_start_seconds = gr.Number(
                            label="截取起点 (秒)",
                            value=0,
                            precision=1,
                        )
                        reference_duration_seconds = gr.Number(
                            label="截取时长 (秒)",
                            value=12,
                            precision=1,
                        )
                with gr.Group(elem_classes=["ref-last-group"], visible=bool(_saved_ref)) as ref_last_group:
                    reference_last_path = gr.Textbox(
                        label="上次使用的参考音频路径",
                        value=_saved_ref,
                        placeholder="（首次使用后自动记录）",
                        interactive=True,
                    )

                gr.HTML("<hr style='border:none;border-top:1px solid rgba(148,163,184,0.15);margin:8px 0;'>")

                # 任务选项
                with gr.Row(elem_classes=["split-row"]):
                    job_name = gr.Textbox(
                        label="任务名称（可选，留空自动生成）",
                        placeholder="my_video_dub",
                    )
                    auto_approve_safe_segments = gr.Checkbox(
                        label="自动批准无阻塞段落",
                        value=True,
                        info="生成草案和最终渲染时自动批准所有无 blocking 的段落，只需手动修阻塞句。",
                    )
                    reuse_saved_draft = gr.Checkbox(
                        label="复用已保存的草案",
                        value=True,
                        info="来源视频和配置相同时，直接加载上次的草案，无需重新生成。",
                    )

                # 生成按钮 + 摘要
                prepare_button = gr.Button(
                    "▶  Step 1 — 生成草案",
                    variant="primary",
                    elem_classes=["primary-action-button"],
                )
                draft_summary = gr.Textbox(label="草案生成摘要", lines=4, interactive=False)

            # 右栏：渲染选项 + 高级参数
            with gr.Column(scale=2, elem_classes=["section-card"]):
                gr.HTML(
                    "<h2 class='section-title'>渲染选项</h2>"
                    "<p class='section-kicker'>混音音量和生成质量，默认值适合大多数场景。</p>"
                )
                keep_background_music = gr.Checkbox(
                    label="保留背景音乐",
                    value=True,
                )
                bgm_gain_db = gr.Slider(
                    label="背景音乐音量 (dB)",
                    minimum=-12.0,
                    maximum=6.0,
                    value=0.0,
                    step=0.5,
                )
                voice_gain_db = gr.Slider(
                    label="中文配音音量 (dB)",
                    minimum=-6.0,
                    maximum=12.0,
                    value=2.0,
                    step=0.5,
                )
                with gr.Accordion("高级参数", open=False, elem_classes=["advanced-panel"]):
                    gr.Markdown(
                        "英文源视频使用英文专用 Whisper 转写；参考音色会自动切换到多语言模型，避免中文音频被误识别为英文。"
                    )
                    auto_review_passes = gr.Slider(
                        label="LLM 自动审核轮数（0 = 关闭，推荐 2）",
                        minimum=0,
                        maximum=4,
                        value=2,
                        step=1,
                        info="翻译完成后，让 Kimi 对每段译文做质量审核并自动修正。通过的段落会被自动批准，节省大量人工审核时间。",
                    )
                    global_coherence_polish = gr.Slider(
                        label="全局润色 chunk 大小（0 = 关闭，推荐 60）",
                        minimum=0,
                        maximum=120,
                        value=60,
                        step=10,
                        info="审核后对全部译文整体润色，使语气、术语、衔接词统一自然。数值越大每次 API 调用覆盖段落越多；视频较长时可适当降低。",
                    )
                    whisper_model = gr.Dropdown(
                        label="Whisper 转写模型",
                        choices=["tiny.en", "base.en", "small.en", "medium.en"],
                        value="small.en",
                    )
                    tts_steps = gr.Slider(
                        label="OmniVoice 推理步数（步数越高质量越好，速度越慢）",
                        minimum=4,
                        maximum=32,
                        value=16,
                        step=1,
                    )
                    guidance_scale = gr.Slider(
                        label="Guidance Scale",
                        minimum=0.0,
                        maximum=4.0,
                        value=2.0,
                        step=0.1,
                    )
                    with gr.Row(elem_classes=["split-row"]):
                        max_source_duration = gr.Number(
                            label="源视频截断时长（秒，0 = 完整视频）",
                            value=0,
                            precision=1,
                        )
                        max_segments = gr.Number(
                            label="段落数量上限（0 = 全部）",
                            value=0,
                            precision=0,
                        )
                with gr.Accordion("环境状态", open=False, elem_classes=["advanced-panel"]):
                    env_status = gr.Markdown(_env_status_markdown())

        # ── Step 2: 审核工作区 ────────────────────────────────────────────────
        with gr.Row(elem_classes=["layout-row"]):
            # 时间轴 + 对比卡
            with gr.Column(scale=3, elem_classes=["section-card"]):
                gr.HTML(
                    "<div class='step-banner'>"
                    "<div class='step-chip'>Step 2</div>"
                    "<h2 class='section-title' style='margin:6px 0 2px;'>审核工作区</h2>"
                    "<p class='section-kicker'>点击时间轴行或对比卡，右侧编辑器会自动跳到该段。批准所有句子后方可渲染。</p>"
                    "</div>"
                )
                review_summary = gr.HTML(
                    "<div><h3>审核概览</h3><p style='color:#64748b;'>请先在 Step 1 生成草案。</p></div>"
                )
                final_gate = gr.HTML(
                    "<div class='gate-card gate-muted'><strong>最终渲染已锁定</strong>"
                    "<p>生成草案后，此处会显示渲染前检查结果。</p></div>"
                )
                # ── LLM 操作行（主要） ──────────────────────────────────────────
                gr.HTML(
                    "<div class='toolbar-label'>🤖 LLM 优化 "
                    "<span style='color:#64748b;font-size:11px;font-weight:400;'>"
                    "推荐顺序：修复 → 润色 → 情绪</span></div>"
                )
                with gr.Row(elem_classes=["compact-tools", "llm-toolbar"]):
                    llm_fix_blocking_button = gr.Button("🔧 1. 修复 Blocking", elem_classes=["accent-action-button"])
                    llm_polish_button = gr.Button("✨ 2. 整体润色", elem_classes=["accent-action-button"])
                    llm_emotion_button = gr.Button("🎭 3. 分配情绪", elem_classes=["accent-action-button"])
                    approve_all_button = gr.Button("✅ 一键批准无阻塞段", elem_classes=["secondary-action-button"])
                review_log = gr.Textbox(
                    label="LLM 操作日志",
                    lines=3,
                    max_lines=6,
                    interactive=False,
                    placeholder="点击上方 LLM 按钮后，这里会显示操作结果…",
                    elem_classes=["review-log-box"],
                )
                # ── 搜索筛选行（辅助） ─────────────────────────────────────────
                with gr.Row(elem_classes=["compact-tools", "review-toolbar"]):
                    review_search = gr.Textbox(
                        label="搜索",
                        placeholder="原文 / 译文 / 警告 / 序号",
                        scale=3,
                    )
                    review_filter = gr.Dropdown(
                        label="状态筛选",
                        choices=["all", "flagged", "blocking", "unapproved", "approved"],
                        value="all",
                        scale=2,
                    )
                    refresh_button = gr.Button("刷新", elem_classes=["secondary-action-button"], scale=1)
                    focus_issue_button = gr.Button("⚠ 跳到问题段", elem_classes=["secondary-action-button"], scale=1)
                with gr.Tabs():
                    with gr.Tab("时间轴"):
                        review_timeline = gr.HTML(
                            "<div class='dub-empty'>先完成 Step 1。</div>",
                            max_height=560,
                            js_on_load="""
                            element.querySelectorAll('.dub-row[data-index]').forEach(row => {
                                row.addEventListener('click', () => {
                                    trigger('select', {index: row.getAttribute('data-index')});
                                });
                            });
                            """,
                        )
                    with gr.Tab("对比卡片"):
                        review_comparison = gr.HTML(
                            "<div class='dub-empty'>先完成 Step 1。</div>",
                            max_height=620,
                            js_on_load="""
                            element.querySelectorAll('.cmp-approve-btn').forEach(btn => {
                                btn.addEventListener('click', (e) => {
                                    e.stopPropagation();
                                    trigger('approve', {index: btn.getAttribute('data-index')});
                                });
                            });
                            element.querySelectorAll('.cmp-card[data-index]').forEach(card => {
                                card.addEventListener('click', () => {
                                    trigger('select', {index: card.getAttribute('data-index')});
                                });
                            });
                            const sel = element.querySelector('.cmp-card.selected');
                            if (sel) sel.scrollIntoView({behavior: 'smooth', block: 'nearest'});
                            """,
                        )
                with gr.Accordion("批量查找 & 替换", open=False, elem_classes=["advanced-panel"]):
                    gr.Markdown("对**所有段落**的译文执行字符串替换，可用于统一术语或修正常见错误。")
                    with gr.Row():
                        batch_search_term = gr.Textbox(
                            label="查找",
                            placeholder="要替换的文字",
                            scale=3,
                        )
                        batch_replace_term = gr.Textbox(
                            label="替换为",
                            placeholder="（留空则删除）",
                            scale=3,
                        )
                        batch_replace_mode = gr.Dropdown(
                            label="批准状态",
                            choices=["保持批准状态不变", "替换并取消批准"],
                            value="替换并取消批准",
                            scale=2,
                        )
                    batch_replace_button = gr.Button(
                        "执行批量替换", elem_classes=["accent-action-button"]
                    )

            # 右侧：段落编辑器
            with gr.Column(scale=2, elem_classes=["section-card", "editor-panel"]):
                gr.HTML(
                    "<h2 class='section-title'>段落编辑器</h2>"
                    "<p class='section-kicker'>点击时间轴或对比卡选中段落，在此处编辑译文与时间轴，然后保存。</p>"
                )
                selected_segment = gr.Dropdown(label="当前段落", choices=[], value=None)
                source_line = gr.Textbox(label="英文原文", lines=2, interactive=False)
                draft_line = gr.Textbox(label="AI 草稿译文（只读参考）", lines=2, interactive=False)
                edited_line = gr.Textbox(label="当前译文（可编辑）", lines=4)
                with gr.Row(elem_classes=["editor-metrics"]):
                    edited_start_seconds = gr.Number(label="起点 (s)", precision=3, scale=2)
                    edited_end_seconds = gr.Number(label="终点 (s)", precision=3, scale=2)
                    edited_emotion_cue = gr.Dropdown(
                        label="情绪风格",
                        choices=EMOTION_CUE_CHOICES,
                        value="",
                        scale=3,
                        info="空 = 中性语速；小声/耳语 = 耳语模式。",
                    )
                    edited_approved = gr.Checkbox(label="已批准", value=False, scale=1)
                with gr.Row(elem_classes=["compact-tools", "editor-actions"]):
                    apply_button = gr.Button(
                        "保存修改", variant="primary", elem_classes=["primary-action-button"]
                    )
                    retranslate_button = gr.Button(
                        "AI 重新翻译", elem_classes=["secondary-action-button"]
                    )
                    revert_draft_button = gr.Button(
                        "恢复草稿", elem_classes=["secondary-action-button"]
                    )
                    preview_button = gr.Button(
                        "试听 TTS", elem_classes=["secondary-action-button"]
                    )
                source_segment_audio = gr.Audio(label="原声片段", type="filepath")
                preview_segment_audio = gr.Audio(label="中文配音试听", type="filepath")
                with gr.Accordion("详细指标", open=False, elem_classes=["advanced-panel"]):
                    segment_metrics = gr.Markdown("### Segment Inspector\n- No segment selected.")

        # ── Step 3: 最终渲染 & 输出 ──────────────────────────────────────────
        with gr.Row(elem_classes=["layout-row"]):
            with gr.Column(scale=2, elem_classes=["section-card"]):
                gr.HTML(
                    "<div class='step-banner'>"
                    "<div class='step-chip'>Step 3</div>"
                    "<h2 class='section-title' style='margin:6px 0 2px;'>最终渲染</h2>"
                    "<p class='section-kicker'>确认审核通过后，点击渲染按钮。渲染期间请勿关闭页面。</p>"
                    "</div>"
                )
                review_confirmed = gr.Checkbox(
                    label="我已确认译文和时间轴正确，可以开始最终渲染",
                    value=False,
                    info="任何审核编辑操作都会重置此确认，渲染前需重新勾选。",
                )
                focus_issue_button_final = gr.Button(
                    "跳到下一个阻塞问题", elem_classes=["secondary-action-button"]
                )
                render_button = gr.Button(
                    "▶  Step 3 — 渲染最终配音视频",
                    variant="primary",
                    elem_classes=["primary-action-button"],
                )
                final_summary = gr.Textbox(label="渲染摘要", lines=7, interactive=False)
                with gr.Accordion("渲染日志", open=False, elem_classes=["advanced-panel"]):
                    final_log = gr.Textbox(label="Final Render Log", lines=12)

            with gr.Column(scale=3, elem_classes=["section-card"]):
                gr.HTML("<h2 class='section-title'>输出文件</h2>")
                output_video = gr.Video(label="配音视频")
                with gr.Row(elem_classes=["asset-grid"]):
                    output_audio = gr.Audio(label="配音音轨", type="filepath")
                    output_subtitles = gr.File(label="中文字幕 (SRT)")
                with gr.Accordion("草案文件 & 技术输出", open=False, elem_classes=["advanced-panel"]):
                    with gr.Row():
                        source_preview_video = gr.Video(label="源视频预览")
                    with gr.Row():
                        source_subtitles_file = gr.File(label="英文字幕")
                        draft_subtitles_file = gr.File(label="中文草稿字幕")
                        review_segments_file = gr.File(label="Segments JSON")
                        review_metadata_file = gr.File(label="Review Metadata")
                    with gr.Row():
                        output_segments = gr.File(label="Final Segments JSON")
                        output_metadata = gr.File(label="Final Metadata JSON")
                        output_reference = gr.File(label="参考音色片段")

        config_inputs = [
            source_url,
            local_video_upload,
            local_video_path,
            moonshot_api_key,
            remember_api_key,
            moonshot_model,
            reference_audio_path,
            reference_last_path,
            reference_url,
            reference_start_seconds,
            reference_duration_seconds,
            whisper_model,
            tts_steps,
            guidance_scale,
            voice_gain_db,
            bgm_gain_db,
            keep_background_music,
            max_source_duration,
            max_segments,
            job_name,
            auto_approve_safe_segments,
            reuse_saved_draft,
            auto_review_passes,
            global_coherence_polish,
        ]

        prepare_button.click(
            prepare_review_job,
            inputs=config_inputs + [review_search, review_filter],
            outputs=[
                source_preview_video,
                source_subtitles_file,
                draft_subtitles_file,
                review_segments_file,
                review_metadata_file,
                draft_summary,
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                job_state,
                review_state,
                review_log,
            ],
        )

        refresh_button.click(
            refresh_review,
            inputs=[review_search, review_filter, selected_segment, review_state, job_state],
            outputs=[
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
            ],
        )
        review_search.submit(
            refresh_review,
            inputs=[review_search, review_filter, selected_segment, review_state, job_state],
            outputs=[
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
            ],
        )
        review_filter.change(
            refresh_review,
            inputs=[review_search, review_filter, selected_segment, review_state, job_state],
            outputs=[
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
            ],
        )
        selected_segment.change(
            refresh_review,
            inputs=[review_search, review_filter, selected_segment, review_state, job_state],
            outputs=[
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
            ],
        )

        apply_button.click(
            apply_selected_segment,
            inputs=[
                selected_segment,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                review_state,
                job_state,
                review_search,
                review_filter,
            ],
            outputs=[
                review_state,
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                review_log,
            ],
        )

        retranslate_button.click(
            retranslate_selected_segment,
            inputs=[
                selected_segment,
                review_state,
                job_state,
                review_search,
                review_filter,
                moonshot_api_key,
                moonshot_model,
            ],
            outputs=[
                review_state,
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                review_log,
            ],
        )

        revert_draft_button.click(
            revert_selected_to_draft,
            inputs=[
                selected_segment,
                review_state,
                job_state,
                review_search,
                review_filter,
            ],
            outputs=[
                review_state,
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                review_log,
            ],
        )

        batch_replace_button.click(
            batch_search_and_replace,
            inputs=[
                batch_search_term,
                batch_replace_term,
                batch_replace_mode,
                review_state,
                job_state,
                review_search,
                review_filter,
            ],
            outputs=[
                review_state,
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                review_log,
            ],
        )

        approve_all_button.click(
            auto_approve_non_blocking_segments,
            inputs=[review_state, job_state, review_search, review_filter],
            outputs=[
                review_state,
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                review_log,
            ],
        )

        llm_fix_blocking_button.click(
            llm_fix_blocking_segments,
            inputs=[
                review_state,
                job_state,
                moonshot_api_key,
                moonshot_model,
                review_search,
                review_filter,
            ],
            outputs=[
                review_state,
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                review_log,
            ],
        )

        llm_polish_button.click(
            llm_polish_all_segments,
            inputs=[
                review_state,
                job_state,
                moonshot_api_key,
                moonshot_model,
                global_coherence_polish,
                review_search,
                review_filter,
            ],
            outputs=[
                review_state,
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                review_log,
            ],
        )

        llm_emotion_button.click(
            llm_assign_emotions,
            inputs=[
                review_state,
                job_state,
                moonshot_api_key,
                moonshot_model,
                review_search,
                review_filter,
            ],
            outputs=[
                review_state,
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                review_log,
            ],
        )

        focus_issue_button.click(
            focus_priority_segment,
            inputs=[review_state, job_state, review_search, review_filter],
            outputs=[
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                review_log,
            ],
        )
        focus_issue_button_final.click(
            focus_priority_segment,
            inputs=[review_state, job_state, review_search, review_filter],
            outputs=[
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                review_log,
            ],
        )

        # --- Interactive select from timeline / comparison cards ---
        _select_outputs = [
            review_summary,
            final_gate,
            review_timeline,
            review_comparison,
            selected_segment,
            source_line,
            draft_line,
            edited_line,
            edited_start_seconds,
            edited_end_seconds,
            edited_approved,
            edited_emotion_cue,
            segment_metrics,
            source_segment_audio,
        ]
        _select_inputs = [review_search, review_filter, review_state, job_state]

        review_timeline.select(
            handle_select_from_html,
            inputs=_select_inputs,
            outputs=_select_outputs,
        )
        review_comparison.select(
            handle_select_from_html,
            inputs=_select_inputs,
            outputs=_select_outputs,
        )
        review_comparison.approve(
            handle_quick_approve,
            inputs=[review_state, job_state, review_search, review_filter],
            outputs=[
                review_state,
                review_summary,
                final_gate,
                review_timeline,
                review_comparison,
                selected_segment,
                source_line,
                draft_line,
                edited_line,
                edited_start_seconds,
                edited_end_seconds,
                edited_approved,
                edited_emotion_cue,
                segment_metrics,
                source_segment_audio,
                review_confirmed,
                review_log,
            ],
        )

        preview_button.click(
            preview_selected_segment,
            inputs=[
                selected_segment,
                review_state,
                job_state,
                source_url,
                local_video_upload,
                local_video_path,
                moonshot_api_key,
                moonshot_model,
                reference_audio_path,
                reference_url,
                reference_start_seconds,
                reference_duration_seconds,
                whisper_model,
                tts_steps,
                guidance_scale,
                voice_gain_db,
                bgm_gain_db,
                keep_background_music,
                max_source_duration,
                max_segments,
                job_name,
            ],
            outputs=[preview_segment_audio, review_log],
        )

        render_button.click(
            render_final_video,
            inputs=[
                review_confirmed,
                review_state,
                job_state,
                source_url,
                local_video_upload,
                local_video_path,
                moonshot_api_key,
                moonshot_model,
                reference_audio_path,
                reference_last_path,
                reference_url,
                reference_start_seconds,
                reference_duration_seconds,
                whisper_model,
                tts_steps,
                guidance_scale,
                voice_gain_db,
                bgm_gain_db,
                keep_background_music,
                max_source_duration,
                max_segments,
                job_name,
                auto_approve_safe_segments,
            ],
            outputs=[
                output_video,
                output_audio,
                output_subtitles,
                output_segments,
                output_metadata,
                output_reference,
                final_summary,
                final_log,
            ],
        )

        moonshot_api_key.change(
            _persist_api_settings,
            inputs=[moonshot_api_key, remember_api_key],
            outputs=[saved_settings],
            queue=False,
            show_progress="hidden",
        )
        remember_api_key.change(
            _persist_api_settings,
            inputs=[moonshot_api_key, remember_api_key],
            outputs=[saved_settings],
            queue=False,
            show_progress="hidden",
        )

        def _on_ref_source_change(source: str):
            return (
                gr.update(visible=(source == "本地上传")),
                gr.update(visible=(source == "YouTube 片段")),
                gr.update(visible=(source == "沿用上次")),
            )

        reference_source.change(
            _on_ref_source_change,
            inputs=[reference_source],
            outputs=[ref_local_group, ref_url_group, ref_last_group],
            queue=False,
            show_progress="hidden",
        )

    demo._codex_launch_theme = theme
    demo._codex_launch_css = css
    return demo


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    demo = build_demo(args.model, args.work_root, args.device)
    launch_with_startup_fallback(
        demo,
        server_name=args.ip,
        server_port=args.port,
        share=args.share,
        root_path=args.root_path,
        ssr_mode=False,
        theme=getattr(demo, "_codex_launch_theme", None),
        css=getattr(demo, "_codex_launch_css", None),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

