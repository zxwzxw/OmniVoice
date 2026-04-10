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

"""Gradio demo for two-speaker dialogue rendering from JSON scripts."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import gradio as gr
import torch
import torchaudio

from omnivoice import OmniVoice
from omnivoice.utils.dialogue import (
    load_dialogue_script,
    render_dialogue_audio,
    turns_to_preview_rows,
)

_SESSION_FILE = ".session.json"
_SESSION_REFS = ".session_refs"


def get_best_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Session persistence helpers
# ---------------------------------------------------------------------------

def _load_session(output_dir: str) -> dict:
    try:
        p = Path(output_dir) / _SESSION_FILE
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_session(output_dir: str, data: dict):
    try:
        p = Path(output_dir) / _SESSION_FILE
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8",
        )
    except Exception:
        pass


def _persist_ref_audio(audio_path: str, output_dir: str, alias: str) -> str:
    """Copy reference audio to a persistent session directory."""
    if not audio_path:
        return ""
    refs = Path(output_dir) / _SESSION_REFS
    refs.mkdir(parents=True, exist_ok=True)
    src = Path(audio_path)
    if not src.exists():
        return ""
    dst = refs / f"{alias}{src.suffix or '.wav'}"
    if src.resolve() == dst.resolve():
        return str(dst)
    try:
        shutil.copy2(src, dst)
    except PermissionError:
        if dst.exists():
            return str(dst)
        return ""
    return str(dst)


def _saved_ref(session: dict, key: str):
    p = session.get(key, "")
    if p and Path(p).exists():
        return p
    return None


def _session_defaults(session: dict | None = None) -> dict:
    defaults = {
        "speaker1_audio": "",
        "speaker2_audio": "",
        "speaker1_ref_text": "",
        "speaker2_ref_text": "",
        "script_source": "clean_dialogue",
        "apply_cues": False,
        "language": "zh",
        "num_step": 32,
        "guidance_scale": 2.0,
        "gap_ms": 160,
        "natural_dialogue": True,
        "max_reply_overlap_ms": 0,
        "preprocess_prompt": True,
        "postprocess_output": True,
        "output_name": "dialogue_mix",
        "preview_start": 1,
        "preview_end": 0,
        "class_temperature": 0.0,
        "stereo_pan": 0.0,
        "room_reverb": 0.0,
    }
    if session:
        defaults.update(session)
    return defaults


def _build_session_payload(
    output_dir: str,
    speaker1_audio,
    speaker2_audio,
    speaker1_ref_text,
    speaker2_ref_text,
    script_source,
    apply_cues,
    language,
    num_step,
    guidance_scale,
    gap_ms,
    natural_dialogue,
    max_reply_overlap_ms,
    preprocess_prompt,
    postprocess_output,
    output_name,
    preview_start,
    preview_end,
    class_temperature,
    stereo_pan,
    room_reverb,
) -> dict:
    session = _session_defaults(
        {
            "speaker1_ref_text": speaker1_ref_text or "",
            "speaker2_ref_text": speaker2_ref_text or "",
            "script_source": script_source,
            "apply_cues": bool(apply_cues),
            "language": language,
            "num_step": int(num_step),
            "guidance_scale": float(guidance_scale),
            "gap_ms": int(gap_ms),
            "natural_dialogue": bool(natural_dialogue),
            "max_reply_overlap_ms": int(max_reply_overlap_ms),
            "preprocess_prompt": bool(preprocess_prompt),
            "postprocess_output": bool(postprocess_output),
            "output_name": output_name,
            "preview_start": int(preview_start),
            "preview_end": int(preview_end),
            "class_temperature": float(class_temperature),
            "stereo_pan": float(stereo_pan),
            "room_reverb": float(room_reverb),
        }
    )
    session["speaker1_audio"] = (
        _persist_ref_audio(speaker1_audio, output_dir, "speaker1_ref")
        if speaker1_audio else ""
    )
    session["speaker2_audio"] = (
        _persist_ref_audio(speaker2_audio, output_dir, "speaker2_ref")
        if speaker2_audio else ""
    )
    return session


def _player_audio_value(audio_path: str):
    waveform, sample_rate = torchaudio.load(audio_path)
    waveform = waveform.detach().cpu().clamp(-1.0, 1.0)
    pcm = (waveform * 32767.0).to(torch.int16)
    if pcm.shape[0] == 1:
        return sample_rate, pcm[0].numpy()
    return sample_rate, pcm.transpose(0, 1).contiguous().numpy()


def _session_value(output_dir: str, key: str, default=None, *, audio: bool = False):
    def reader():
        latest = _session_defaults(_load_session(output_dir))
        if audio:
            return _saved_ref(latest, key)
        return latest.get(key, default)

    return reader


def _normalize_preview_range(total_turns: int, preview_start, preview_end) -> tuple[int, int]:
    if total_turns <= 0:
        return 1, 1

    start = int(preview_start or 1)
    end = int(preview_end or total_turns)

    start = max(1, min(start, total_turns))
    end = max(1, min(end, total_turns))

    if end < start:
        end = start

    return start, end


def _rows_with_selection(turns, preview_start: int, preview_end: int) -> list[list[str]]:
    rows = []
    for row, turn in zip(turns_to_preview_rows(turns), turns):
        selected = "✓" if preview_start <= turn.index <= preview_end else ""
        rows.append([*row, selected])
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnivoice-dialogue-demo",
        description="Launch a Gradio demo for dual-speaker JSON dialogue rendering.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="k2-fsa/OmniVoice",
        help="Model checkpoint path or HuggingFace repo id.",
    )
    parser.add_argument(
        "--device", default=None, help="Device to use. Auto-detected if not specified."
    )
    parser.add_argument("--ip", default="0.0.0.0", help="Server IP (default: 0.0.0.0).")
    parser.add_argument(
        "--port", type=int, default=8002, help="Server port (default: 8002)."
    )
    parser.add_argument(
        "--root-path",
        default=None,
        help="Root path for reverse proxy.",
    )
    parser.add_argument(
        "--share", action="store_true", default=False, help="Create public link."
    )
    parser.add_argument(
        "--output-dir",
        default="local/dialogue_outputs",
        help="Directory to save generated dialogue WAV files.",
    )
    return parser


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

def build_demo(model: OmniVoice, output_dir: str) -> tuple[gr.Blocks, str]:
    session = _session_defaults(_load_session(output_dir))

    css = """
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Space+Mono:wght@400;700&display=swap');

    :root {
        --bg: #090909;
        --panel: #111111;
        --panel-2: #171717;
        --line: rgba(255, 255, 255, 0.14);
        --line-strong: rgba(255, 255, 255, 0.28);
        --text: #f3f3f0;
        --muted: #9a9a94;
        --accent: #ffffff;
        --danger: #f6f6f4;
    }

    .gradio-container {
        max-width: 1240px !important;
        background:
            radial-gradient(circle at top right, rgba(255, 255, 255, 0.06), transparent 22%),
            linear-gradient(180deg, #0a0a0a 0%, #050505 100%) !important;
        color: var(--text) !important;
        font-family: "Space Grotesk", sans-serif !important;
    }

    .nothing-shell {
        border: 1px solid var(--line);
        border-radius: 28px;
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.04), rgba(255, 255, 255, 0.015));
        box-shadow: 0 28px 90px rgba(0, 0, 0, 0.48);
        overflow: hidden;
    }

    .nothing-hero {
        padding: 30px 30px 18px;
        border-bottom: 1px solid var(--line);
        background:
            radial-gradient(circle at top left, rgba(255,255,255,0.08), transparent 26%),
            linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.01));
    }

    .nothing-kicker {
        display: inline-flex;
        gap: 10px;
        align-items: center;
        margin-bottom: 14px;
        color: var(--muted);
        font-family: "Space Mono", monospace;
        font-size: 12px;
        letter-spacing: 0.18em;
        text-transform: uppercase;
    }

    .nothing-kicker::before {
        content: "";
        width: 54px;
        height: 10px;
        display: inline-block;
        border-radius: 999px;
        background:
            repeating-linear-gradient(
                90deg,
                rgba(255,255,255,0.88) 0,
                rgba(255,255,255,0.88) 10px,
                transparent 10px,
                transparent 14px
            );
    }

    .nothing-title {
        margin: 0;
        font-size: clamp(2rem, 4vw, 3.8rem);
        line-height: 0.96;
        letter-spacing: -0.05em;
        color: var(--text);
    }

    .nothing-subtitle {
        margin-top: 14px;
        max-width: 760px;
        color: var(--muted);
        font-size: 15px;
        line-height: 1.65;
    }

    .nothing-card {
        border: 1px solid var(--line);
        border-radius: 22px;
        background: linear-gradient(180deg, rgba(255,255,255,0.03), rgba(255,255,255,0.015));
        padding: 18px;
    }

    .nothing-card h3 {
        margin: 0 0 12px;
        font-size: 14px;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: var(--muted);
        font-family: "Space Mono", monospace;
        font-weight: 700;
    }

    .setting-card {
        gap: 10px;
    }

    .setting-help {
        color: var(--muted) !important;
        font-size: 13px !important;
        line-height: 1.7 !important;
    }

    .setting-help code {
        color: var(--text) !important;
        background: rgba(255,255,255,0.06);
        padding: 2px 6px;
        border-radius: 999px;
    }

    .nothing-meta {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 14px;
        padding: 0 30px 26px;
    }

    .nothing-meta .metric {
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 14px 16px;
        background: rgba(255,255,255,0.02);
    }

    .nothing-meta .metric-label {
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.14em;
        font-size: 11px;
        font-family: "Space Mono", monospace;
    }

    .nothing-meta .metric-value {
        margin-top: 10px;
        font-size: 20px;
        letter-spacing: -0.03em;
    }

    #dialogue-preview dataframe,
    #dialogue-preview table,
    #dialogue-preview th,
    #dialogue-preview td {
        background: transparent !important;
        color: var(--text) !important;
        border-color: var(--line) !important;
    }

    .gr-button-primary {
        background: var(--accent) !important;
        color: #080808 !important;
        border: none !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
    }

    .gr-button-secondary {
        background: transparent !important;
        color: var(--text) !important;
        border: 1px solid var(--line-strong) !important;
        border-radius: 999px !important;
    }

    .gr-box, .gr-form, .gr-group, .gr-accordion {
        background: transparent !important;
        border-color: var(--line) !important;
    }

    textarea, input, select {
        background: rgba(255,255,255,0.03) !important;
        color: var(--text) !important;
        border-color: var(--line) !important;
        font-family: "Space Grotesk", sans-serif !important;
    }

    .gradio-container .prose,
    .gradio-container label,
    .gradio-container .wrap,
    .gradio-container .message {
        color: var(--text) !important;
    }
    """

    header_html = """
    <div class="nothing-shell">
      <div class="nothing-hero">
        <div class="nothing-kicker">双人语音克隆</div>
        <h1 class="nothing-title">JSON 对话渲染</h1>
        <p class="nothing-subtitle">
          上传一个对话脚本 JSON，选择两个参考音色，
          选择使用 <code>expressive_dialogue</code> 或 <code>clean_dialogue</code>，
          即可渲染一段完整的双人对话音频。设置和参考音频会自动保存，下次打开时自动恢复。
        </p>
      </div>
      <div class="nothing-meta">
        <div class="metric">
          <div class="metric-label">输入</div>
          <div class="metric-value">1 JSON + 2 音色</div>
        </div>
        <div class="metric">
          <div class="metric-label">输出</div>
          <div class="metric-value">混合 WAV + 文本</div>
        </div>
        <div class="metric">
          <div class="metric-label">模式</div>
          <div class="metric-value">克隆优先</div>
        </div>
      </div>
    </div>
    """

    # -------------------------------------------------------------------
    # Callbacks
    # -------------------------------------------------------------------

    def preview_dialogue(json_file, script_source, apply_cues, preview_start, preview_end):
        if not json_file:
            return [], "请先上传对话 JSON 文件。", "", preview_start, preview_end

        script = load_dialogue_script(
            json_file,
            preferred_field=script_source,
            apply_expressive_cues=bool(apply_cues),
        )
        preview_start, preview_end = _normalize_preview_range(
            len(script.turns), preview_start, preview_end,
        )
        rows = _rows_with_selection(script.turns, preview_start, preview_end)
        info = (
            f"已加载 `{Path(json_file).name}`，使用 `{script.source_field}`。"
            f"共 {len(script.turns)} 句。"
            f"当前生成范围: 第 {preview_start}-{preview_end} 句。"
        )
        if script.generated_at:
            info += f" 生成时间: {script.generated_at}。"
        return rows, info, script.source_field, preview_start, preview_end

    def persist_preferences(
        speaker1_audio,
        speaker2_audio,
        speaker1_ref_text,
        speaker2_ref_text,
        script_source,
        apply_cues,
        language,
        num_step,
        guidance_scale,
        gap_ms,
        natural_dialogue,
        max_reply_overlap_ms,
        preprocess_prompt,
        postprocess_output,
        output_name,
        preview_start,
        preview_end,
        class_temperature,
        stereo_pan,
        room_reverb,
    ):
        session_data = _build_session_payload(
            output_dir=output_dir,
            speaker1_audio=speaker1_audio,
            speaker2_audio=speaker2_audio,
            speaker1_ref_text=speaker1_ref_text,
            speaker2_ref_text=speaker2_ref_text,
            script_source=script_source,
            apply_cues=apply_cues,
            language=language,
            num_step=num_step,
            guidance_scale=guidance_scale,
            gap_ms=gap_ms,
            natural_dialogue=natural_dialogue,
            max_reply_overlap_ms=max_reply_overlap_ms,
            preprocess_prompt=preprocess_prompt,
            postprocess_output=postprocess_output,
            output_name=output_name,
            preview_start=preview_start,
            preview_end=preview_end,
            class_temperature=class_temperature,
            stereo_pan=stereo_pan,
            room_reverb=room_reverb,
        )
        _save_session(output_dir, session_data)
        return session_data

    def generate_dialogue(
        json_file,
        speaker1_audio,
        speaker2_audio,
        speaker1_ref_text,
        speaker2_ref_text,
        script_source,
        apply_cues,
        language,
        num_step,
        guidance_scale,
        gap_ms,
        natural_dialogue,
        max_reply_overlap_ms,
        preprocess_prompt,
        postprocess_output,
        output_name,
        preview_start,
        preview_end,
        class_temperature,
        stereo_pan,
        room_reverb,
        progress=gr.Progress(track_tqdm=False),
    ):
        if not json_file:
            raise gr.Error("请上传 JSON 文件。")
        if not speaker1_audio or not speaker2_audio:
            raise gr.Error("请提供说话人 1 和说话人 2 的参考音频。")

        script = load_dialogue_script(
            json_file,
            preferred_field=script_source,
            apply_expressive_cues=bool(apply_cues),
        )
        total_turns = len(script.turns)
        preview_start, preview_end = _normalize_preview_range(
            total_turns, preview_start, preview_end,
        )
        selected_turns = script.turns[preview_start - 1 : preview_end]
        if not selected_turns:
            raise gr.Error("当前选择范围为空，请调整起始句和结束句。")
        progress(0.0, desc="解析对话脚本，准备声音提示...")

        result = render_dialogue_audio(
            model=model,
            turns=selected_turns,
            speaker1_audio=speaker1_audio,
            speaker2_audio=speaker2_audio,
            speaker1_ref_text=speaker1_ref_text,
            speaker2_ref_text=speaker2_ref_text,
            language=None if language == "Auto" else language,
            num_step=int(num_step),
            guidance_scale=float(guidance_scale),
            gap_ms=int(gap_ms),
            natural_dialogue=bool(natural_dialogue),
            max_reply_overlap_ms=int(max_reply_overlap_ms),
            preprocess_prompt=bool(preprocess_prompt),
            postprocess_output=bool(postprocess_output),
            output_name=output_name,
            output_dir=output_dir,
            class_temperature=float(class_temperature),
            stereo_pan=float(stereo_pan),
            room_reverb_wet=float(room_reverb),
            progress_callback=lambda value, desc: progress(value, desc=desc),
        )

        persist_preferences(
            speaker1_audio=speaker1_audio,
            speaker2_audio=speaker2_audio,
            speaker1_ref_text=speaker1_ref_text,
            speaker2_ref_text=speaker2_ref_text,
            script_source=script_source,
            apply_cues=apply_cues,
            language=language,
            num_step=num_step,
            guidance_scale=guidance_scale,
            gap_ms=gap_ms,
            natural_dialogue=natural_dialogue,
            max_reply_overlap_ms=max_reply_overlap_ms,
            preprocess_prompt=preprocess_prompt,
            postprocess_output=postprocess_output,
            output_name=output_name,
            preview_start=preview_start,
            preview_end=preview_end,
            class_temperature=class_temperature,
            stereo_pan=stereo_pan,
            room_reverb=room_reverb,
        )

        status = (
            f"完成。从 `{script.source_field}` 渲染了第 {preview_start}-{preview_end} 句，"
            f"共 {result.line_count}/{total_turns} 句。"
            f"总时长: {result.duration_seconds:.2f}s。"
            f"自然对话模式: {'开' if natural_dialogue else '关'}。\n"
            f"WAV: {result.output_path}\n"
            f"文本: {result.transcript_path}"
        )
        return _player_audio_value(result.output_path), result.output_path, result.transcript_path, status

    # -------------------------------------------------------------------
    # Layout
    # -------------------------------------------------------------------

    with gr.Blocks(title="OmniVoice 双人对话渲染") as demo:
        saved_preferences = gr.State(session)
        gr.HTML(header_html)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 对话脚本")
                json_file = gr.File(
                    label="对话 JSON",
                    file_types=[".json"],
                    type="filepath",
                )
                script_source = gr.Radio(
                    choices=[
                        ("平稳版（clean_dialogue）", "clean_dialogue"),
                        ("情绪版（expressive_dialogue）", "expressive_dialogue"),
                    ],
                    value=_session_value(output_dir, "script_source", "clean_dialogue"),
                    label="脚本来源",
                    info="默认优先使用更稳的 clean_dialogue；需要更强情绪时再切到 expressive_dialogue。",
                    interactive=True,
                )
                apply_cues = gr.Checkbox(
                    value=_session_value(output_dir, "apply_cues", False),
                    label="映射表情标注",
                    info="默认关闭，避免语气过猛；只有需要时再启用。",
                    interactive=True,
                )
                preview_btn = gr.Button("预览脚本", variant="secondary")
                preview_status = gr.Textbox(
                    label="脚本状态",
                    lines=3,
                    interactive=False,
                )
                selected_field = gr.Textbox(
                    label="解析字段",
                    interactive=False,
                )

            with gr.Column(scale=1):
                gr.Markdown("### 说话人参考")
                speaker1_audio = gr.Audio(
                    label="说话人 1 参考音频",
                    type="filepath",
                    value=_session_value(output_dir, "speaker1_audio", None, audio=True),
                    interactive=True,
                )
                speaker1_ref_text = gr.Textbox(
                    label="说话人 1 参考文本（可选）",
                    lines=2,
                    placeholder="留空则自动转录。",
                    value=_session_value(output_dir, "speaker1_ref_text", ""),
                    interactive=True,
                )
                speaker2_audio = gr.Audio(
                    label="说话人 2 参考音频",
                    type="filepath",
                    value=_session_value(output_dir, "speaker2_audio", None, audio=True),
                    interactive=True,
                )
                speaker2_ref_text = gr.Textbox(
                    label="说话人 2 参考文本（可选）",
                    lines=2,
                    placeholder="留空则自动转录。",
                    value=_session_value(output_dir, "speaker2_ref_text", ""),
                    interactive=True,
                )

        preview_table = gr.Dataframe(
            headers=["#", "说话人", "情感标注", "风格指令", "合成文本", "本次生成"],
            datatype=["str", "str", "str", "str", "str", "str"],
            interactive=False,
            wrap=True,
            row_count=6,
            column_count=(6, "fixed"),
            elem_id="dialogue-preview",
            label="对话解析预览",
        )

        with gr.Row():
            preview_start = gr.Number(
                label="起始句",
                value=_session_value(output_dir, "preview_start", 1),
                precision=0,
                interactive=True,
                info="按预览行号选择起点。",
            )
            preview_end = gr.Number(
                label="结束句",
                value=_session_value(output_dir, "preview_end", 0),
                precision=0,
                interactive=True,
                info="填 0 表示到最后一句；先测前几句时只改这个。",
            )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 渲染设置")
                language = gr.Dropdown(
                    label="语言",
                    choices=[
                        ("自动", "Auto"),
                        ("中文", "zh"),
                        ("英文", "en"),
                        ("日文", "ja"),
                    ],
                    value=_session_value(output_dir, "language", "zh"),
                    info="设置所有句子的目标语言。",
                    interactive=True,
                )
                output_name = gr.Textbox(
                    label="输出文件名",
                    value=_session_value(output_dir, "output_name", "dialogue_mix"),
                    interactive=True,
                )
                num_step = gr.Slider(
                    4, 64,
                    value=_session_value(output_dir, "num_step", 32),
                    step=1,
                    label="推理步数",
                    interactive=True,
                )
                guidance_scale = gr.Slider(
                    0.0, 4.0,
                    value=_session_value(output_dir, "guidance_scale", 2.0),
                    step=0.1,
                    label="引导强度",
                    interactive=True,
                )
                gr.Markdown("### 关键开关")

                with gr.Group(elem_classes=["nothing-card", "setting-card"]):
                    natural_dialogue = gr.Checkbox(
                        value=_session_value(output_dir, "natural_dialogue", True),
                        label="自然对话模式（建议开启）",
                        interactive=True,
                    )
                    gr.Markdown(
                        "作用：让句子更像真实对话，会自动分句、动态停顿，并允许极短回应更自然地接入。\n\n"
                        "可调参数：`基础句间间隔`、`轻微重叠`。",
                        elem_classes=["setting-help"],
                    )
                    gap_ms = gr.Slider(
                        0, 600,
                        value=_session_value(output_dir, "gap_ms", 160),
                        step=20,
                        label="基础句间间隔 (ms)",
                        info="整体对话节奏。数值越大，句子之间越松。",
                        interactive=True,
                    )
                    max_reply_overlap_ms = gr.Slider(
                        0, 60,
                        value=_session_value(output_dir, "max_reply_overlap_ms", 0),
                        step=5,
                        label="轻微重叠 (ms)",
                        info="只建议给很短的“嗯/好”一类回应用。想稳一点就保持 0。",
                        interactive=True,
                    )

                with gr.Group(elem_classes=["nothing-card", "setting-card"]):
                    preprocess_prompt = gr.Checkbox(
                        value=_session_value(output_dir, "preprocess_prompt", True),
                        label="预处理参考音频（建议开启）",
                        interactive=True,
                    )
                    gr.Markdown(
                        "作用：在提取音色前先清理参考音频，尽量减少空白、杂音、环境声对克隆结果的干扰。\n\n"
                        "可调参数：当前没有单独参数，只有开/关。",
                        elem_classes=["setting-help"],
                    )

                with gr.Group(elem_classes=["nothing-card", "setting-card"]):
                    postprocess_output = gr.Checkbox(
                        value=_session_value(output_dir, "postprocess_output", True),
                        label="后处理输出音频（建议开启）",
                        interactive=True,
                    )
                    gr.Markdown(
                        "作用：对每句合成结果做收尾处理，减少多余静音和突兀边缘，让最终混音更干净。\n\n"
                        "可调参数：当前没有单独参数，只有开/关。",
                        elem_classes=["setting-help"],
                    )

                with gr.Accordion("进阶声音参数", open=False):
                    class_temperature = gr.Slider(
                        0.0, 1.0,
                        value=_session_value(output_dir, "class_temperature", 0.0),
                        step=0.05,
                        label="采样温度",
                        info="微小正值增加细微音色变化；0 = 完全确定性。",
                        interactive=True,
                    )
                    stereo_pan = gr.Slider(
                        0.0, 0.5,
                        value=_session_value(output_dir, "stereo_pan", 0.0),
                        step=0.05,
                        label="立体声分离",
                        info="说话人空间分离。0 = 单声道，0.3 = 自然立体声。",
                        interactive=True,
                    )
                    room_reverb = gr.Slider(
                        0.0, 0.20,
                        value=_session_value(output_dir, "room_reverb", 0.0),
                        step=0.02,
                        label="房间混响",
                        info="共享房间混响强度。0 = 完全干声。",
                        interactive=True,
                    )
                generate_btn = gr.Button(
                    "生成对话音频",
                    variant="primary",
                )

            with gr.Column(scale=1):
                gr.Markdown("### 输出结果")
                final_audio = gr.Audio(
                    label="最终混合音频",
                    type="numpy",
                    format="wav",
                )
                final_wav = gr.File(label="WAV 下载")
                transcript_file = gr.File(label="文本下载")
                render_status = gr.Textbox(
                    label="渲染状态",
                    lines=6,
                    interactive=False,
                )

        # ---------------------------------------------------------------
        # Event wiring
        # ---------------------------------------------------------------

        preview_btn.click(
            preview_dialogue,
            inputs=[json_file, script_source, apply_cues, preview_start, preview_end],
            outputs=[preview_table, preview_status, selected_field, preview_start, preview_end],
        )

        persistence_inputs = [
            speaker1_audio,
            speaker2_audio,
            speaker1_ref_text,
            speaker2_ref_text,
            script_source,
            apply_cues,
            language,
            num_step,
            guidance_scale,
            gap_ms,
            natural_dialogue,
            max_reply_overlap_ms,
            preprocess_prompt,
            postprocess_output,
            output_name,
            preview_start,
            preview_end,
            class_temperature,
            stereo_pan,
            room_reverb,
        ]

        for component in persistence_inputs:
            component.change(
                persist_preferences,
                inputs=persistence_inputs,
                outputs=[saved_preferences],
                queue=False,
                show_progress="hidden",
            )

        preview_start.change(
            preview_dialogue,
            inputs=[json_file, script_source, apply_cues, preview_start, preview_end],
            outputs=[preview_table, preview_status, selected_field, preview_start, preview_end],
            queue=False,
            show_progress="hidden",
        )

        preview_end.change(
            preview_dialogue,
            inputs=[json_file, script_source, apply_cues, preview_start, preview_end],
            outputs=[preview_table, preview_status, selected_field, preview_start, preview_end],
            queue=False,
            show_progress="hidden",
        )

        generate_btn.click(
            generate_dialogue,
            inputs=[
                json_file,
                speaker1_audio,
                speaker2_audio,
                speaker1_ref_text,
                speaker2_ref_text,
                script_source,
                apply_cues,
                language,
                num_step,
                guidance_scale,
                gap_ms,
                natural_dialogue,
                max_reply_overlap_ms,
                preprocess_prompt,
                postprocess_output,
                output_name,
                preview_start,
                preview_end,
                class_temperature,
                stereo_pan,
                room_reverb,
            ],
            outputs=[final_audio, final_wav, transcript_file, render_status],
        )

    return demo, css


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    device = args.device or get_best_device()
    logging.info("Loading model from %s on %s ...", args.model, device)
    model = OmniVoice.from_pretrained(
        args.model,
        device_map=device,
        dtype=torch.float16,
        load_asr=False,
    )
    logging.info("Model loaded.")

    demo, css = build_demo(model, args.output_dir)
    demo.queue().launch(
        server_name=args.ip,
        server_port=args.port,
        share=args.share,
        root_path=args.root_path,
        css=css,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
