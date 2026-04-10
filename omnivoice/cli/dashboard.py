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

"""OmniVoice monitoring dashboard.

Reads server definitions from .claude/launch.json and provides a Gradio UI
to start, stop, and inspect all dev servers from one place.

Usage:
    python -m omnivoice.cli.dashboard          # default port 7865
    python -m omnivoice.cli.dashboard --port 7865
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

import gradio as gr

# NOTE: We intentionally do NOT import from the `omnivoice` package here.
# omnivoice/__init__.py eagerly loads the full PyTorch / ML stack, which
# would make the lightweight dashboard take 15-20 s to start.  Instead we
# inline the only helper we need (launch_with_startup_fallback).


def _launch(demo: gr.Blocks, *, server_name: str, server_port: int, **kwargs) -> None:
    """Thin wrapper around demo.queue().launch() with port-retry logic."""
    import asyncio
    import httpx as _httpx

    launch_kwargs = dict(server_name=server_name, server_port=server_port, **kwargs)
    try:
        demo.queue().launch(**launch_kwargs)
        return
    except OSError as exc:
        if "Cannot find empty port" not in str(exc) or server_port is None:
            raise
        launch_kwargs["server_port"] = None
        demo.queue().launch(**launch_kwargs)
        return
    except _httpx.HTTPError:
        local_url = getattr(demo, "local_url", None)
        if not local_url or getattr(demo, "server", None) is None:
            raise
        demo.run_startup_events()
        asyncio.run(demo.run_extra_startup_events())
        demo.app.startup_events_triggered = True
        print(f"Running at {local_url}")
        demo.block_thread()

logger = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _main_project_root() -> Path:
    """Return the main git worktree root.

    When running inside a linked worktree, .git is a file like:
      gitdir: ../../.git/worktrees/angry-euclid
    We follow that pointer two levels up to reach the main .git directory,
    then return its parent (the main worktree checkout).
    """
    git_entry = _PROJECT_ROOT / ".git"
    if git_entry.is_file():
        content = git_entry.read_text(encoding="utf-8").strip()
        if content.startswith("gitdir:"):
            gitdir = Path(content[len("gitdir:"):].strip())
            if not gitdir.is_absolute():
                gitdir = (_PROJECT_ROOT / gitdir).resolve()
            # gitdir → …/.git/worktrees/<name>  → parents[1] == …/.git
            return gitdir.parents[1].parent
    return _PROJECT_ROOT


_MAIN_ROOT = _main_project_root()
_LAUNCH_JSON = _PROJECT_ROOT / ".claude" / "launch.json"
_STATE_DIR = _MAIN_ROOT / "local" / "dashboard"
_LOGS_DIR = _STATE_DIR / "logs"
_STATE_FILE = _STATE_DIR / "state.json"


# ── Launch config ─────────────────────────────────────────────────────────────

def _load_launch_configs() -> list[dict]:
    if not _LAUNCH_JSON.exists():
        return []
    try:
        data = json.loads(_LAUNCH_JSON.read_text(encoding="utf-8"))
        return [c for c in data.get("configurations", []) if c.get("name") and c.get("port")]
    except Exception as exc:
        logger.warning("Could not load %s: %s", _LAUNCH_JSON, exc)
        return []


def _build_command(config: dict) -> list[str]:
    exe = config.get("runtimeExecutable", "python")
    if exe in ("python", "python3"):
        exe = sys.executable
    return [exe] + list(config.get("runtimeArgs", []))


# ── State persistence ─────────────────────────────────────────────────────────

def _load_state() -> dict:
    if not _STATE_FILE.exists():
        return {}
    try:
        return json.loads(_STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_state(state: dict) -> None:
    _STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _STATE_FILE.write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ── Process helpers ───────────────────────────────────────────────────────────

def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        if platform.system() == "Windows":
            result = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}"],
                capture_output=True, text=True, check=False,
            )
            return str(pid) in result.stdout
        else:
            os.kill(pid, 0)
            return True
    except (ProcessLookupError, PermissionError, FileNotFoundError):
        return False


def _http_ok(port: int) -> bool:
    try:
        with urlopen(f"http://127.0.0.1:{port}", timeout=1) as r:
            return 200 <= r.status < 500
    except Exception:
        return False


def _port_in_use(port: int) -> bool:
    """Return True if something is listening on the port (any process)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


# ── Server lifecycle ──────────────────────────────────────────────────────────

def server_start(config: dict) -> str:
    name = config["name"]
    port = int(config["port"])
    state = _load_state()

    entry = state.get(name)
    if entry and _is_pid_alive(entry["pid"]):
        return f"{name} 已在运行 (PID {entry['pid']})"
    if _port_in_use(port):
        return f"{name} 端口 {port} 已被其他程序占用，无法启动"

    _LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = _LOGS_DIR / f"{name}.log"
    command = _build_command(config)

    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    if platform.system() == "Windows":
        flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n\n=== Started {datetime.now(datetime.UTC).isoformat()} ===\n")
        proc = subprocess.Popen(
            command,
            cwd=str(_MAIN_ROOT),
            stdout=lf,
            stderr=subprocess.STDOUT,
            creationflags=flags,
        )

    state[name] = {
        "name": name,
        "pid": proc.pid,
        "port": port,
        "started_at": datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "command": command,
        "log_path": str(log_path),
    }
    _save_state(state)
    return f"启动 {name} — PID {proc.pid}，等待就绪…"


def server_stop(name: str) -> str:
    state = _load_state()
    entry = state.get(name)
    if not entry:
        return f"{name} 未在运行"
    pid = entry.get("pid", 0)
    if _is_pid_alive(pid):
        if platform.system() == "Windows":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True, check=False,
            )
        else:
            os.kill(pid, 15)  # SIGTERM
    state.pop(name, None)
    _save_state(state)
    return f"已停止 {name} (PID {pid})"


def stop_all_servers(configs: list[dict]) -> str:
    msgs = [server_stop(c["name"]) for c in configs]
    return "\n".join(msgs) or "没有运行中的服务"


def _get_status(config: dict) -> dict:
    name = config["name"]
    port = int(config["port"])
    state = _load_state()
    entry = state.get(name)

    # Tracked by dashboard and PID is alive
    if entry and _is_pid_alive(entry["pid"]):
        return {
            "running": True,
            "external": False,
            "reachable": _http_ok(port),
            "pid": entry["pid"],
            "started_at": entry.get("started_at", ""),
            "url": f"http://localhost:{port}",
        }

    # Not tracked, but port is occupied — started by another tool
    if _port_in_use(port):
        return {
            "running": True,
            "external": True,
            "reachable": _http_ok(port),
            "pid": None,
            "started_at": "",
            "url": f"http://localhost:{port}",
        }

    return {"running": False, "external": False, "reachable": False, "pid": None, "started_at": "", "url": ""}


def tail_log(name: str, lines: int = 100) -> str:
    state = _load_state()
    entry = state.get(name)
    log_path = Path(entry["log_path"]) if entry else (_LOGS_DIR / f"{name}.log")
    if not log_path.exists():
        return f"（{name} 暂无日志）"
    text = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    return "\n".join(text[-lines:])


# ── Status card HTML ──────────────────────────────────────────────────────────

def _card_html(config: dict, status: dict) -> str:
    name = config["name"]
    port = config["port"]
    running = status["running"]
    external = status.get("external", False)
    reachable = status["reachable"]
    pid = status["pid"]
    url = status["url"]
    started_at = status["started_at"]

    if running and external and reachable:
        dot_color = "#818cf8"
        status_text = "外部运行中 · 可访问"
        badge_bg = "rgba(129,140,248,0.15)"
        badge_color = "#a5b4fc"
    elif running and external:
        dot_color = "#818cf8"
        status_text = "外部运行中 · 端口占用"
        badge_bg = "rgba(129,140,248,0.15)"
        badge_color = "#a5b4fc"
    elif running and reachable:
        dot_color = "#22c55e"
        status_text = "运行中 · 可访问"
        badge_bg = "rgba(34,197,94,0.15)"
        badge_color = "#86efac"
    elif running:
        dot_color = "#f59e0b"
        status_text = "启动中…"
        badge_bg = "rgba(245,158,11,0.15)"
        badge_color = "#fcd34d"
    else:
        dot_color = "#475569"
        status_text = "已停止"
        badge_bg = "rgba(71,85,105,0.15)"
        badge_color = "#94a3b8"

    static_url = f"http://localhost:{port}"
    if running and reachable:
        url_row = (
            f'<a href="{static_url}" target="_blank" '
            f'style="color:#38bdf8;font-size:12px;text-decoration:none;font-weight:500;">'
            f'🔗 {static_url}</a>'
        )
    elif running:
        url_row = (
            f'<span style="color:#64748b;font-size:12px;">🔗 {static_url}</span>'
        )
    else:
        url_row = (
            f'<span style="color:#334155;font-size:12px;">🔗 {static_url}</span>'
        )
    pid_row = (
        f'<div style="color:#64748b;font-size:11px;margin-top:3px;">PID {pid}</div>'
        if pid else ""
    )
    started_row = (
        f'<div style="color:#475569;font-size:11px;">启动于 {started_at[:19].replace("T"," ")}</div>'
        if started_at else ""
    )

    return f"""
<div style="
  padding:14px 16px;
  border-radius:16px;
  background:rgba(15,23,42,0.94);
  border:1px solid rgba(148,163,184,0.12);
  box-shadow:0 8px 24px rgba(0,0,0,0.28);
  height:100%;
  box-sizing:border-box;
">
  <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
    <span style="
      width:9px;height:9px;border-radius:50%;
      background:{dot_color};
      display:inline-block;flex-shrink:0;
      box-shadow:0 0 6px {dot_color};
    "></span>
    <strong style="color:#f1f5f9;font-size:15px;">{name}</strong>
    <code style="
      margin-left:auto;
      padding:2px 8px;border-radius:999px;
      background:{badge_bg};color:{badge_color};
      font-size:11px;font-weight:600;
    ">:{port}</code>
  </div>
  <div style="color:#94a3b8;font-size:12px;margin-bottom:8px;">{status_text}</div>
  <div style="display:flex;flex-direction:column;gap:3px;">
    {url_row}{pid_row}{started_row}
  </div>
</div>"""


# ── Gradio UI ─────────────────────────────────────────────────────────────────

_CSS = """
body, .gradio-container {
  background: #030712 !important;
  color: #f1f5f9 !important;
}
.dash-hero {
  padding: 22px 28px 8px;
  border-bottom: 1px solid rgba(148,163,184,0.1);
  margin-bottom: 18px;
}
.dash-hero h1 { margin: 0; font-size: 28px; color: #f1f5f9; font-weight: 800; letter-spacing: -0.02em; }
.dash-hero p  { margin: 6px 0 0; color: #64748b; font-size: 13px; }
.dash-hero code { background: rgba(148,163,184,0.1); padding: 1px 6px; border-radius: 6px; color: #94a3b8; }
.server-col { min-width: 0; }
.action-row button { min-height: 36px !important; font-size: 13px !important; }
footer { display: none !important; }
"""


def build_demo(configs: list[dict]) -> gr.Blocks:
    theme = gr.themes.Base(
        primary_hue="green",
        secondary_hue="slate",
        font=["IBM Plex Sans", "ui-sans-serif", "sans-serif"],
        font_mono=["IBM Plex Mono", "Consolas", "monospace"],
    ).set(
        body_background_fill="#030712",
        body_background_fill_dark="#030712",
        body_text_color="#f1f5f9",
        body_text_color_dark="#f1f5f9",
        background_fill_primary="#030712",
        background_fill_secondary="#0b1120",
        block_background_fill="#0f172a",
        block_background_fill_dark="#0f172a",
        block_border_color="#1e293b",
        block_border_color_dark="#1e293b",
        input_background_fill="#0b1325",
        input_background_fill_dark="#0b1325",
        input_border_color="#334155",
        button_primary_background_fill="#22c55e",
        button_primary_background_fill_hover="#4ade80",
        button_primary_text_color="#052e16",
        button_secondary_background_fill="#1e293b",
        button_secondary_background_fill_hover="#334155",
        button_secondary_text_color="#f1f5f9",
    )

    with gr.Blocks(title="OmniVoice Dashboard") as demo:

        gr.HTML("""
<div class="dash-hero">
  <h1>OmniVoice Dashboard</h1>
  <p>监控和管理所有开发服务器 &nbsp;·&nbsp; 配置来自 <code>.claude/launch.json</code></p>
</div>""")

        # ── Server cards (one column per server) ─────────────────────────────
        card_outputs: list[gr.HTML] = []
        start_btns: list[gr.Button] = []
        stop_btns: list[gr.Button] = []

        with gr.Row(equal_height=True):
            for cfg in configs:
                with gr.Column(elem_classes=["server-col"]):
                    init_status = _get_status(cfg)
                    card = gr.HTML(value=_card_html(cfg, init_status))
                    card_outputs.append(card)
                    with gr.Row(elem_classes=["action-row"]):
                        sb = gr.Button("▶ 启动", variant="primary", size="sm")
                        xb = gr.Button("⏹ 停止", variant="secondary", size="sm")
                    start_btns.append(sb)
                    stop_btns.append(xb)

        # ── Global toolbar ────────────────────────────────────────────────────
        with gr.Row(elem_classes=["action-row"]):
            refresh_btn = gr.Button("🔄 全部刷新状态", variant="secondary")
            stop_all_btn = gr.Button("⛔ 停止全部服务", variant="secondary")

        action_log = gr.Textbox(
            label="操作日志",
            lines=2,
            max_lines=3,
            interactive=False,
        )

        # ── Log viewer ────────────────────────────────────────────────────────
        with gr.Row():
            log_select = gr.Dropdown(
                label="查看服务日志",
                choices=[c["name"] for c in configs],
                value=configs[0]["name"] if configs else None,
                scale=4,
            )
            log_refresh_btn = gr.Button("刷新日志", variant="secondary", size="sm", scale=1)

        log_box = gr.Textbox(
            label="日志输出（最近 100 行）",
            lines=20,
            max_lines=24,
            interactive=False,
        )

        # ── Event wiring ──────────────────────────────────────────────────────

        def refresh_cards() -> list[str]:
            return [_card_html(cfg, _get_status(cfg)) for cfg in configs]

        def make_start_fn(cfg):
            def fn():
                msg = server_start(cfg)
                time.sleep(1.5)  # brief pause for server to bind port
                return [*refresh_cards(), msg]
            return fn

        def make_stop_fn(cfg):
            def fn():
                msg = server_stop(cfg["name"])
                return [*refresh_cards(), msg]
            return fn

        def stop_all_fn():
            msg = stop_all_servers(configs)
            return [*refresh_cards(), msg]

        def view_log(name: str) -> str:
            return tail_log(name)

        all_card_outputs = card_outputs  # alias for clarity

        for cfg, sb, xb in zip(configs, start_btns, stop_btns):
            sb.click(make_start_fn(cfg), outputs=[*all_card_outputs, action_log])
            xb.click(make_stop_fn(cfg), outputs=[*all_card_outputs, action_log])

        refresh_btn.click(refresh_cards, outputs=all_card_outputs)
        stop_all_btn.click(stop_all_fn, outputs=[*all_card_outputs, action_log])

        log_select.change(view_log, inputs=[log_select], outputs=[log_box])
        log_refresh_btn.click(view_log, inputs=[log_select], outputs=[log_box])

        # Auto-refresh cards every 5 seconds
        try:
            timer = gr.Timer(value=5)
            timer.tick(refresh_cards, outputs=all_card_outputs)
        except Exception:
            pass  # Gradio version without Timer

        # Initial load
        demo.load(refresh_cards, outputs=all_card_outputs)
        if configs:
            demo.load(
                lambda: tail_log(configs[0]["name"]),
                outputs=[log_box],
            )

    demo._dash_theme = theme
    return demo


# ── Entry point ───────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnivoice-dashboard",
        description="OmniVoice monitoring dashboard — start, stop, and inspect all dev servers.",
    )
    parser.add_argument("--ip", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument("--root-path", default=None)
    parser.add_argument("--share", action="store_true", default=False)
    return parser


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    args = build_parser().parse_args(argv)

    configs = _load_launch_configs()
    # Exclude the dashboard itself to avoid recursive self-management
    configs = [c for c in configs if int(c.get("port", 0)) != args.port]

    if not configs:
        print(f"No server configurations found in {_LAUNCH_JSON}.")
        print("Create .claude/launch.json first (see README).")
        return 1

    demo = build_demo(configs)
    _launch(
        demo,
        server_name=args.ip,
        server_port=args.port,
        share=args.share,
        root_path=args.root_path,
        ssr_mode=False,
        theme=getattr(demo, "_dash_theme", None),
        css=_CSS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
