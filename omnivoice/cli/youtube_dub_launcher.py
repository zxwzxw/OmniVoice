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

"""Launcher panel for the YouTube dubbing WebUI."""

from __future__ import annotations

import argparse
import logging
import os

import gradio as gr

from omnivoice.pipeline.youtube_dub import get_best_device, runtime_probe
from omnivoice.utils.gradio_launcher import launch_with_startup_fallback
from omnivoice.utils.service_manager import ServiceManager

SERVICE_NAME = "youtube_dub_ui"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnivoice-youtube-dub-launcher",
        description="Launch a control panel for the YouTube dubbing WebUI.",
    )
    parser.add_argument("--ip", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7864)
    parser.add_argument("--root-path", default=None)
    parser.add_argument("--share", action="store_true", default=False)
    return parser


def build_demo() -> gr.Blocks:
    manager = ServiceManager()
    theme = gr.themes.Soft(
        primary_hue="amber",
        secondary_hue="stone",
        font=["IBM Plex Sans", "Arial", "sans-serif"],
    )

    def environment_summary() -> str:
        probe = runtime_probe()
        return "\n".join(
            [
                "### Environment",
                f"- `ffmpeg`: {probe['ffmpeg']}",
                f"- `yt-dlp`: {probe['yt_dlp']}",
                f"- `demucs`: {probe['demucs']}",
                f"- `MOONSHOT_API_KEY` in env: {'YES' if os.getenv('MOONSHOT_API_KEY') else 'NO'}",
                f"- Suggested device: `{get_best_device()}`",
            ]
        )

    def refresh_status():
        rows = manager.list_services()
        table = [
            [
                item["name"],
                item["pid"],
                item["port"],
                "running" if item["running"] else "stopped",
                "reachable" if item["reachable"] else "unreachable",
                item["url"],
                item["started_at"],
                item["log_path"],
            ]
            for item in rows
        ]
        service = manager.get(SERVICE_NAME)
        service_url = service.url if service else ""
        log_text = manager.tail_log(SERVICE_NAME)
        return table, environment_summary(), service_url, log_text

    def start_service(service_port, model_name, work_root):
        env = os.environ.copy()
        manager.start(
            name=SERVICE_NAME,
            port=int(service_port),
            module="omnivoice.cli.youtube_dub_demo",
            extra_args=[
                "--model",
                model_name,
                "--work-root",
                work_root,
            ],
            env=env,
        )
        return refresh_status()

    def stop_service():
        manager.stop(SERVICE_NAME)
        return refresh_status()

    def stop_all():
        manager.stop_all()
        return refresh_status()

    with gr.Blocks(title="OmniVoice Launcher Panel") as demo:
        gr.Markdown(
            """
# OmniVoice YouTube Dub Launcher

这个面板负责：

- 启动 YouTube 中文配音 WebUI
- 监控服务 PID、端口和访问状态
- 查看最近日志
- 一键关闭全部托管服务
"""
        )

        with gr.Row():
            with gr.Column(scale=1):
                service_port = gr.Number(label="YouTube Dub UI Port", value=7863, precision=0)
                model_name = gr.Textbox(label="OmniVoice Model", value="k2-fsa/OmniVoice")
                work_root = gr.Textbox(
                    label="Work Root",
                    value="local/youtube_dub/jobs",
                )
                start_button = gr.Button("Start YouTube Dub UI", variant="primary")
                stop_button = gr.Button("Stop YouTube Dub UI", variant="secondary")
                stop_all_button = gr.Button("Stop All Services", variant="secondary")
                refresh_button = gr.Button("Refresh Status")
            with gr.Column(scale=1):
                env_markdown = gr.Markdown(environment_summary())
                service_url = gr.Textbox(label="Service URL", interactive=False)

        status_table = gr.Dataframe(
            headers=["name", "pid", "port", "process", "http", "url", "started_at", "log_path"],
            datatype=["str", "number", "number", "str", "str", "str", "str", "str"],
            interactive=False,
            row_count=1,
            col_count=(8, "fixed"),
            label="Managed Services",
        )
        log_output = gr.Textbox(label="Recent Log Tail", lines=20)

        refresh_button.click(
            refresh_status,
            outputs=[status_table, env_markdown, service_url, log_output],
        )
        start_button.click(
            start_service,
            inputs=[service_port, model_name, work_root],
            outputs=[status_table, env_markdown, service_url, log_output],
        )
        stop_button.click(
            stop_service,
            outputs=[status_table, env_markdown, service_url, log_output],
        )
        stop_all_button.click(
            stop_all,
            outputs=[status_table, env_markdown, service_url, log_output],
        )
        demo.load(
            refresh_status,
            outputs=[status_table, env_markdown, service_url, log_output],
        )

    demo._codex_launch_theme = theme
    return demo


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    args = build_parser().parse_args(argv)
    demo = build_demo()
    launch_with_startup_fallback(
        demo,
        server_name=args.ip,
        server_port=args.port,
        share=args.share,
        root_path=args.root_path,
        ssr_mode=False,
        theme=getattr(demo, "_codex_launch_theme", None),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
