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

"""Helpers for launching Gradio robustly on Windows."""

from __future__ import annotations

import asyncio
import logging

import httpx

logger = logging.getLogger(__name__)


def launch_with_startup_fallback(demo, **launch_kwargs):
    """Launch a Gradio demo and tolerate startup-events self-check failures.

    Some Windows environments reset the internal localhost request Gradio makes
    to `/gradio_api/startup-events`. When that happens the server is often
    already listening, but Gradio raises before it can keep the process alive.
    This helper manually runs startup hooks and blocks the process when the
    server is otherwise healthy.
    """

    try:
        return demo.queue().launch(**launch_kwargs)
    except OSError as exc:
        message = str(exc)
        requested_port = launch_kwargs.get("server_port")
        if "Cannot find empty port" not in message or requested_port is None:
            raise

        logger.warning(
            "Requested Gradio port %s is unavailable. Retrying with an auto-selected port.",
            requested_port,
        )
        retry_kwargs = dict(launch_kwargs)
        retry_kwargs["server_port"] = None
        return demo.queue().launch(**retry_kwargs)
    except httpx.HTTPError as exc:
        local_url = getattr(demo, "local_url", None)
        server = getattr(demo, "server", None)
        if not local_url or server is None:
            raise

        logger.warning(
            "Gradio startup self-check failed for %s: %s. "
            "Falling back to manual startup event execution.",
            local_url,
            exc,
        )

        demo.run_startup_events()
        asyncio.run(demo.run_extra_startup_events())
        demo.app.startup_events_triggered = True

        print(
            f"* Gradio startup self-check failed, but the server is running at {local_url}"
        )
        demo.block_thread()
        return demo.server_app, demo.local_url, demo.share_url
