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

"""Small process manager used by the launcher panel."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from typing import Optional
from urllib.request import urlopen


DEFAULT_SERVICE_ROOT = Path("local/youtube_dub/services")


def _utc_now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


@dataclass
class ManagedService:
    name: str
    pid: int
    port: int
    url: str
    log_path: str
    started_at: str
    command: list[str]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "pid": self.pid,
            "port": self.port,
            "url": self.url,
            "log_path": self.log_path,
            "started_at": self.started_at,
            "command": self.command,
        }


class ServiceManager:
    def __init__(self, root: str | Path = DEFAULT_SERVICE_ROOT):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.root / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "services.json"

    def _load_state(self) -> dict[str, dict]:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _save_state(self, state: dict[str, dict]):
        self.state_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _is_pid_running(self, pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            result = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}"],
                capture_output=True,
                text=True,
                check=False,
            )
        except FileNotFoundError:
            return False
        return str(pid) in result.stdout

    def _probe_http(self, url: str) -> bool:
        try:
            with urlopen(url, timeout=2) as response:
                return 200 <= response.status < 500
        except Exception:
            return False

    def start(
        self,
        *,
        name: str,
        port: int,
        module: str,
        extra_args: list[str] | None = None,
        env: Optional[dict[str, str]] = None,
        cwd: str | Path | None = None,
    ) -> ManagedService:
        existing = self.get(name)
        if existing and self._is_pid_running(existing.pid):
            return existing

        command = [
            sys.executable,
            "-m",
            module,
            "--port",
            str(port),
        ]
        if extra_args:
            command.extend(extra_args)

        log_path = self.logs_dir / f"{name}.log"
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        with log_path.open("a", encoding="utf-8") as log_file:
            process = subprocess.Popen(
                command,
                cwd=str(cwd) if cwd else None,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )

        service = ManagedService(
            name=name,
            pid=process.pid,
            port=port,
            url=f"http://127.0.0.1:{port}",
            log_path=str(log_path),
            started_at=_utc_now(),
            command=command,
        )
        state = self._load_state()
        state[name] = service.to_dict()
        self._save_state(state)
        return service

    def stop(self, name: str) -> bool:
        service = self.get(name)
        if not service:
            return False
        if self._is_pid_running(service.pid):
            subprocess.run(
                ["taskkill", "/PID", str(service.pid), "/T", "/F"],
                capture_output=True,
                text=True,
                check=False,
            )
        state = self._load_state()
        state.pop(name, None)
        self._save_state(state)
        return True

    def stop_all(self) -> int:
        names = [item["name"] for item in self.list_services()]
        for name in names:
            self.stop(name)
        return len(names)

    def get(self, name: str) -> ManagedService | None:
        state = self._load_state()
        payload = state.get(name)
        if not payload:
            return None
        return ManagedService(**payload)

    def list_services(self) -> list[dict]:
        state = self._load_state()
        rows = []
        for payload in state.values():
            pid = int(payload["pid"])
            url = payload["url"]
            rows.append(
                {
                    **payload,
                    "running": self._is_pid_running(pid),
                    "reachable": self._probe_http(url),
                }
            )
        return sorted(rows, key=lambda item: item["name"])

    def tail_log(self, name: str, lines: int = 60) -> str:
        service = self.get(name)
        if not service:
            return ""
        log_path = Path(service.log_path)
        if not log_path.exists():
            return ""
        content = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        return "\n".join(content[-lines:])
