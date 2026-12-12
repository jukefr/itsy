"""Harbor adapter for the itsy coding agent on Terminal-Bench 2.1.

Uploads a static Linux `itsy` binary into each task container and runs it
non-interactively against a local Ollama server (default: `mimo-v2.6:latest`
with a 32k context window).

When `ITSY_BASE_URL` targets localhost/127.0.0.1, this adapter automatically
opens a short-lived local TCP relay so rootless Podman (and Docker) containers
can reach `127.0.0.1:11434` via `host.containers.internal` without changing
any host systemd configuration.

Quick usage (fast 5-task x 2-attempt sequential tier, <15 min):

    ./.agents/skills/terminal-bench-2-1/run_fast_bench.sh
"""

from __future__ import annotations

import os
import shlex
import socket
import threading
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

_BRIDGE_LOCK = threading.Lock()
_BRIDGES: dict[tuple[str, int], int] = {}


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            chunk = src.recv(65536)
            if not chunk:
                break
            dst.sendall(chunk)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _handle_conn(client: socket.socket, target: tuple[str, int]) -> None:
    try:
        upstream = socket.create_connection(target, timeout=10)
        # Clear the connect timeout so long LLM generations (>10s before first byte)
        # are never killed mid-request by upstream.recv().
        upstream.settimeout(None)
        client.settimeout(None)
    except OSError:
        client.close()
        return
    t1 = threading.Thread(target=_pipe, args=(client, upstream), daemon=True)
    t2 = threading.Thread(target=_pipe, args=(upstream, client), daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    client.close()
    upstream.close()


def _ensure_local_bridge(target_host: str, target_port: int) -> int:
    """Expose a loopback service to rootless containers via a daemon TCP relay."""
    key = (target_host, target_port)
    with _BRIDGE_LOCK:
        if key in _BRIDGES:
            return _BRIDGES[key]
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", 0))
        srv.listen(32)
        listen_port = srv.getsockname()[1]

        def accept_loop() -> None:
            while True:
                try:
                    conn, _ = srv.accept()
                except OSError:
                    break
                threading.Thread(
                    target=_handle_conn, args=(conn, key), daemon=True
                ).start()

        threading.Thread(target=accept_loop, daemon=True).start()
        _BRIDGES[key] = listen_port
        return listen_port


def _container_endpoint(raw_url: str) -> str:
    """Translate a host loopback URL into a container-reachable bridged URL."""
    parsed = urlparse(raw_url)
    host = (parsed.hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        bridge_port = _ensure_local_bridge("127.0.0.1", port)
        container_host = os.environ.get(
            "ITSY_CONTAINER_HOST", "host.containers.internal"
        )
        netloc = f"{container_host}:{bridge_port}"
        return urlunparse(parsed._replace(netloc=netloc))
    return raw_url


class ItsyAgent(BaseInstalledAgent):
    """itsy — fast local-first Rust coding agent."""

    SUPPORTS_ATIF: bool = False
    SUPPORTS_WINDOWS: bool = False

    _OUTPUT_FILENAME = "itsy.txt"
    _BINARY_TARGET = "/usr/local/bin/itsy"

    @staticmethod
    def name() -> str:
        return "itsy"

    def get_version_command(self) -> str | None:
        return f"{self._BINARY_TARGET} --version 2>&1 | head -1 || true"

    def parse_version(self, stdout: str) -> str:
        parts = stdout.strip().split()
        return parts[-1] if parts else "0.2.0"

    async def install(self, environment: BaseEnvironment) -> None:
        """Upload the static Linux itsy binary into the container."""
        binary = Path(
            os.environ.get(
                "ITSY_BINARY",
                str(
                    Path.cwd()
                    / "target/x86_64-unknown-linux-musl/release/itsy"
                ),
            )
        )
        if not binary.exists():
            raise RuntimeError(
                f"ITSY_BINARY not found at {binary}. Build the static binary first "
                "(see .agents/skills/terminal-bench-2-1/SKILL.md)."
            )

        await environment.upload_file(binary, self._BINARY_TARGET)
        await self.exec_as_root(
            environment,
            command=f"chmod +x {shlex.quote(self._BINARY_TARGET)}",
        )

    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        raw_base_url = os.environ.get(
            "ITSY_BASE_URL", "http://127.0.0.1:11434/v1"
        )
        base_url = _container_endpoint(raw_base_url)

        model = self.model_name or os.environ.get(
            "ITSY_MODEL", "mimo-v2.6:latest"
        )
        context_window = os.environ.get("ITSY_CONTEXT_WINDOW", "32768")
        thinking_budget = os.environ.get("ITSY_THINKING_BUDGET", "1024")
        max_tool_calls = os.environ.get("ITSY_MAX_TOOL_CALLS", "120")
        trial_timeout = int(os.environ.get("ITSY_TRIAL_TIMEOUT_SECS", "150"))

        env: dict[str, str] = {"ITSY_HOME": "/tmp/itsy-home"}
        escaped = shlex.quote(instruction)

        flags = [
            f"--model={shlex.quote(model)}",
            f"--endpoint={shlex.quote(base_url)}",
            "--provider=ollama",
            "--auto-approve",
            "--classic",
            f"--set=detected_window={shlex.quote(context_window)}",
            "--set=bash_timeout=60",
            "--set=request_timeout_ms=150000",
            f"--set=thinking_budget={shlex.quote(thinking_budget)}",
            "--set=features.clarifier=false",
            "--set=telemetry.enabled=true",
            f"--set=max_tool_calls_per_turn={shlex.quote(max_tool_calls)}",
        ]
        temp = os.environ.get("ITSY_TEMPERATURE", "").strip()
        if temp:
            flags.append(f"--set=temperature={shlex.quote(temp)}")
        seed = os.environ.get("ITSY_SEED", "").strip()
        if seed:
            flags.append(f"--set=seed={shlex.quote(seed)}")
        timeout_prefix = (
            f"timeout -k 10 {trial_timeout} " if trial_timeout > 0 else ""
        )
        # Redirect directly to a file rather than piping through `| tee`: if the
        # agent launches a background server (e.g. pypi-server, gRPC server),
        # a pipeline blocks forever waiting for EOF on the pipe write end.
        cmd = (
            f"mkdir -p /tmp/itsy-home /logs/agent && "
            f"{timeout_prefix}{self._BINARY_TARGET} {' '.join(flags)} -p {escaped} "
            f">/logs/agent/{self._OUTPUT_FILENAME} 2>&1 </dev/null; "
            f"rc=$?; "
            f"if [ \"$rc\" -eq 124 ]; then echo '[itsy-bench] trial timed out after {trial_timeout}s' >>/logs/agent/{self._OUTPUT_FILENAME}; fi; "
            f"exit 0"
        )
        await self.exec_as_agent(environment, command=cmd, env=env)

    def populate_context_post_run(self, context: AgentContext) -> None:
        out = self.logs_dir / self._OUTPUT_FILENAME
        if out.exists():
            context.metadata = context.metadata or {}
        # Best-effort: attach LLM/KV-cache telemetry to Harbor's AgentContext
        # (full telemetry.json including verifier/timing is written post-job by
        # telemetry.py --write once verifier and result.json are finalized).
        try:
            import sys
            bench_dir = Path(__file__).resolve().parent.parent / "benchmark-driven-development"
            if str(bench_dir) not in sys.path:
                sys.path.insert(0, str(bench_dir))
            from telemetry import BUDGET_WARNING_KEYS, parse_itsy_log, parse_itsy_txt, parse_telemetry_jsonl
            jsonl_p = self.logs_dir / "telemetry.jsonl"
            log_m = parse_telemetry_jsonl(jsonl_p) if jsonl_p.is_file() else parse_itsy_log(self.logs_dir / "itsy.log")
            txt_m = parse_itsy_txt(out)
            tool_calls = txt_m["tool_calls_txt"] if txt_m["tool_calls_txt"] > 0 else log_m["tool_calls_log"]
            if out.exists():
                warnings = txt_m["warnings_total"]
            else:
                warnings = sum(
                    v for k, v in (log_m.get("signals_by_type_jsonl") or {}).items()
                    if k in BUDGET_WARNING_KEYS
                )
            context.metadata = context.metadata or {}
            context.metadata["itsy_telemetry"] = {
                "llm_calls": log_m["llm_calls"],
                "prompt_tokens": log_m["prompt_tokens"],
                "cached_tokens": log_m["cached_tokens"],
                "uncached_prompt_tokens": log_m["uncached_prompt_tokens"],
                "completion_tokens": log_m["completion_tokens"],
                "kv_cache_hit_rate": log_m["kv_cache_hit_rate"],
                "kv_cache_steady_hit_rate": log_m["kv_cache_steady_hit_rate"],
                "kv_cache_drops": log_m["kv_cache_drops"],
                "prefill_ms": log_m["prefill_ms"],
                "decode_ms": log_m["decode_ms"],
                "tool_calls": tool_calls,
                "warnings": warnings,
            }
        except Exception:
            pass
