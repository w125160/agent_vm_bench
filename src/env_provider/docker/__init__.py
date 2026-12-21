"""Docker :class:`EnvironmentProvider` adapter.

Wraps :class:`env_provider.docker.manager.SandboxManager` behind the
kernel's :class:`env_provider.EnvironmentProvider` contract. The manager
owns the Docker SDK handles (``ContainerState.docker_container``); the adapter
translates those into host-agnostic :class:`SandboxInstance` objects and routes
``exec`` calls back through the manager's handle table -- the kernel never sees
an SDK type.

This is the only docker-specific code the kernel ever loads. It is
lazy-imported by ``bench_core.bench._build_provider`` (the
``python -m bench_core --provider docker`` smoke path), so ``bench_core``
itself never depends on the Docker SDK -- the layering rule (kernel must not
import provider packages) holds.

Scope note: this adapter exposes the contract; ``docker_bench.bench``'s own
``run_benchmark`` (the 4-step ``agent-browser`` workflow + QPS report) is
intentionally left intact for now. Routing docker's single-test entry through
the host-agnostic kernel is a deliberate, separately-reviewed follow-up -- the
adapter is the prerequisite, so that migration is a wiring change there, not an
adapter change here.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import shlex
import shutil
import subprocess
import threading
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from bench_core.config import KernelConfig
from env_provider import (
    CommandResult,
    CreationMetrics,
    EnvironmentProvider,
    ProviderConfigError,
    SandboxInstance,
    SandboxStatus,
)

from .config import Config
from .manager import SandboxManager
from .schemas import ContainerState
from .schemas import ContainerStatus as DockerStatus

logger = logging.getLogger(__name__)

# ``nsenter`` replaces ``docker exec``: the SDK -> HTTP API -> daemon -> runc
# round trip costs ~70ms per call, while ``setns()`` adds <1ms. Exec runs with
# this minimal environment so host-only variables (LANG, SSH_*) cannot leak
# into the container, matching ``docker exec`` semantics.
_EXEC_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# Resolved on the host PATH: the exec wrapper itself only gets _EXEC_PATH, so a
# nsenter outside those directories (e.g. /snap/bin) must still be found.
_NSENTER_BIN = shutil.which("nsenter") or "nsenter"

# Exec path selector, so the three implementations can be compared on the same
# run: ``nsenter`` (default), ``docker`` (SDK exec_run, the pre-nsenter
# baseline) and ``agent`` (one long-lived helper per container).
_EXEC_MODE_ENV = "BENCH_DOCKER_EXEC_MODE"
_EXEC_MODES = ("nsenter", "docker", "agent")

# Runs inside the container, started once per container: it already lives in the
# container's namespaces + cgroup, so every command it spawns inherits both and
# the host pays no nsenter / shell / cgroup-move per call.
_AGENT_SRC = """
import base64, json, subprocess, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "__quit__":
        break
    try:
        p = subprocess.run(["/bin/sh", "-c", req["cmd"]], capture_output=True,
                           env=req.get("env") or None, stdin=subprocess.DEVNULL,
                           timeout=req.get("timeout"))
        resp = {"rc": p.returncode, "timed_out": False,
                "out": base64.b64encode(p.stdout).decode(),
                "err": base64.b64encode(p.stderr).decode()}
    except subprocess.TimeoutExpired:
        resp = {"rc": -1, "timed_out": True, "out": "", "err": ""}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
"""


def _exec_mode() -> str:
    """The selected exec path (see ``_EXEC_MODE_ENV``)."""
    mode = os.environ.get(_EXEC_MODE_ENV, "nsenter")
    if mode not in _EXEC_MODES:
        raise ValueError(f"unknown {_EXEC_MODE_ENV}={mode!r}; expected one of {_EXEC_MODES}")
    return mode


# docker ContainerStatus -> kernel SandboxStatus. docker's PORT_READY /
# PORT_FAILED are workflow-neutralised to READY / READY_FAILED, mirroring the
# e2b adapter: the kernel report renders the workflow-specific label ("port"),
# so the status name itself stays host-agnostic. Keyed by the enum's value
# string (not by member identity) so the lookup stays correct when the
# ContainerStatus enum class is re-bound across the provider/state boundary.
_STATUS_MAP: dict[str, SandboxStatus] = {
    DockerStatus.PENDING.value: SandboxStatus.PENDING,
    DockerStatus.CREATING.value: SandboxStatus.CREATING,
    DockerStatus.CREATED.value: SandboxStatus.CREATED,
    DockerStatus.PORT_READY.value: SandboxStatus.READY,
    DockerStatus.ACTIVE.value: SandboxStatus.ACTIVE,
    DockerStatus.FAILED.value: SandboxStatus.FAILED,
    DockerStatus.PORT_FAILED.value: SandboxStatus.READY_FAILED,
    DockerStatus.OFFLINE.value: SandboxStatus.OFFLINE,
    DockerStatus.KILLED.value: SandboxStatus.KILLED,
}


def _to_text(stream: bytes | str | None) -> str:
    """Normalise a docker SDK exec stream (bytes/str/None) to text."""
    if stream is None:
        return ""
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="ignore")
    return stream


class DockerProvider(EnvironmentProvider):
    """EnvironmentProvider backed by a Docker :class:`SandboxManager`.

    The adapter holds the docker :class:`Config` plus the stop event. The
    :class:`SandboxManager` (and its Docker SDK client) is constructed lazily
    on first use -- so the kernel can run host-side preflight and the header
    print before any SDK client is built. The kernel never sees the manager or
    SDK types directly.
    """

    name = "docker"

    def __init__(self, kernel_config: KernelConfig, config: Config, stop_event: threading.Event) -> None:
        self._kernel_config = kernel_config
        self._config = config
        self._stop_event = stop_event
        self._manager: SandboxManager | None = None
        # container_id -> (handle, pid, env prefix, cgroup move); re-resolved
        # when the handle changes, so a recreated container never reuses a pid.
        self._exec_cache: dict[int, tuple[object, int, str, str]] = {}
        # container_id -> (handle, agent process, lock, container env); the
        # agent mode's per-container helper.
        self._agents: dict[int, tuple[object, subprocess.Popen, threading.Lock, dict[str, str]]] = {}

    @property
    def manager(self) -> SandboxManager:
        """The wrapped SandboxManager, constructed on first access.

        Lazy so the kernel's prepare_env / header-print can run before any SDK
        client is built. Tests inject a mock by setting ``_manager`` directly.
        """
        if self._manager is None:
            self._manager = SandboxManager(self._kernel_config, self._config, self._stop_event)
        return self._manager

    def _require_manager(self) -> SandboxManager:
        """Manager access that turns a bad pin config into a clean config error.

        Manager construction validates the pin (format + host topology); every
        entry point that drives creation must surface that as a typed error so
        the CLI exits non-zero instead of silently doing nothing.
        """
        try:
            return self.manager
        except ValueError as exc:
            raise ProviderConfigError(f"invalid docker pin config: {exc}") from None

    # ------------------------------------------------------------------ lifecycle
    def create_all(self, *, templates: dict[int, str | None] | None = None) -> Mapping[int, SandboxInstance]:
        return self._translate(self._require_manager().create_all(templates=templates))

    def detect_existing(self) -> Mapping[int, SandboxInstance]:
        return self._translate(self._require_manager().detect_existing())

    def check_alive(self, inst: SandboxInstance) -> bool:
        state = self._require_manager().container_states.get(inst.index)
        if state is None:
            return False
        return self.manager.check_alive(state)

    def cleanup_all(self) -> None:
        self._close_agents()
        # If the manager was never built (e.g. preflight failed before create),
        # there is nothing to tear down.
        if self._manager is None:
            return
        self._manager.cleanup_all()

    def cleanup_existing(self) -> int:
        self._close_agents()
        # Delegate to the manager's list->attach->remove path, which skips the
        # readiness probe (a service-down container must not stall teardown on
        # the 300s port wait).
        try:
            mgr = self.manager
        except ValueError as exc:
            # The pin config only shapes CREATION; teardown must still work so
            # a YAML typo cannot trap leftover containers. Retry with the pin
            # cleared -- removing containers does not need it.
            logger.warning("[docker] ignoring invalid pin config for cleanup: %s", exc)
            mgr = SandboxManager(
                self._kernel_config,
                replace(self._config, pin_cpus=None, pin_mems=None),
                self._stop_event,
            )
            self._manager = mgr
        return mgr.cleanup_existing()

    # ------------------------------------------------------------------ setup hooks
    def prepare_env(self) -> None:
        # Docker needs no host-side environment setup (no SDK env vars); the
        # daemon socket is resolved by the SDK from the standard env.
        return None

    def prepare(self, inst: SandboxInstance) -> None:
        """Start the browser backend + clear cache before warmup.

        Only meaningful once docker routes through the kernel (a follow-up);
        the kernel does not call this yet. Implemented for contract compliance
        so the future migration is a wiring change, not an adapter change.
        """
        state = self._require_manager().container_states.get(inst.index)
        if state is None:
            return
        self.manager.clear_browser_cache(state)
        self.manager.start_browser_backend(state)

    # ------------------------------------------------------------------ command exec
    def exec(
        self,
        inst: SandboxInstance,
        command: str,
        *,
        timeout: int | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> CommandResult:
        state = self._require_manager().container_states.get(inst.index)
        if state is None or state.docker_container is None:
            raise RuntimeError(f"No Docker handle for sandbox index {inst.index}")
        cmd = self._wrap_command(command, cwd=cwd, env=env)
        mode = _exec_mode()
        if mode == "docker":
            if timeout is None:
                return self._exec_docker(state, cmd)
            return self._exec_docker_with_timeout(state, cmd, timeout)
        if mode == "agent":
            return self._exec_agent(state, cmd, timeout)
        if timeout is None:
            return self._exec(state, cmd)
        # nsenter exec has a native subprocess timeout; the raised TimeoutError
        # message lets the kernel's runners classify the failure (they catch
        # Exception and match "timed out").
        return self._exec_with_timeout(state, cmd, timeout)

    # ------------------------------------------------------------------ translation
    def _translate(self, states: Mapping[int, ContainerState]) -> dict[int, SandboxInstance]:
        """Translate ``{index: ContainerState}`` -> ``{index: SandboxInstance}``."""
        return {index: self._to_instance(state) for index, state in states.items()}

    def _to_instance(self, state: ContainerState) -> SandboxInstance:
        cm = state.creation_metrics
        status = _STATUS_MAP.get(cm.status.value, SandboxStatus.FAILED)
        # docker's stable identifier is the container name; the numeric
        # container_id is the kernel index. NUMA binding is a host-level
        # concern docker does not apply.
        return SandboxInstance(
            id=state.container_name,
            index=state.container_id,
            numa_node=None,
            ready=(status == SandboxStatus.READY),
            is_alive=state.is_alive,
            warmup_done=state.browser_started,
            creation_metrics=CreationMetrics(
                submit_time=cm.submit_time,
                ready_time=cm.port_ready_time,
                create_elapsed=cm.create_elapsed,
                ready_check_elapsed=cm.port_wait_elapsed,
                total_elapsed=cm.total_elapsed,
                status=status,
                error=cm.error_msg,
                ready_check_error=cm.port_check_error,
            ),
            template=self.manager._slot_templates.get(state.container_id),
        )

    # ------------------------------------------------------------------ internals
    @staticmethod
    def _wrap_command(command: str, *, cwd: str | None, env: dict[str, str] | None) -> str:
        """Wrap a command for cwd/env (docker exec_run has no native kwargs).

        ``env`` prefixes the command itself (so the vars apply to it, not to a
        preceding ``cd``); ``cwd`` runs ``cd`` first so both apply to the
        command. No wrapping when neither is set.
        """
        if cwd is None and not env:
            return command
        env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in (env or {}).items())
        full = f"{env_prefix} {command}".strip()
        if cwd is not None:
            return f"cd {shlex.quote(cwd)} && {full}"
        return full

    def _build_argv(self, state: ContainerState, command: str) -> list[str]:
        """nsenter argv for ``command``; pid / env / cgroup resolve once per handle.

        The host pid, the container environment and its cgroup paths are fixed
        for a running container, so they are cached per SDK handle -- a daemon
        reload plus two ``/proc`` reads on every exec would hand back the
        latency nsenter saves.
        """
        container = state.docker_container
        cached = self._exec_cache.get(state.container_id)
        if cached is None or cached[0] is not container:
            container.reload()
            pid = container.attrs["State"]["Pid"]
            if pid <= 0:
                raise RuntimeError(f"container {state.container_name} is not running (pid={pid})")
            procs = _container_cgroup_procs(pid)
            if not procs:
                logger.warning(
                    "[docker] no cgroup.procs for %s (pid %s): exec runs in bench-core's cgroup, so the "
                    "container's cpuset / CPU quota / memory limit do not apply",
                    state.container_name,
                    pid,
                )
            cached = (container, pid, _container_env_prefix(pid), _cgroup_move(procs))
            self._exec_cache[state.container_id] = cached
        _, pid, env_prefix, move = cached
        return _nsenter_argv(pid, f"{env_prefix} {command}", move)

    def _exec(self, state: ContainerState, command: str) -> CommandResult:
        proc = subprocess.run(
            self._build_argv(state, command),
            capture_output=True,
            stdin=subprocess.DEVNULL,
            env={"PATH": _EXEC_PATH},
        )
        return CommandResult(
            exit_code=proc.returncode,
            stdout=_to_text(proc.stdout),
            stderr=_to_text(proc.stderr),
        )

    def _exec_with_timeout(self, state: ContainerState, command: str, timeout: int) -> CommandResult:
        # subprocess.run's native timeout SIGKILLs the wrapper; ``exec`` in the
        # wrapper keeps the pid, so the container-side shell dies with it. Its
        # own children survive, same as docker exec.
        try:
            proc = subprocess.run(
                self._build_argv(state, command),
                capture_output=True,
                stdin=subprocess.DEVNULL,
                env={"PATH": _EXEC_PATH},
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise TimeoutError(f"nsenter exec timed out after {timeout}s: {command[:80]}") from None
        return CommandResult(
            exit_code=proc.returncode,
            stdout=_to_text(proc.stdout),
            stderr=_to_text(proc.stderr),
        )

    # ------------------------------------------------------------ baseline / agent
    def _exec_docker(self, state: ContainerState, command: str) -> CommandResult:
        """The pre-nsenter path: SDK ``exec_run`` (kept as the baseline)."""
        result = state.docker_container.exec_run(["/bin/sh", "-c", command], user="root", demux=True)
        output = result.output
        if output is None:
            stdout, stderr = "", ""
        else:
            stdout, stderr = output  # type: ignore[assignment]
        return CommandResult(
            exit_code=result.exit_code,
            stdout=_to_text(stdout),
            stderr=_to_text(stderr),
        )

    def _exec_docker_with_timeout(self, state: ContainerState, command: str, timeout: int) -> CommandResult:
        box: dict[str, Any] = {}

        def _worker() -> None:
            try:
                box["result"] = self._exec_docker(state, command)
            except Exception as exc:  # noqa: BLE001 - surfaced to the caller below
                box["error"] = exc

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        worker.join(timeout)
        if worker.is_alive():
            raise TimeoutError(f"docker exec timed out after {timeout}s: {command[:80]}")
        if "error" in box:
            raise box["error"]
        return box["result"]

    def _agent_for(self, state: ContainerState) -> tuple[subprocess.Popen, threading.Lock, dict[str, str]]:
        """The container's long-lived agent, started on first use."""
        entry = self._agents.get(state.container_id)
        if entry is not None and entry[0] is state.docker_container and entry[1].poll() is None:
            return entry[1], entry[2], entry[3]

        container = state.docker_container
        container.reload()
        pid = container.attrs["State"]["Pid"]
        if pid <= 0:
            raise RuntimeError(f"container {state.container_name} is not running (pid={pid})")
        move = _cgroup_move(_container_cgroup_procs(pid))
        inner = [_NSENTER_BIN, "-t", str(pid), "-m", "-u", "-i", "-n", "-p", "python3", "-u", "-c", _AGENT_SRC]
        proc = subprocess.Popen(
            ["/bin/sh", "-c", move + " exec " + " ".join(shlex.quote(a) for a in inner)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env={"PATH": _EXEC_PATH},
        )
        env = _container_env(pid)
        lock = threading.Lock()
        entry = (container, proc, lock, env)
        self._agents[state.container_id] = entry
        return proc, lock, env

    def _exec_agent(self, state: ContainerState, command: str, timeout: int | None) -> CommandResult:
        try:
            proc, lock, env = self._agent_for(state)
        except Exception as exc:  # noqa: BLE001 - agent unavailable -> nsenter path
            logger.warning("[docker] agent unavailable (%s); falling back to nsenter", exc)
            if timeout is None:
                return self._exec(state, command)
            return self._exec_with_timeout(state, command, timeout)

        with lock:
            proc.stdin.write(json.dumps({"cmd": command, "env": env, "timeout": timeout}) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        if not line:
            self._agents.pop(state.container_id, None)
            raise RuntimeError(f"docker agent for {state.container_name} closed unexpectedly")
        resp = json.loads(line)
        if resp.get("timed_out"):
            raise TimeoutError(f"agent exec timed out after {timeout}s: {command[:80]}")
        return CommandResult(
            exit_code=resp["rc"],
            stdout=_to_text(base64.b64decode(resp["out"])),
            stderr=_to_text(base64.b64decode(resp["err"])),
        )

    def _close_agents(self) -> None:
        for _, proc, _, _ in self._agents.values():
            try:
                proc.stdin.write(json.dumps({"cmd": "__quit__"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
            except OSError:
                pass
            proc.wait(timeout=10)
        self._agents.clear()


def _env_exports(raw_env: str) -> str:
    """``export`` statements for a NUL-separated ``KEY=VALUE`` environment.

    Values are shell-quoted (image ENV such as Java's ``MAVEN_OPTS`` holds
    spaces) and non-identifier keys are dropped, so one odd entry cannot break
    every command.
    """
    exports = []
    for line in raw_env.split("\x00"):
        key, sep, value = line.partition("=")
        if sep and key.isidentifier():
            exports.append(f"export {key}={shlex.quote(value)};")
    return " ".join(exports)


def _container_env_prefix(pid: int) -> str:
    """The container's image ENV as ``export`` statements (``""`` when unreadable)."""
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            return _env_exports(f.read().decode("utf-8", errors="ignore"))
    except OSError:
        return ""


def _container_env(pid: int) -> dict[str, str]:
    """The container's image ENV as a dict (``{}`` when unreadable)."""
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            raw_env = f.read().decode("utf-8", errors="ignore")
    except OSError:
        return {}
    env = {}
    for line in raw_env.split("\x00"):
        key, sep, value = line.partition("=")
        if sep and key.isidentifier():
            env[key] = value
    return env


def _cgroup_procs_paths(cgroup_text: str) -> list[str]:
    """``cgroup.procs`` paths named by ``/proc/<pid>/cgroup`` content.

    v1 lines carry a controller list (``8:cpuset:/docker/abc``); v2 is the
    unified hierarchy with an empty controller field (``0::/system.slice/x``).
    """
    paths: list[str] = []
    for line in cgroup_text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        rel = parts[2].lstrip("/")
        for ctrl in parts[1].split(",") if parts[1] else [""]:
            base = f"/sys/fs/cgroup/{ctrl}/{rel}" if ctrl else f"/sys/fs/cgroup/{rel}"
            path = f"{base}/cgroup.procs"
            if path not in paths:
                paths.append(path)
    return paths


def _container_cgroup_procs(pid: int) -> list[str]:
    """The container's cgroup.procs paths that exist on this host (host view)."""
    try:
        with open(f"/proc/{pid}/cgroup", encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return []
    return [path for path in _cgroup_procs_paths(text) if os.path.exists(path)]


def _cgroup_move(procs: list[str]) -> str:
    """Shell snippet moving the current pid into the container's cgroups."""
    return "".join(f"echo $$ > {shlex.quote(p)} 2>/dev/null;" for p in procs)


def _nsenter_argv(pid: int, full_command: str, move: str) -> list[str]:
    """``/bin/sh -c "<cgroup move> exec nsenter ... /bin/sh -c <command>"``.

    nsenter switches namespaces but not cgroup membership, so without ``move``
    the command runs in bench-core's cgroup and ignores the container's cpuset,
    CPU quota and memory limit. The shell exists only for that move; ``exec``
    keeps the pid, so a subprocess timeout kills the real command. The provider
    contract is a shell command line (runners rely on ``cd ... && ...``,
    heredocs, $(...)), so the command itself is wrapped in ``/bin/sh -c``.
    """
    nsenter = [_NSENTER_BIN, "-t", str(pid), "-m", "-u", "-i", "-n", "-p", "/bin/sh", "-c", full_command]
    return ["/bin/sh", "-c", move + " exec " + " ".join(shlex.quote(a) for a in nsenter)]


def from_config(kernel_config: KernelConfig, config: Config, stop_event: threading.Event) -> DockerProvider:
    """Build a :class:`DockerProvider` from a KernelConfig + docker Config.

    The SandboxManager is constructed lazily on first use, so this is cheap
    and does not talk to the Docker daemon yet.
    """
    return DockerProvider(kernel_config, config, stop_event)


def build_provider(config: KernelConfig, raw_config: dict) -> DockerProvider:
    """Construct a :class:`DockerProvider` from a raw YAML dict (kernel smoke path).

    ``config`` is the already-built :class:`KernelConfig` (shared stress params
    from :meth:`KernelConfig.from_raw`); the docker backend Config is rebuilt
    here from the ``docker:`` block of the same raw dict. Both are passed to the
    provider: the kernel drives ``config``, the manager reads backend knobs from
    the docker Config.
    """
    stop_event = threading.Event()
    docker_config = Config.from_raw(raw_config) if raw_config else Config()
    return from_config(config, docker_config, stop_event)
