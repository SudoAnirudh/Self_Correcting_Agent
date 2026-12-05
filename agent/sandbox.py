import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Any, Dict, Literal, Optional
from pydantic import BaseModel, Field


class SandboxContract(BaseModel):
    """Explicit contract describing the active sandbox isolation boundary and limits."""

    backend: Literal["docker", "linux_namespace", "restricted_subprocess"]
    isolation_level: Literal["container", "os_namespace", "process_only"]
    trust_model: Literal["untrusted", "semi-trusted", "trusted-only"]
    python_version: str
    network_enabled: bool = False
    filesystem_policy: str
    timeout_seconds: float
    memory_limit_mb: int
    cpu_limit_seconds: int
    max_file_size_mb: int
    max_processes: int
    max_output_bytes: int


class SandboxExecutionResult(BaseModel):
    success: bool
    stdout: str = ""
    stderr: str = ""
    returncode: int = 0
    execution_time_seconds: float = 0.0
    error_type: Optional[str] = None
    result_value: Optional[Any] = None
    backend: str = "linux_namespace"
    isolation_level: str = "os_namespace"
    policy_violation: bool = False
    truncated: bool = False
    contract: Optional[SandboxContract] = None


def _truncate_output(data: bytes | str | None, max_bytes: int) -> tuple[str, bool]:
    if not data:
        return "", False
    raw = data.encode("utf-8", errors="replace") if isinstance(data, str) else data
    if len(raw) <= max_bytes:
        return raw.decode("utf-8", errors="replace"), False
    clipped = raw[:max_bytes].decode("utf-8", errors="replace")
    return f"{clipped}\n...[output truncated at {max_bytes} bytes]", True


def _parse_result_value(stdout: str) -> Any:
    result_val = stdout.strip()
    if result_val:
        try:
            return json.loads(result_val)
        except json.JSONDecodeError:
            return result_val
    return result_val


def _parse_error_type(stderr: str, returncode: int) -> tuple[str, bool]:
    """Parse exception name from stderr and detect resource/policy violations."""
    lower = (stderr or "").lower()
    if returncode in (-signal.SIGXCPU, 128 + signal.SIGXCPU, 152):
        return "CPU_LIMIT_EXCEEDED", True
    if returncode in (-signal.SIGXFSZ, 128 + signal.SIGXFSZ, 153) or "file size limit exceeded" in lower:
        return "FILE_SIZE_LIMIT_EXCEEDED", True
    if returncode in (-signal.SIGKILL, 137) or "memoryerror" in lower:
        return "RESOURCE_LIMIT_OR_KILLED", True
    if "network is unreachable" in lower or "operation not permitted" in lower:
        return "POLICY_VIOLATION", True

    if not stderr:
        return "RUNTIME_ERROR", False
    match = re.search(r"([A-Za-z_][A-Za-z0-9_]*Error|Exception):", stderr)
    if match:
        err = match.group(1)
        return err, err in ("MemoryError", "PermissionError")
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if lines:
        return lines[-1].split(":")[0], False
    return "RUNTIME_ERROR", False


def _probe_docker() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        res = subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        )
        return res.returncode == 0
    except Exception:
        return False


def _probe_linux_unshare() -> bool:
    if not sys.platform.startswith("linux") or not shutil.which("unshare"):
        return False
    try:
        res = subprocess.run(
            ["unshare", "--user", "--net", "--ipc", "--uts", "--map-root-user", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        )
        return res.returncode == 0
    except Exception:
        return False


class PythonCodeSandbox:
    """Executes dynamic Python code behind an explicit isolation backend and resource contract."""

    def __init__(
        self,
        default_timeout: float = 5.0,
        backend: Optional[str] = None,
        memory_limit_mb: int = 512,
        cpu_limit_seconds: int = 5,
        max_file_size_mb: int = 10,
        max_processes: int = 16,
        max_output_bytes: int = 65536,
        docker_image: Optional[str] = None,
    ):
        self.default_timeout = default_timeout
        self.memory_limit_mb = memory_limit_mb
        self.cpu_limit_seconds = cpu_limit_seconds
        self.max_file_size_mb = max_file_size_mb
        self.max_processes = max_processes
        self.max_output_bytes = max_output_bytes
        self.docker_image = docker_image or os.environ.get("SANDBOX_DOCKER_IMAGE", "python:3.11-slim")
        self.backend = self._resolve_backend(backend or os.environ.get("SANDBOX_BACKEND", "auto"))

    def _resolve_backend(self, requested: str) -> Literal["docker", "linux_namespace", "restricted_subprocess"]:
        req = requested.strip().lower()
        if req == "docker":
            if not _probe_docker():
                raise RuntimeError("Docker sandbox backend requested, but Docker daemon is unavailable.")
            return "docker"
        if req == "linux_namespace":
            if not _probe_linux_unshare():
                raise RuntimeError("Linux namespace sandbox backend requested, but unshare is unavailable.")
            return "linux_namespace"
        if req == "restricted_subprocess":
            return "restricted_subprocess"

        # Auto-select strongest available isolation boundary
        if _probe_docker():
            return "docker"
        if _probe_linux_unshare():
            return "linux_namespace"
        return "restricted_subprocess"

    def get_contract(self, timeout: Optional[float] = None) -> SandboxContract:
        eff_timeout = timeout if timeout is not None else self.default_timeout
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

        if self.backend == "docker":
            return SandboxContract(
                backend="docker",
                isolation_level="container",
                trust_model="untrusted",
                python_version=py_ver,
                network_enabled=False,
                filesystem_policy="read-only rootfs with ephemeral /tmp and workspace",
                timeout_seconds=eff_timeout,
                memory_limit_mb=self.memory_limit_mb,
                cpu_limit_seconds=self.cpu_limit_seconds,
                max_file_size_mb=self.max_file_size_mb,
                max_processes=self.max_processes,
                max_output_bytes=self.max_output_bytes,
            )

        if self.backend == "linux_namespace":
            return SandboxContract(
                backend="linux_namespace",
                isolation_level="os_namespace",
                trust_model="semi-trusted",
                python_version=py_ver,
                network_enabled=False,
                filesystem_policy="ephemeral temp working directory; host rootfs readable by OS user",
                timeout_seconds=eff_timeout,
                memory_limit_mb=self.memory_limit_mb,
                cpu_limit_seconds=self.cpu_limit_seconds,
                max_file_size_mb=self.max_file_size_mb,
                max_processes=self.max_processes,
                max_output_bytes=self.max_output_bytes,
            )

        return SandboxContract(
            backend="restricted_subprocess",
            isolation_level="process_only",
            trust_model="trusted-only",
            python_version=py_ver,
            network_enabled=True,
            filesystem_policy="ephemeral temp working directory; no OS/container isolation",
            timeout_seconds=eff_timeout,
            memory_limit_mb=self.memory_limit_mb,
            cpu_limit_seconds=self.cpu_limit_seconds,
            max_file_size_mb=self.max_file_size_mb,
            max_processes=self.max_processes,
            max_output_bytes=self.max_output_bytes,
        )

    def execute_code(self, code: str, timeout: Optional[float] = None) -> SandboxExecutionResult:
        eff_timeout = timeout if timeout is not None else self.default_timeout
        contract = self.get_contract(eff_timeout)

        if self.backend == "docker":
            return self._execute_docker(code, eff_timeout, contract)
        return self._execute_local_isolated(code, eff_timeout, contract)

    def _build_rlimit_preexec(self, cpu_limit: int):
        mem_bytes = self.memory_limit_mb * 1024 * 1024
        fsize_bytes = self.max_file_size_mb * 1024 * 1024

        def _apply_limits():
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))

        return _apply_limits

    def _execute_local_isolated(
        self, code: str, eff_timeout: float, contract: SandboxContract
    ) -> SandboxExecutionResult:
        start_time = time.time()
        tmpdir = tempfile.mkdtemp(prefix="sca_sandbox_")
        proc: Optional[subprocess.Popen] = None

        try:
            script_path = os.path.join(tmpdir, "main.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(code)

            restricted_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": tmpdir,
                "TMPDIR": tmpdir,
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
            }

            if self.backend == "linux_namespace":
                cmd = [
                    "unshare",
                    "--user",
                    "--net",
                    "--ipc",
                    "--uts",
                    "--map-root-user",
                    sys.executable,
                    "-I",
                    script_path,
                ]
            else:
                cmd = [sys.executable, "-I", script_path]

            cpu_limit = max(1, int(max(self.cpu_limit_seconds, eff_timeout + 1)))
            proc = subprocess.Popen(
                cmd,
                cwd=tmpdir,
                env=restricted_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                preexec_fn=self._build_rlimit_preexec(cpu_limit),
            )

            try:
                raw_stdout, raw_stderr = proc.communicate(timeout=eff_timeout)
            except subprocess.TimeoutExpired:
                self._kill_process_group(proc)
                raw_stdout, _ = proc.communicate()
                duration = time.time() - start_time
                stdout, trunc_out = _truncate_output(raw_stdout, self.max_output_bytes)
                return SandboxExecutionResult(
                    success=False,
                    stdout=stdout,
                    stderr=f"Execution timed out after {eff_timeout} seconds",
                    returncode=-1,
                    execution_time_seconds=duration,
                    error_type="TIMEOUT",
                    backend=contract.backend,
                    isolation_level=contract.isolation_level,
                    policy_violation=False,
                    truncated=trunc_out,
                    contract=contract,
                )

            duration = time.time() - start_time
            stdout, trunc_out = _truncate_output(raw_stdout, self.max_output_bytes)
            stderr, trunc_err = _truncate_output(raw_stderr, self.max_output_bytes)
            truncated = trunc_out or trunc_err

            if proc.returncode == 0:
                return SandboxExecutionResult(
                    success=True,
                    stdout=stdout,
                    stderr=stderr,
                    returncode=0,
                    execution_time_seconds=duration,
                    result_value=_parse_result_value(stdout),
                    backend=contract.backend,
                    isolation_level=contract.isolation_level,
                    policy_violation=False,
                    truncated=truncated,
                    contract=contract,
                )

            error_type, policy_violation = _parse_error_type(stderr, proc.returncode)
            return SandboxExecutionResult(
                success=False,
                stdout=stdout,
                stderr=stderr,
                returncode=proc.returncode,
                execution_time_seconds=duration,
                error_type=error_type,
                backend=contract.backend,
                isolation_level=contract.isolation_level,
                policy_violation=policy_violation,
                truncated=truncated,
                contract=contract,
            )

        except Exception as e:
            if proc is not None:
                self._kill_process_group(proc)
            duration = time.time() - start_time
            return SandboxExecutionResult(
                success=False,
                stdout="",
                stderr=f"Sandbox error: {str(e)}",
                returncode=-1,
                execution_time_seconds=duration,
                error_type=type(e).__name__,
                backend=contract.backend,
                isolation_level=contract.isolation_level,
                contract=contract,
            )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def _execute_docker(
        self, code: str, eff_timeout: float, contract: SandboxContract
    ) -> SandboxExecutionResult:
        start_time = time.time()
        container_name = f"sca_sandbox_{uuid.uuid4().hex[:12]}"
        tmpdir = tempfile.mkdtemp(prefix="sca_docker_")

        try:
            script_path = os.path.join(tmpdir, "main.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(code)

            cmd = [
                "docker",
                "run",
                "--rm",
                "--name",
                container_name,
                "--network=none",
                "--read-only",
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=64m",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--user",
                "65534:65534",
                f"--memory={self.memory_limit_mb}m",
                "--cpus=1",
                f"--pids-limit={self.max_processes}",
                "-e",
                "HOME=/tmp",
                "-e",
                "PYTHONUNBUFFERED=1",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-v",
                f"{script_path}:/workspace/main.py:ro",
                "-w",
                "/tmp",
                self.docker_image,
                "python3",
                "-I",
                "/workspace/main.py",
            ]

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )

            try:
                raw_stdout, raw_stderr = proc.communicate(timeout=eff_timeout)
            except subprocess.TimeoutExpired:
                subprocess.run(
                    ["docker", "rm", "-f", container_name],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                )
                self._kill_process_group(proc)
                raw_stdout, _ = proc.communicate()
                duration = time.time() - start_time
                stdout, trunc_out = _truncate_output(raw_stdout, self.max_output_bytes)
                return SandboxExecutionResult(
                    success=False,
                    stdout=stdout,
                    stderr=f"Execution timed out after {eff_timeout} seconds",
                    returncode=-1,
                    execution_time_seconds=duration,
                    error_type="TIMEOUT",
                    backend=contract.backend,
                    isolation_level=contract.isolation_level,
                    truncated=trunc_out,
                    contract=contract,
                )

            duration = time.time() - start_time
            stdout, trunc_out = _truncate_output(raw_stdout, self.max_output_bytes)
            stderr, trunc_err = _truncate_output(raw_stderr, self.max_output_bytes)
            truncated = trunc_out or trunc_err

            if proc.returncode == 0:
                return SandboxExecutionResult(
                    success=True,
                    stdout=stdout,
                    stderr=stderr,
                    returncode=0,
                    execution_time_seconds=duration,
                    result_value=_parse_result_value(stdout),
                    backend=contract.backend,
                    isolation_level=contract.isolation_level,
                    truncated=truncated,
                    contract=contract,
                )

            error_type, policy_violation = _parse_error_type(stderr, proc.returncode)
            return SandboxExecutionResult(
                success=False,
                stdout=stdout,
                stderr=stderr,
                returncode=proc.returncode,
                execution_time_seconds=duration,
                error_type=error_type,
                backend=contract.backend,
                isolation_level=contract.isolation_level,
                policy_violation=policy_violation,
                truncated=truncated,
                contract=contract,
            )

        except Exception as e:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            )
            duration = time.time() - start_time
            return SandboxExecutionResult(
                success=False,
                stdout="",
                stderr=f"Sandbox error: {str(e)}",
                returncode=-1,
                execution_time_seconds=duration,
                error_type=type(e).__name__,
                backend=contract.backend,
                isolation_level=contract.isolation_level,
                contract=contract,
            )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    @staticmethod
    def _kill_process_group(proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
