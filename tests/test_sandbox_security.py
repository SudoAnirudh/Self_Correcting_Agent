import os
from pathlib import Path
import pytest

from agent.sandbox import PythonCodeSandbox, SandboxContract


def test_benchmark_nvidia_has_no_hardcoded_secret_and_fails_fast(monkeypatch):
    repo_root = Path(__file__).resolve().parent.parent
    bench_path = repo_root / "artifacts" / "benchmark_nvidia.py"
    content = bench_path.read_text(encoding="utf-8")
    assert "nvapi-" not in content, "Hardcoded NVIDIA API key found in benchmark_nvidia.py"

    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    import importlib.util

    spec = importlib.util.spec_from_file_location("benchmark_nvidia", str(bench_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)

    with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
        mod.get_nvidia_api_key()


def test_sandbox_contract_is_explicit():
    sandbox = PythonCodeSandbox(default_timeout=3.0)
    contract = sandbox.get_contract()
    assert isinstance(contract, SandboxContract)
    assert contract.backend in ("docker", "linux_namespace", "restricted_subprocess")
    assert contract.timeout_seconds == 3.0
    assert contract.max_output_bytes > 0
    assert contract.memory_limit_mb > 0


def test_sandbox_strips_ambient_secrets(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "super-secret-test-value")
    monkeypatch.setenv("GROQ_API_KEY", "another-secret-test-value")

    sandbox = PythonCodeSandbox(default_timeout=3.0)
    res = sandbox.execute_code(
        "import os; print(os.environ.get('NVIDIA_API_KEY', 'MISSING'), os.environ.get('GROQ_API_KEY', 'MISSING'))"
    )
    assert res.success is True
    assert "MISSING MISSING" in res.stdout
    assert "super-secret-test-value" not in res.stdout
    assert "another-secret-test-value" not in res.stdout


def test_sandbox_blocks_network_when_isolated():
    sandbox = PythonCodeSandbox(default_timeout=3.0)
    contract = sandbox.get_contract()
    if contract.network_enabled:
        pytest.skip("Active fallback backend does not enforce network isolation")

    res = sandbox.execute_code(
        "import socket; s = socket.create_connection(('1.1.1.1', 80), timeout=1.0)"
    )
    assert res.success is False
    assert res.returncode != 0


def test_sandbox_bounds_stdout_size():
    sandbox = PythonCodeSandbox(default_timeout=3.0, max_output_bytes=256)
    res = sandbox.execute_code("print('A' * 5000)")
    assert res.success is True
    assert res.truncated is True
    assert "output truncated" in res.stdout
    assert len(res.stdout.encode("utf-8")) < 512


def test_sandbox_enforces_file_size_limit():
    sandbox = PythonCodeSandbox(default_timeout=3.0, max_file_size_mb=1)
    res = sandbox.execute_code(
        "with open('big.bin', 'wb') as f:\n"
        "    f.write(b'x' * (2 * 1024 * 1024))\n"
    )
    assert res.success is False
    assert res.returncode != 0


def test_sandbox_timeout_kills_process_tree_and_cleans_workspace():
    sandbox = PythonCodeSandbox(default_timeout=1.0)
    code = (
        "import os, subprocess, sys, time\n"
        "print(os.getcwd(), flush=True)\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "time.sleep(30)\n"
    )
    res = sandbox.execute_code(code, timeout=0.5)
    assert res.success is False
    assert res.error_type == "TIMEOUT"

    # Verify the ephemeral workspace directory was cleaned up
    first_line = res.stdout.strip().splitlines()[0] if res.stdout.strip() else ""
    if first_line and first_line.startswith("/"):
        assert not os.path.exists(first_line)


def test_sandbox_isolates_workspaces_between_executions():
    sandbox = PythonCodeSandbox(default_timeout=3.0)
    res1 = sandbox.execute_code(
        "import os\n"
        "with open('secret.txt', 'w') as f:\n"
        "    f.write('ephemeral')\n"
        "print(os.getcwd())\n"
    )
    assert res1.success is True
    dir1 = res1.stdout.strip()
    assert not os.path.exists(dir1)

    res2 = sandbox.execute_code(
        "import os, json\n"
        "print(json.dumps(os.path.exists('secret.txt')))\n"
    )
    assert res2.success is True
    assert res2.result_value is False
