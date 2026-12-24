#!/usr/bin/env python3
"""Shared stdlib helpers for spawning local servers in harness scripts."""
import os
import shlex
import socket
import subprocess
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tcp_ready(port, timeout=0.2):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def _cmd_with_port(cmd, port):
    if isinstance(cmd, str):
        args = shlex.split(cmd.replace("{port}", str(port)))
    else:
        args = [str(a).replace("{port}", str(port)) for a in cmd]
    if "{port}" not in (cmd if isinstance(cmd, str) else " ".join(args)):
        if "--port" not in args:
            args += ["--port", str(port)]
        else:
            idx = args.index("--port")
            if idx + 1 < len(args):
                try:
                    port = int(args[idx + 1])
                except ValueError:
                    pass
    return args, port


def spawn_server(cmd, port=None, cwd=None, env=None, log_path=None, ready_timeout=180.0,
                 url_scheme="ws", label="server", quiet=False):
    """Spawn a server command with {port} substitution; wait until TCP port accepts.

    Returns dict(proc, url, port, log_path, log_handle).
    """
    chosen = port or free_port()
    args, chosen = _cmd_with_port(cmd, chosen)
    if log_path is None:
        log_path = PROJECT / "build" / f"{label}.log"
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, "w")
    full_env = os.environ.copy()
    if env:
        for k, v in env.items():
            full_env[str(k)] = str(v)
    if not quiet:
        print(f"[harness] spawning {label}: {' '.join(shlex.quote(a) for a in args)} "
              f"(port {chosen}, log {log_path})", flush=True)
    proc = subprocess.Popen(
        args,
        cwd=str(cwd) if cwd else None,
        env=full_env,
        stdout=logf,
        stderr=subprocess.STDOUT,
    )
    deadline = time.time() + ready_timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            logf.flush()
            tail = ""
            try:
                tail = log_path.read_text(errors="replace")[-3000:]
            except OSError:
                pass
            raise RuntimeError(f"{label} exited early rc={proc.returncode}\n{tail}")
        if tcp_ready(chosen):
            url = f"{url_scheme}://127.0.0.1:{chosen}/ws"
            return {
                "proc": proc,
                "url": url,
                "port": chosen,
                "log_path": str(log_path),
                "log_handle": logf,
                "cmd": args,
            }
        time.sleep(0.1)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
    logf.close()
    tail = ""
    try:
        tail = log_path.read_text(errors="replace")[-3000:]
    except OSError:
        pass
    raise TimeoutError(f"{label} did not open port {chosen} within {ready_timeout}s\n{tail}")


def stop_server(srv, timeout=5.0):
    if not srv:
        return None
    proc = srv["proc"]
    rc = proc.poll()
    if rc is None:
        proc.terminate()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait(timeout=timeout)
    try:
        srv["log_handle"].close()
    except Exception:
        pass
    return rc


def tail_log(srv, n=2500):
    try:
        return Path(srv["log_path"]).read_text(errors="replace")[-n:]
    except Exception:
        return ""
