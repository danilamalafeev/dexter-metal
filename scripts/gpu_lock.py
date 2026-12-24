#!/usr/bin/env python3
"""Exclusive GPU lock helper: /tmp/m5_gpu.lock (fcntl.flock)."""
import argparse
import fcntl
import os
import subprocess
import sys
import time


LOCK_PATH = "/tmp/m5_gpu.lock"


class GpuLock:
    def __init__(self, path=LOCK_PATH):
        self.path = path
        self.fd = None

    def __enter__(self):
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        fcntl.flock(self.fd, fcntl.LOCK_EX)
        try:
            os.ftruncate(self.fd, 0)
            os.write(self.fd, f"pid={os.getpid()} t={time.time():.3f}\n".encode())
        except OSError:
            pass
        return self

    def __exit__(self, *exc):
        try:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--", dest="sep", nargs="*")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("no command")
    with GpuLock():
        t0 = time.time()
        rc = subprocess.call(cmd)
        sys.stderr.write(f"[gpu_lock] rc={rc} elapsed={time.time()-t0:.2f}s\n")
    sys.exit(rc)


if __name__ == "__main__":
    main()
