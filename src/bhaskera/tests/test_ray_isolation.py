"""Bhaskera must never join, stop or collide with Ray instances it did not start."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import textwrap
import time

import pytest

ray = pytest.importorskip("ray")


def test_busy_port_falls_back_to_a_free_one():
    from bhaskera.launcher.ray_utils import available_port
    with socket.socket() as s:
        s.bind(("0.0.0.0", 0))
        s.listen()
        busy = s.getsockname()[1]
        got = available_port(busy, what="test port")
        assert got != busy and got > 0
    assert available_port(None) is None


def test_private_instance_leaves_a_foreign_ray_cluster_alone(tmp_path):
    """A 'foreign' Ray instance (another user's job) runs on the machine; Bhaskera starts its
    own instead of attaching to it, and shutting Bhaskera down leaves the foreign one running."""
    env = {k: v for k, v in os.environ.items() if k != "RAY_ADDRESS"}
    addr_file = tmp_path / "foreign_addr"
    foreign = subprocess.Popen([sys.executable, "-c", textwrap.dedent(f"""
        import ray, time, pathlib
        ctx = ray.init(address="local", num_cpus=1, include_dashboard=False)
        pathlib.Path({str(addr_file)!r}).write_text(ctx.address_info["address"])
        time.sleep(600)
    """)], env=env)
    try:
        for _ in range(120):
            if addr_file.exists() and addr_file.read_text():
                break
            time.sleep(0.5)
        foreign_addr = addr_file.read_text()
        out = subprocess.run([sys.executable, "-c", textwrap.dedent("""
            import ray
            from bhaskera.launcher.ray_utils import start_or_join_ray
            ctx = start_or_join_ray(num_cpus=1)
            print(ctx.address_info["address"])
            ray.shutdown()
        """)], env=env, capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-2000:]
        ours = out.stdout.strip().splitlines()[-1]
        assert ours != foreign_addr                       # did not attach to the foreign cluster
        assert foreign.poll() is None                     # foreign job still running
        check = subprocess.run([sys.executable, "-c", textwrap.dedent(f"""
            import os, ray
            from bhaskera.launcher.ray_utils import start_or_join_ray
            os.environ["RAY_ADDRESS"] = {foreign_addr!r}
            start_or_join_ray()                       # join path (handles token auth)
            print(ray.cluster_resources()["CPU"])
        """)], env=env, capture_output=True, text=True, timeout=120)
        assert check.returncode == 0, check.stderr[-2000:]  # and its cluster still answers
    finally:
        foreign.terminate()
        foreign.wait(timeout=60)


def test_dashboard_never_targets_an_unrelated_process():
    from bhaskera.launcher.dashboard import _pid_alive
    assert not _pid_alive(os.getpid())                    # alive, but not an MLflow UI
    assert not _pid_alive(2 ** 22 + 12345)                # no such process
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "mlflow", "ui"])
    try:
        time.sleep(0.5)
        assert _pid_alive(p.pid)                          # ours: same user, mlflow command line
    finally:
        p.kill()
