"""
bhaskera.launcher.ray_utils
===========================
How every Bhaskera command gets a Ray runtime — safely on shared machines.

Rules:

* **Join only what you ask for.** If ``RAY_ADDRESS`` is set (multi-machine
  clusters, SLURM via ``scripts/submit.sh``), connect to exactly that
  cluster. Otherwise start a **private** local instance
  (``ray.init(address="local")``) — never auto-attach to some other Ray
  cluster that happens to be registered on the machine (``ray.init()``
  with no address does that, and would run our work inside someone
  else's cluster).
* **Never stop what we did not start.** Bhaskera does not call
  ``ray stop`` and never kills Ray processes; ``ray.shutdown()`` only tears
  down the instance this process started (or disconnects from a joined one).
* **No port collisions.** Dashboard / metrics ports from the config are used
  when free; if another process holds them, a free port is chosen and
  logged instead of failing or colliding.
* After starting, ``RAY_ADDRESS`` points at our instance so helper processes
  Ray Train spawns later join it rather than guessing.
* Joining a cluster that uses Ray's token authentication works without extra
  settings when the token is available (see ``_enable_token_auth_if_available``).
"""
from __future__ import annotations

import logging
import os
import socket
from typing import Optional

logger = logging.getLogger(__name__)


def _port_free(port: int, host: str = "0.0.0.0") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def available_port(preferred: Optional[int], host: str = "0.0.0.0", what: str = "port") -> Optional[int]:
    """``preferred`` if it can be bound, otherwise an OS-assigned free port (logged)."""
    if preferred is None:
        return None
    if _port_free(preferred, host):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        port = s.getsockname()[1]
    logger.warning(f"{what} {preferred} is in use on this machine (another Ray instance?) — using {port}")
    return port


def _enable_token_auth_if_available() -> None:
    """
    Recent Ray versions start clusters with token authentication, and a client
    must opt in with ``RAY_AUTH_MODE=token`` to present its token. When joining
    a cluster and a token is available (``RAY_AUTH_TOKEN``,
    ``RAY_AUTH_TOKEN_PATH`` or Ray's default ``~/.ray/auth_token``), opt in —
    unless the user already chose a mode.
    """
    if os.environ.get("RAY_AUTH_MODE"):
        return
    try:   # Ray's own switch: enables token auth in this process iff a token exists
        from ray._private.authentication.authentication_token_setup import (
            maybe_enable_token_auth_if_token_available,
        )
    except ImportError:        # Ray without token authentication
        return
    if maybe_enable_token_auth_if_token_available(warn_if_disabled=False):
        logger.info("Ray auth token found — joining with token authentication")


def start_or_join_ray(*, num_cpus: Optional[int] = None, num_gpus: Optional[int] = None,
                      include_dashboard: bool = False, dashboard_host: str = "127.0.0.1",
                      dashboard_port: Optional[int] = None, metrics_export_port: Optional[int] = None):
    """Join ``RAY_ADDRESS`` if set, else start a private local Ray instance. Returns the RayContext."""
    import ray
    if ray.is_initialized():
        return None
    address = os.environ.get("RAY_ADDRESS")
    if address:
        _enable_token_auth_if_available()
        logger.info(f"Joining the Ray cluster at {address} (RAY_ADDRESS)")
        return ray.init(address=address)

    kwargs: dict = {"address": "local", "include_dashboard": include_dashboard}
    if num_cpus is not None:
        kwargs["num_cpus"] = num_cpus
    if num_gpus is not None:
        kwargs["num_gpus"] = num_gpus
    if include_dashboard:
        kwargs["dashboard_host"] = dashboard_host
        port = available_port(dashboard_port, dashboard_host, "Ray dashboard port")
        if port is not None:
            kwargs["dashboard_port"] = port
    mport = available_port(metrics_export_port, "0.0.0.0", "Ray metrics export port")
    if mport is not None:
        kwargs["_metrics_export_port"] = mport
    for var in ("RAY_HEAD_SERVICE_HOST", "RAY_HEAD_SERVICE_PORT"):
        os.environ.pop(var, None)
    # Starting a private instance can time out on a busy machine (several
    # jobs starting at once, slow shared filesystems): retry a few times.
    attempts = int(os.environ.get("BHASKERA_RAY_START_ATTEMPTS", "3"))
    for attempt in range(1, attempts + 1):
        try:
            ctx = ray.init(**kwargs)
            break
        except Exception as e:
            ray.shutdown()
            if attempt == attempts:
                raise
            logger.warning(f"Ray startup failed ({type(e).__name__}: {str(e)[:120]}); "
                           f"retrying ({attempt}/{attempts - 1})")
            import time
            time.sleep(5 * attempt)
    os.environ["RAY_ADDRESS"] = ctx.address_info["address"]
    logger.info(f"Started a private Ray instance at {ctx.address_info['address']}"
                + (f" (dashboard: {ctx.dashboard_url})" if include_dashboard and ctx.dashboard_url else ""))
    return ctx
