import argparse
import base64
import json
import os
import threading
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path
from typing import Any, override

import httpx
from e2b import Sandbox, Template, default_build_logger
from e2b.api import ApiClient
from harbor.environments.e2b import E2BEnvironment

from umr_gym.adapter import REPO

CONFIG_PATH = Path(os.environ.get("E2B_LOGIN_CONFIG", "~/.e2b/config.json")).expanduser()
# Same proper-lockfile settings as the e2b CLI, so the two never refresh the same refresh token at once.
LOCK_STALE_SEC = 30
LOCK_TIMEOUT_SEC = 45
REFRESH_TIMEOUT_SEC = 15
REFRESH_SKEW_SEC = 120


def token_exp(token: str) -> int:
    payload = token.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["exp"]


@contextmanager
def config_lock(path: Path):
    """The CLI's lock on config.json: a `<file>.lock` directory, taken over once its mtime is 30 s old."""
    lock = Path(f"{path}.lock")
    deadline = time.monotonic() + LOCK_TIMEOUT_SEC
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE_SEC:
                    lock.rmdir()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"{lock} is held by another e2b process; delete it if none is running")
            time.sleep(0.2)
    try:
        yield
    finally:
        lock.rmdir()


class Login:
    """OAuth tokens of `e2b auth login`, refreshed before expiry with the CLI's own protocol."""

    def __init__(self, path: Path = CONFIG_PATH):
        self.path = path
        self.mutex = threading.Lock()
        self.config = self.read()

    def read(self) -> dict[str, Any]:
        if not self.path.exists():
            raise RuntimeError(f"{self.path} not found; run `e2b auth login`")
        return json.loads(self.path.read_text())

    @staticmethod
    def fresh(config: dict[str, Any]) -> bool:
        return token_exp(config["tokens"]["access_token"]) - time.time() > REFRESH_SKEW_SEC

    def refresh(self, config: dict[str, Any]) -> dict[str, Any]:
        oauth, tokens = config["oauth"], config["tokens"]
        response = httpx.post(oauth["token_endpoint"], timeout=REFRESH_TIMEOUT_SEC,
                              data={"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"],
                                    "client_id": oauth["client_id"]})
        if response.status_code != 200:
            error = response.json().get("error", "unknown") if response.content else "unknown"
            raise RuntimeError(f"E2B token refresh failed ({response.status_code}, {error}); run `e2b auth login`")
        body = response.json()
        updated = {**config, "tokens": {"access_token": body["access_token"],
                                        "refresh_token": body.get("refresh_token") or tokens["refresh_token"]}}
        # As the CLI does: write a 0600 temp file, then replace atomically.
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as handle:
            json.dump(updated, handle, indent=2)
        tmp.replace(self.path)
        return updated

    def headers(self) -> dict[str, str]:
        with self.mutex:
            if not self.fresh(self.config):
                with config_lock(self.path):
                    # Another process, or the CLI, may have refreshed already.
                    self.config = self.read()
                    if not self.fresh(self.config):
                        self.config = self.refresh(self.config)
            return {"Authorization": f"Bearer {self.config['tokens']['access_token']}",
                    "X-Team-ID": self.config["projectId"]}


_login: Login | None = None
_install_lock = threading.Lock()


def install() -> Login:
    """Sign every E2B REST request that has no API key with the current login token."""
    global _login
    with _install_lock:
        if _login is not None:
            return _login
        login = Login()
        domain = login.config["projectDomain"]
        if os.environ.setdefault("E2B_DOMAIN", domain) != domain:
            raise RuntimeError(f"E2B_DOMAIN={os.environ['E2B_DOMAIN']} but the login's project is on {domain}")
        original = ApiClient.__init__

        # The SDK builds a new ApiClient for every REST call, so a sandbox that outlives one token still
        # gets a valid token when it is killed.
        def init(self, config, *args, **kwargs):
            if not config.api_key:
                config.headers = {**config.headers, **login.headers()}
            original(self, config, *args, **kwargs)

        ApiClient.__init__ = init
        _login = login
        return login


class LoginE2BEnvironment(E2BEnvironment):
    """Harbor's E2B environment that falls back to the `e2b auth login` session when E2B_API_KEY is unset."""

    @classmethod
    @override
    def preflight(cls, kwargs: dict[str, Any] | None = None) -> None:
        if os.environ.get("E2B_API_KEY"):
            return super().preflight(kwargs)
        super(E2BEnvironment, cls).preflight(kwargs)
        install().headers()

    def __init__(self, *args, **kwargs):
        if not os.environ.get("E2B_API_KEY"):
            install()
        super().__init__(*args, **kwargs)


def check() -> None:
    """Read-only check that the login reaches the E2B API."""
    running = Sandbox.list().next_items()
    print(f"login accepted on api.{os.environ['E2B_DOMAIN']}, {len(running)} running sandboxes")


def base_image_ref() -> str:
    version = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["version"]
    return f"umr-gym-base:{version}"


def build_template(name: str, cpus: int, memory_mb: int) -> None:
    """Build docker/umr-gym/Dockerfile as an E2B template, then smoke-test one sandbox from it."""
    template = Template(file_context_path=REPO).from_dockerfile(str(REPO / "docker" / "umr-gym" / "Dockerfile"))
    info = Template.build(template, name, cpu_count=cpus, memory_mb=memory_mb, on_build_logs=default_build_logger())
    print(f"built {name}: template {info.template_id}, build {info.build_id}", flush=True)
    sandbox = Sandbox.create(name, timeout=300, allow_internet_access=False)
    try:
        result = sandbox.commands.run(
            "whoami && pwd && python -c 'from umr import VERSIONS; import mechprover.env.verifier; "
            "print(\"executor\", sorted(VERSIONS))' && umr --help > /dev/null && echo umr ok")
        print(result.stdout.strip())
    finally:
        sandbox.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="E2B through the `e2b auth login` session.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Read-only check that the login reaches the E2B API.")
    build = commands.add_parser("build-template", help="Build the UMR-Gym base image as an E2B template.")
    build.add_argument("--name", default=base_image_ref(), help="Template name:tag (default: the Docker tag).")
    build.add_argument("--cpus", type=int, default=1)
    build.add_argument("--memory-mb", type=int, default=2048)
    args = parser.parse_args()
    if not os.environ.get("E2B_API_KEY"):
        install()
    if args.command == "check":
        check()
    else:
        build_template(args.name, args.cpus, args.memory_mb)


if __name__ == "__main__":
    main()
