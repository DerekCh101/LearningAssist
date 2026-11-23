"""Shared-password gate and request throttling for non-local use.

Default behaviour is unchanged: when the app is bound to 127.0.0.1 the browser
on this machine is trusted and nothing is asked for.

The moment the server is reachable from elsewhere (``HOST=0.0.0.0``,
``./start.sh --tunnel``, a Cloudflare tunnel), ``start.sh`` runs with
``LA_PUBLIC=true`` and this module turns on:

* a signed-cookie login page guarded by one shared password, and
* a limit on AI generation requests, so a shared link cannot burn a key.

Refusing to start without ``LA_SHARED_PASSWORD`` is deliberate: an open, keyless
endpoint is how the key leaked in the first place.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from starlette.middleware.base import BaseHTTPMiddleware

COOKIE_NAME = "la_session"
LOGIN_PATH = "/login"
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

# Paths a logged-out visitor may still reach: the login form itself, the health
# check used by launchers, and static styling for the login page.
PUBLIC_EXACT = {LOGIN_PATH, "/api/health"}
PUBLIC_PREFIXES = ("/static/",)

_MAX_ATTEMPTS = 8
_ATTEMPT_WINDOW = 300.0


def is_public() -> bool:
    return os.environ.get("LA_PUBLIC", "").strip().lower() in {"1", "true", "yes", "on"}


def shared_password() -> str:
    """The shared password, or '' when the app is running locally."""
    if not is_public():
        return ""
    return os.environ.get("LA_SHARED_PASSWORD", "")


def _signing_key(data_dir: Path) -> str:
    """Per-machine secret used to sign the session cookie.

    Kept on disk rather than in the environment so a session survives a restart,
    and so the password itself is never stored in the cookie.
    """
    override = os.environ.get("LA_SECRET_KEY", "").strip()
    if override:
        return override
    path = data_dir / "secret.key"
    try:
        if path.exists():
            value = path.read_text(encoding="utf-8").strip()
            if value:
                return value
    except OSError:
        pass
    value = secrets.token_urlsafe(32)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value, encoding="utf-8")
        os.chmod(path, 0o600)
    except OSError:  # pragma: no cover - platform dependent
        pass
    return value


def _token(key: str) -> str:
    digest = hmac.new(key.encode(), b"learningassist-session", hashlib.sha256).digest()
    return hmac.new(key.encode(), digest, hashlib.sha256).hexdigest()


def session_token(data_dir: Path) -> str:
    return _token(_signing_key(data_dir))


def password_matches(candidate: str, expected: str) -> bool:
    if not expected:
        return False
    return hmac.compare_digest(candidate.encode(), expected.encode())


def _is_public_path(path: str) -> bool:
    if path in PUBLIC_EXACT:
        return True
    return any(path.startswith(prefix) for prefix in PUBLIC_PREFIXES)


class LoginThrottle:
    """Slow down password guessing from one client."""

    def __init__(self, attempts: int = _MAX_ATTEMPTS, window: float = _ATTEMPT_WINDOW) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._attempts = attempts
        self._window = window

    def blocked(self, client: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        hits = self._hits[client]
        while hits and now - hits[0] > self._window:
            hits.popleft()
        return len(hits) >= self._attempts

    def record(self, client: str, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self._hits[client].append(now)

    def reset(self, client: str) -> None:
        self._hits.pop(client, None)


class GenerateLimiter:
    """Cap AI generation per hour so a shared link cannot run up a bill."""

    def __init__(self, per_hour: int = 12, window: float = 3600.0) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self.per_hour = per_hour
        self._window = window

    def allow(self, client: str, now: float | None = None) -> bool:
        if self.per_hour <= 0:
            return True
        now = time.monotonic() if now is None else now
        hits = self._hits[client]
        while hits and now - hits[0] > self._window:
            hits.popleft()
        if len(hits) >= self.per_hour:
            return False
        hits.append(now)
        return True


LOGIN_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LearningAssist · sign in</title>
<style>
 body{{font:16px/1.5 system-ui,sans-serif;background:#f6f5f2;color:#232323;
      display:grid;place-items:center;min-height:100vh;margin:0}}
 form{{background:#fff;padding:2rem;border-radius:14px;max-width:22rem;width:100%;
      box-shadow:0 10px 30px rgba(0,0,0,.08)}}
 h1{{font-size:1.15rem;margin:0 0 .3rem}}
 p{{color:#666;font-size:.9rem;margin:.2rem 0 1.2rem}}
 input{{width:100%;box-sizing:border-box;padding:.6rem;border:1px solid #ccc;
        border-radius:8px;font-size:1rem}}
 button{{width:100%;margin-top:.8rem;padding:.65rem;border:0;border-radius:8px;
         background:#2f6f4f;color:#fff;font-size:1rem;cursor:pointer}}
 .err{{color:#a33;font-size:.9rem;margin-top:.8rem;min-height:1.2em}}
</style></head><body>
<form method="post" action="{action}">
  <h1>LearningAssist</h1>
  <p>This deck is shared privately. Enter the password you were given.</p>
  <label>Password
    <input type="password" name="password" autofocus required autocomplete="current-password">
  </label>
  <input type="hidden" name="next" value="{next}">
  <button type="submit">Open</button>
  <p class="err">{error}</p>
</form></body></html>"""


def login_page(action: str, next_url: str = "/", error: str = "") -> HTMLResponse:
    return HTMLResponse(
        LOGIN_HTML.format(
            action=action,
            next=next_url.replace('"', "%22"),
            error=error,
        ),
        status_code=401 if error else 200,
    )


def clear_login_cookies(response):
    response.delete_cookie(COOKIE_NAME, path="/")
    return response


def set_session_cookie(response, token: str, secure: bool = True):
    """Store the session cookie.

    ``secure`` must be False when the browser is talking plain http (a LAN
    address, or ``http://127.0.0.1``), because browsers refuse a Secure cookie
    on http: the login would appear to succeed and then bounce straight back to
    the password page. A tunnel serves https, so it keeps the stricter flag.
    """
    response.set_cookie(
        COOKIE_NAME,
        token,
        httponly=True,
        samesite="lax",
        secure=secure,
        max_age=60 * 60 * 12,
        path="/",
    )
    return response


def is_https(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if proto:
        return proto == "https"
    return request.url.scheme == "https"


def redirect_to_login(next_url: str = "/") -> RedirectResponse:
    return RedirectResponse(f"{LOGIN_PATH}?next={next_url}", status_code=303)


def client_id(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _form_value(body: str, field: str) -> str:
    from urllib.parse import parse_qs

    values = parse_qs(body, keep_blank_values=True).get(field)
    return values[0] if values else ""


def install(app, data_dir: Path) -> bool:
    """Attach the gate when a shared password is configured.

    Returns True when protection is active. Raises when the app is exposed
    publicly without a password, because silently staying open is the bug.
    """
    if not is_public():
        return False
    password = shared_password()
    if not password:
        raise RuntimeError(
            "The app is being shared on the network but LA_SHARED_PASSWORD is not set. "
            "Start it with ./start.sh --tunnel (which creates one) instead of exposing "
            "it directly."
        )

    token = session_token(data_dir)
    throttle = LoginThrottle()
    limiter = GenerateLimiter(per_hour=int(os.environ.get("LA_GENERATE_PER_HOUR", "12")))

    def logged_in(request: Request) -> bool:
        return hmac.compare_digest(request.cookies.get(COOKIE_NAME, ""), token)

    class SharedGate(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            path = request.url.path

            if path == LOGIN_PATH and request.method == "GET":
                wanted = _form_value(request.url.query, "next") or "/"
                if logged_in(request):
                    return RedirectResponse(wanted, status_code=303)
                return login_page(LOGIN_PATH, wanted)

            if path == LOGIN_PATH and request.method == "POST":
                who = client_id(request)
                if throttle.blocked(who):
                    return login_page(LOGIN_PATH, "/", "Too many tries. Wait five minutes.")
                body = (await request.body()).decode("utf-8", "replace")
                next_url = _form_value(body, "next") or "/"
                if not next_url.startswith("/") or next_url.startswith("//"):
                    next_url = "/"
                if password_matches(_form_value(body, "password"), password):
                    throttle.reset(who)
                    return set_session_cookie(
                        RedirectResponse(next_url, status_code=303), token, secure=is_https(request)
                    )
                throttle.record(who)
                return login_page(LOGIN_PATH, next_url, "That password is not right.")

            if _is_public_path(path):
                return await call_next(request)

            if not logged_in(request):
                if path.startswith("/api/"):
                    return JSONResponse({"detail": "Please sign in first."}, status_code=401)
                return redirect_to_login(path)

            if (
                path.endswith("/generate")
                and request.method in UNSAFE_METHODS
                and not limiter.allow(client_id(request))
            ):
                return JSONResponse(
                    {"detail": "This shared demo has made too many AI requests. Try later."},
                    status_code=429,
                )

            return await call_next(request)

    app.add_middleware(SharedGate)
    return True
