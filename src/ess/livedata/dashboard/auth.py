# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""Dashboard login configuration, from environment variables.

See ``docs/user-guide/deployment.md``. The dashboard uses ``pn.serve``, which unlike
``panel serve`` installs no login unless passed the provider, never enables encryption
of the tokens stored in cookies, and validates nothing. :py:func:`configure_auth` makes
up for this, and fails at startup rather than serve an unprotected dashboard by mistake.

After the OAuth login, which admits every employee, the dashboard asks for a password
the instrument team hands out (:py:func:`is_unlocked`, :py:class:`UnlockHandler`).
Every open session costs the server real time, so this keeps the number of people
watching small. The password is asked for once per browser and user: a signed cookie
carries the OAuth username, so it is useless to another user. It is signed with a key
derived from the cookie secret and the password, so changing the password invalidates
every cookie. The cookie lasts much longer than the OAuth login (one day by default),
so the hutch computer asks again only after a month or a password change. Open
sessions are not checked again, but changing the password needs a restart, which ends
them.

Panel requests the token with Tornado's HTTP client. Its default implementation ignores
``HTTPS_PROXY``, so on hosts that reach the provider only through a proxy the login
times out. :py:func:`configure_auth` switches it to the libcurl-based client, which
honours the proxy variables.
"""

import hmac
import json
import os
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import panel as pn
import structlog
from bokeh.server.views.auth_request_handler import AuthRequestHandler
from cryptography.fernet import Fernet
from tornado.escape import xhtml_escape
from tornado.httpclient import AsyncHTTPClient
from tornado.web import (
    HTTPError,
    authenticated,
    create_signed_value,
    decode_signed_value,
)

logger = structlog.get_logger(__name__)

_ENDPOINTS = {
    'PANEL_OAUTH_AUTHORIZE_URL': 'authorization_endpoint',
    'PANEL_OAUTH_TOKEN_URL': 'token_endpoint',
    'PANEL_OAUTH_USER_URL': 'userinfo_endpoint',
}
_REQUIRED_VARS = (
    'PANEL_OAUTH_KEY',
    'PANEL_OAUTH_SECRET',
    'PANEL_OAUTH_REDIRECT_URI',
    'PANEL_OAUTH_JWT_USER',
    'PANEL_OAUTH_ENCRYPTION',
    'PANEL_COOKIE_SECRET',
    *_ENDPOINTS,
)

#: Path of the password form, relative to the dashboard app (served at the root).
UNLOCK_PATH = 'unlock'
_UNLOCK_COOKIE = 'livedata-unlock'
_UNLOCK_DAYS = 30
# A constant for now, so the gate can be tried without changing the deployment.
_PASSWORD = 'CHANGE-ME'  # noqa: S105


def configure_auth() -> str | None:
    """Validate the login configuration and enable token encryption.

    Returns
    -------
    :
        The OAuth provider to pass to ``pn.serve``, or None if no login is
        configured, in which case the dashboard is open to anyone who can reach it.

    Raises
    ------
    ValueError
        If the configuration is incomplete. Names variables, never their values.
    """
    provider = pn.config.oauth_provider
    if provider is None:
        if os.environ.get('LIVEDATA_REQUIRE_LOGIN'):
            raise ValueError("Login required, but PANEL_OAUTH_PROVIDER is not set.")
        if os.environ.get('PANEL_OAUTH_KEY') or os.environ.get('PANEL_OAUTH_SECRET'):
            raise ValueError("OAuth client set without PANEL_OAUTH_PROVIDER: no login.")
        logger.warning("No OAuth provider configured: dashboard login is disabled.")
        return None

    if url := os.environ.get('LIVEDATA_OAUTH_DISCOVERY_URL'):
        _load_endpoints(url)
    if missing := [var for var in _REQUIRED_VARS if not os.environ.get(var)]:
        raise ValueError(f"OAuth login requires {', '.join(missing)} to be set.")
    origins = os.environ.get('BOKEH_ALLOW_WS_ORIGIN', '').split(',')
    if '*' in (origin.strip() for origin in origins):
        raise ValueError("Set BOKEH_ALLOW_WS_ORIGIN to the dashboard's host, not '*'.")

    pn.state.encryption = Fernet(os.environ['PANEL_OAUTH_ENCRYPTION'])
    pn.config.authorize_callback = is_unlocked
    AsyncHTTPClient.configure('tornado.curl_httpclient.CurlAsyncHTTPClient')
    logger.info("Dashboard login enabled.", provider=provider)
    return provider


def get_login_endpoint() -> str | None:
    """Return the path of the redirect URI, where Panel must serve its login route."""
    path = urlsplit(pn.config.oauth_redirect_uri or '').path
    return path.rstrip('/') or None


def is_unlocked(user_info: dict | None, path: str) -> bool | str:
    """Admit users who entered the password, and send the others to the form.

    Panel calls this for the page, its scripts and its websocket, before it creates
    a session. It follows the returned URL for the page only; elsewhere a URL denies
    access.
    """
    raw = pn.state.cookies.get(_UNLOCK_COOKIE)
    user = raw and decode_signed_value(
        _unlock_key(), _UNLOCK_COOKIE, raw, max_age_days=_UNLOCK_DAYS
    )
    if user and user.decode() == pn.state.user:
        return True
    # The query string selects the layout and tab, so it must survive the detour.
    query = urlencode(pn.state.session_args, doseq=True)
    next_url = f'{path}?{query}' if query else path
    return f'/{UNLOCK_PATH}?{urlencode({"next": next_url})}'


class UnlockHandler(AuthRequestHandler):
    """Serves the password form and, given the password, sets the unlock cookie.

    Only for users logged in through OAuth. Bokeh's base class looks the user up from
    Panel's login cookie.
    """

    @authenticated
    def get(self) -> None:
        self._write_form(self._next_url(), failed=False)

    @authenticated
    def post(self) -> None:
        next_url = self._next_url()
        password = self.get_body_argument('password', '').encode()
        if not hmac.compare_digest(password, _PASSWORD.encode()):
            logger.warning("Wrong dashboard password.", user=self.current_user)
            self.set_status(403)
            self._write_form(next_url, failed=True)
            return
        self.set_cookie(
            _UNLOCK_COOKIE,
            create_signed_value(_unlock_key(), _UNLOCK_COOKIE, self.current_user),
            expires_days=_UNLOCK_DAYS,
            httponly=True,
            samesite='Lax',
            secure=self.request.protocol == 'https',
        )
        logger.info("Dashboard unlocked.", user=self.current_user)
        self.redirect(next_url)

    def _next_url(self) -> str:
        """The dashboard URL to return to, only if it is on this server."""
        next_url = self.get_argument('next', '/')
        parts = urlsplit(next_url)
        # Browsers read a backslash as a slash, so '/\host' would leave the site.
        if parts.scheme or parts.netloc or '\\' in next_url or next_url[:1] != '/':
            raise HTTPError(400, "Invalid next URL")
        return next_url

    def _write_form(self, next_url: str, *, failed: bool) -> None:
        error = '<p class="error">Wrong password.</p>' if failed else ''
        self.set_header('Content-Type', 'text/html; charset=utf-8')
        self.set_header('Cache-Control', 'no-store')
        self.write(
            _UNLOCK_PAGE.format(
                path=UNLOCK_PATH, next=xhtml_escape(next_url), error=error
            )
        )


def _unlock_key() -> str:
    return f'{pn.config.cookie_secret}:{_PASSWORD}'


_UNLOCK_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ESSlivedata - password</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 3em auto; max-width: 40em;
         padding: 0 16px; line-height: 1.5; }}
  .error {{ color: #b00020; }}
</style>
</head>
<body>
<form method="post" action="{path}">
<p><label for="password">This dashboard needs a password, which the instrument
team hands out.</label></p>
{error}
<input type="hidden" name="next" value="{next}">
<p><input type="password" id="password" name="password"
  autocomplete="current-password" autofocus required>
<button type="submit">Open dashboard</button></p>
</form>
</body>
</html>
"""


def _load_endpoints(discovery_url: str) -> None:
    """Fill in endpoints not set explicitly, as Panel cannot read discovery itself."""
    # PING rejects Python's default User-Agent with 403 Forbidden.
    request = Request(discovery_url, headers={'User-Agent': 'esslivedata'})  # noqa: S310
    with urlopen(request, timeout=10) as response:  # noqa: S310
        document = json.load(response)
    for var, field in _ENDPOINTS.items():
        if not os.environ.get(var):
            os.environ[var] = document[field]
