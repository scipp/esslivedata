# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
"""A shared password, asked for once after the OAuth login.

OAuth admits every employee, and every open session costs the server real time. If
``LIVEDATA_DASHBOARD_PASSWORD`` is set, the dashboard also asks for a password that the
instrument team hands out, which keeps the number of people watching small. Without it
there is no password. Once the provider can tell who belongs to an instrument, a check
of that replaces this module.

The password is asked for once per browser and user: a signed cookie carries the OAuth
username, so it is useless to another user. It is signed with a key derived from the
cookie secret and the password, so changing the password invalidates every cookie. The
cookie lasts much longer than the OAuth login (one day by default), so the hutch
computer asks again only after a month or a password change. Open sessions are not
checked again, but changing the password needs a restart, which ends them.
"""

import hmac
import os
from urllib.parse import urlencode, urlsplit

import panel as pn
import structlog
from bokeh.server.views.auth_request_handler import AuthRequestHandler
from tornado.escape import xhtml_escape
from tornado.web import (
    HTTPError,
    authenticated,
    create_signed_value,
    decode_signed_value,
)

logger = structlog.get_logger(__name__)

#: Path of the password form, relative to the dashboard app (served at the root).
UNLOCK_PATH = 'unlock'
_COOKIE = 'livedata-unlock'
_COOKIE_DAYS = 30


def configure_password_gate(oauth_provider: str | None) -> list[tuple]:
    """Enable the password if ``LIVEDATA_DASHBOARD_PASSWORD`` is set.

    Parameters
    ----------
    oauth_provider:
        The provider from :py:func:`~.auth.configure_auth`.

    Returns
    -------
    :
        The routes to add to ``pn.serve``, none if there is no password.

    Raises
    ------
    ValueError
        If a password is set without OAuth, as it would protect nothing.
    """
    password = os.environ.get('LIVEDATA_DASHBOARD_PASSWORD')
    if not password:
        logger.info("No dashboard password configured.")
        return []
    if oauth_provider is None:
        raise ValueError("LIVEDATA_DASHBOARD_PASSWORD is set, but OAuth login is not.")
    gate = PasswordGate(password)
    pn.config.authorize_callback = gate.authorize
    logger.info("Dashboard password enabled.")
    return [(f'/{UNLOCK_PATH}', UnlockHandler, {'gate': gate})]


class PasswordGate:
    """Checks the password and the unlock cookie."""

    def __init__(self, password: str) -> None:
        self._password = password.encode()
        self._key = f'{pn.config.cookie_secret}:{password}'

    def authorize(self, user_info: dict | None, path: str) -> bool | str:
        """Admit users who entered the password, and send the others to the form.

        Panel calls this for the page, its scripts and its websocket, before it
        creates a session. It follows the returned URL for the page only; elsewhere a
        URL denies access.
        """
        raw = pn.state.cookies.get(_COOKIE)
        user = raw and decode_signed_value(
            self._key, _COOKIE, raw, max_age_days=_COOKIE_DAYS
        )
        if user and user.decode() == pn.state.user:
            return True
        # The query string selects the layout and tab, so it must survive the detour.
        query = urlencode(pn.state.session_args, doseq=True)
        next_url = f'{path}?{query}' if query else path
        return f'/{UNLOCK_PATH}?{urlencode({"next": next_url})}'

    def matches(self, password: str) -> bool:
        return hmac.compare_digest(password.encode(), self._password)

    def unlock_cookie(self, user: str) -> bytes:
        return create_signed_value(self._key, _COOKIE, user)


class UnlockHandler(AuthRequestHandler):
    """Serves the password form and, given the password, sets the unlock cookie.

    Only for users logged in through OAuth. Bokeh's base class looks the user up from
    Panel's login cookie.
    """

    def initialize(self, gate: PasswordGate) -> None:
        self._gate = gate

    @authenticated
    def get(self) -> None:
        self._write_form(self._next_url(), failed=False)

    @authenticated
    def post(self) -> None:
        next_url = self._next_url()
        if not self._gate.matches(self.get_body_argument('password', '')):
            logger.warning("Wrong dashboard password.", user=self.current_user)
            self.set_status(403)
            self._write_form(next_url, failed=True)
            return
        self.set_cookie(
            _COOKIE,
            self._gate.unlock_cookie(self.current_user),
            expires_days=_COOKIE_DAYS,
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
            _PAGE.format(path=UNLOCK_PATH, next=xhtml_escape(next_url), error=error)
        )


_PAGE = """<!doctype html>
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
