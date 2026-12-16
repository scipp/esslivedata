# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import asyncio
import os
import socket
from collections.abc import Awaitable, Callable
from http.cookies import SimpleCookie
from typing import Any
from urllib.parse import urlencode

import panel as pn
import pytest
from panel.io.server import get_server
from tornado.httpclient import AsyncHTTPClient, HTTPResponse
from tornado.web import create_signed_value

from ess.livedata.dashboard.password_gate import configure_password_gate

PASSWORD = 'instrument-team-password'  # noqa: S105


class Browser:
    """Requests to a running dashboard, keeping the cookies the server sets.

    Starts out logged in as ``user``: it holds the cookie Panel sets after the OAuth
    login, so no provider is needed.
    """

    def __init__(self, port: int, user: str, cookie_secret: str) -> None:
        self.base = f'http://127.0.0.1:{port}'
        self.cookies = {
            'user': create_signed_value(cookie_secret, 'user', user).decode()
        }

    async def get(self, path: str) -> HTTPResponse:
        return await self._fetch(path, method='GET')

    async def unlock(self, password: str, next_url: str = '/') -> HTTPResponse:
        body = urlencode({'password': password, 'next': next_url})
        return await self._fetch('/unlock', method='POST', body=body)

    async def _fetch(self, path: str, **kwargs: Any) -> HTTPResponse:
        cookie = '; '.join(f'{name}={value}' for name, value in self.cookies.items())
        response = await AsyncHTTPClient(force_instance=True).fetch(
            self.base + path,
            headers={'Cookie': cookie},
            follow_redirects=False,
            raise_error=False,
            **kwargs,
        )
        for header in response.headers.get_list('Set-Cookie'):
            for name, morsel in SimpleCookie(header).items():
                self.cookies[name] = morsel.value
        return response


Scenario = Callable[[Callable[[str], Browser]], Awaitable[None]]


@pytest.fixture
def password_env(oauth_env: dict[str, str]) -> None:
    os.environ['LIVEDATA_DASHBOARD_PASSWORD'] = PASSWORD


@pytest.fixture
def run_dashboard(
    password_env: None, oauth_env: dict[str, str], serve_kwargs: dict[str, Any]
) -> Callable[[Scenario], None]:
    """Serve a stand-in page with the dashboard's login, and run a scenario on it."""

    def run(scenario: Scenario) -> None:
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        secret = oauth_env['PANEL_COOKIE_SECRET']

        async def main() -> None:
            kwargs = {**serve_kwargs, 'port': port, 'start': False, 'show': False}
            server = get_server(lambda: pn.pane.Markdown('dashboard'), **kwargs)
            server.start()
            try:
                await scenario(lambda user: Browser(port, user, secret))
            finally:
                server.stop()

        asyncio.run(main())

    return run


def test_no_password_means_no_gate(serve_kwargs: dict[str, Any]) -> None:
    assert pn.config.authorize_callback is None
    assert [route[0] for route in serve_kwargs['extra_patterns']] == ['/session-paused']


def test_password_without_oauth_refuses_to_start(clean_auth_state: None) -> None:
    """It would protect nothing."""
    os.environ['LIVEDATA_DASHBOARD_PASSWORD'] = PASSWORD
    with pytest.raises(ValueError, match='OAuth'):
        configure_password_gate(None)


def test_logged_in_user_is_sent_to_the_password_form(run_dashboard) -> None:
    async def scenario(browser) -> None:
        response = await browser('alice').get('/?layout=phone')
        assert response.code == 302
        assert response.headers['Location'] == (
            '/unlock?' + urlencode({'next': '/?layout=phone'})
        )

    run_dashboard(scenario)


def test_websocket_and_scripts_are_refused_before_unlock(run_dashboard) -> None:
    """Skipping the page must not open a session either."""

    async def scenario(browser) -> None:
        alice = browser('alice')
        assert (await alice.get('/ws')).code == 403
        assert (await alice.get('/autoload.js?bokeh-autoload-element=x')).code == 403

    run_dashboard(scenario)


def test_password_form_requires_oauth_login(run_dashboard) -> None:
    async def scenario(browser) -> None:
        anonymous = browser('alice')
        anonymous.cookies.clear()
        response = await anonymous.get('/unlock?next=/')
        assert response.code == 302
        assert response.headers['Location'].startswith('/oauth-redirect')
        assert (await anonymous.unlock(PASSWORD)).code == 403

    run_dashboard(scenario)


def test_wrong_password_keeps_dashboard_locked(run_dashboard) -> None:
    async def scenario(browser) -> None:
        alice = browser('alice')
        response = await alice.unlock('wrong')
        assert response.code == 403
        assert b'Wrong password' in response.body
        assert (await alice.get('/')).code == 302

    run_dashboard(scenario)


def test_password_unlocks_and_returns_to_the_dashboard_url(run_dashboard) -> None:
    async def scenario(browser) -> None:
        alice = browser('alice')
        response = await alice.unlock(PASSWORD, next_url='/?layout=phone')
        assert response.code == 302
        assert response.headers['Location'] == '/?layout=phone'
        response = await alice.get('/?layout=phone')
        assert response.code == 200
        assert b'bokeh' in response.body

    run_dashboard(scenario)


def test_unlock_does_not_carry_over_to_another_user(run_dashboard) -> None:
    """The unlock cookie survives logout, so the next user on the browser must not
    inherit it."""

    async def scenario(browser) -> None:
        alice = browser('alice')
        await alice.unlock(PASSWORD)
        bob = browser('bob')
        bob.cookies['livedata-unlock'] = alice.cookies['livedata-unlock']
        assert (await bob.get('/')).code == 302

    run_dashboard(scenario)


@pytest.mark.parametrize(
    'next_url',
    ['//evil.example.org/', '/\\evil.example.org/', 'https://evil.example.org/'],
)
def test_password_form_never_redirects_off_site(run_dashboard, next_url: str) -> None:
    async def scenario(browser) -> None:
        response = await browser('alice').unlock(PASSWORD, next_url=next_url)
        assert response.code == 400

    run_dashboard(scenario)
