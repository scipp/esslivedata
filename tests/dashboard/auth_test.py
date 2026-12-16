# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import asyncio
import json
import logging
import os
import socket
from collections.abc import Awaitable, Callable, Iterator
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import panel as pn
import pytest
from cryptography.fernet import Fernet
from panel.io.server import get_server
from tornado.httpclient import AsyncHTTPClient, HTTPClientError, HTTPResponse
from tornado.web import create_signed_value

from ess.livedata.dashboard.auth import _PASSWORD, configure_auth
from ess.livedata.dashboard.reduction import ReductionApp

SECRET = 'do-not-leak-this-value'  # noqa: S105
ENCRYPTION_KEY = Fernet.generate_key().decode()


@pytest.fixture(autouse=True)
def clean_auth_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Isolate from the host's environment and restore what configure_auth and the
    server set."""
    monkeypatch.setattr(pn.state, 'encryption', None)
    monkeypatch.setattr(pn.config, 'authorize_callback', None)
    monkeypatch.setattr(pn.config, 'oauth_provider', None)
    http_client = AsyncHTTPClient.configured_class()
    # A snapshot rather than monkeypatch: discovery writes to the environment.
    saved = dict(os.environ)
    for var in list(os.environ):
        if var.startswith(('PANEL_', 'BOKEH_', 'LIVEDATA_OAUTH', 'LIVEDATA_REQUIRE')):
            del os.environ[var]
    yield
    os.environ.clear()
    os.environ.update(saved)
    AsyncHTTPClient.configure(http_client)


@pytest.fixture
def oauth_env() -> None:
    """A complete configuration."""
    os.environ.update(
        PANEL_OAUTH_PROVIDER='generic',
        PANEL_OAUTH_KEY='client-id',
        PANEL_OAUTH_SECRET=SECRET,
        PANEL_COOKIE_SECRET=SECRET,
        PANEL_OAUTH_ENCRYPTION=ENCRYPTION_KEY,
        PANEL_OAUTH_REDIRECT_URI='https://dashboard.example.org/oauth-redirect',
        PANEL_OAUTH_JWT_USER='sub',
        PANEL_OAUTH_AUTHORIZE_URL='https://idp.example.org/authorize',
        PANEL_OAUTH_TOKEN_URL='https://idp.example.org/token',  # noqa: S106
        PANEL_OAUTH_USER_URL='https://idp.example.org/userinfo',
    )


def test_no_configuration_means_no_login() -> None:
    assert configure_auth() is None


def test_required_login_without_provider_refuses_to_start() -> None:
    """The published image sets this, so a deployment cannot run open by mistake."""
    os.environ['LIVEDATA_REQUIRE_LOGIN'] = '1'
    with pytest.raises(ValueError, match='PANEL_OAUTH_PROVIDER'):
        configure_auth()


def test_complete_configuration_enables_login_and_encryption(oauth_env: None) -> None:
    assert configure_auth() == 'generic'
    token = pn.state.encryption.encrypt(b'token')
    assert Fernet(ENCRYPTION_KEY).decrypt(token) == b'token'


@pytest.fixture
def serve_kwargs(
    oauth_env: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """The arguments the dashboard passes to pn.serve."""
    served: list[dict] = []
    monkeypatch.setattr(pn, 'serve', lambda *args, **kwargs: served.append(kwargs))
    monkeypatch.setattr('atexit.register', lambda func: func)
    app = ReductionApp(
        log_level=logging.INFO, transport='none', config_dir=str(tmp_path)
    )
    app.run_forever()
    return served[0]


def test_server_is_given_the_provider(serve_kwargs: dict[str, Any]) -> None:
    """Without the provider keyword pn.serve installs no login, whatever the env."""
    assert serve_kwargs['oauth_provider'] == 'generic'
    assert serve_kwargs['login_endpoint'] == '/oauth-redirect'


def test_oauth_variable_without_provider_refuses_to_start() -> None:
    """No provider means no login, so this dashboard would be open by mistake."""
    os.environ['PANEL_OAUTH_KEY'] = 'client-id'
    with pytest.raises(ValueError, match='PANEL_OAUTH_PROVIDER'):
        configure_auth()


def test_missing_username_claim_refuses_to_start(oauth_env: None) -> None:
    """Panel would otherwise look for an email claim PING does not send, and every
    login would fail."""
    del os.environ['PANEL_OAUTH_JWT_USER']
    with pytest.raises(ValueError, match='PANEL_OAUTH_JWT_USER'):
        configure_auth()


def test_any_websocket_origin_refuses_to_start(oauth_env: None) -> None:
    """The image sets '*'; with login it would accept the cookie from any site."""
    os.environ['BOKEH_ALLOW_WS_ORIGIN'] = 'dashboard.example.org,*'
    with pytest.raises(ValueError, match='BOKEH_ALLOW_WS_ORIGIN'):
        configure_auth()


@pytest.mark.parametrize(
    'var', ['PANEL_OAUTH_SECRET', 'PANEL_COOKIE_SECRET', 'PANEL_OAUTH_ENCRYPTION']
)
def test_missing_secret_refuses_to_start(var: str, oauth_env: None) -> None:
    del os.environ[var]
    with pytest.raises(ValueError, match=var) as excinfo:
        configure_auth()
    assert SECRET not in str(excinfo.value)


def test_endpoints_come_from_the_discovery_document(
    oauth_env: None, tmp_path: Path
) -> None:
    document = {'token_endpoint': 'https://idp.example.org/discovered'}
    discovery = tmp_path / 'openid-configuration'
    discovery.write_text(json.dumps(document))
    del os.environ['PANEL_OAUTH_TOKEN_URL']
    # urlopen also reads file:// URLs, so no server is needed.
    os.environ['LIVEDATA_OAUTH_DISCOVERY_URL'] = discovery.as_uri()
    assert configure_auth() == 'generic'
    assert os.environ['PANEL_OAUTH_TOKEN_URL'] == document['token_endpoint']
    # Set explicitly, so not overwritten.
    assert os.environ['PANEL_OAUTH_USER_URL'] == 'https://idp.example.org/userinfo'


def test_token_request_goes_through_proxy_from_environment(oauth_env: None) -> None:
    """Hosts at ESS reach the provider only through a proxy; without it login times
    out on the redirect, long after startup succeeded."""
    configure_auth()

    async def fetch_through_proxy() -> bytes:
        received: list[bytes] = []

        async def proxy(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            received.append(await reader.readline())
            writer.close()

        server = await asyncio.start_server(proxy, '127.0.0.1', 0)
        port = server.sockets[0].getsockname()[1]
        os.environ['https_proxy'] = os.environ['HTTPS_PROXY'] = (
            f'http://127.0.0.1:{port}'
        )
        os.environ['no_proxy'] = os.environ['NO_PROXY'] = ''
        async with server:
            with pytest.raises(HTTPClientError):
                await AsyncHTTPClient(force_instance=True).fetch(
                    os.environ['PANEL_OAUTH_TOKEN_URL'], request_timeout=5
                )
        return received[0]

    request_line = asyncio.run(fetch_through_proxy())
    assert request_line.startswith(b'CONNECT idp.example.org:443')


class Browser:
    """Requests to a running dashboard, keeping the cookies the server sets.

    Starts out logged in as ``user``: it holds the cookie Panel sets after the OAuth
    login, so no provider is needed.
    """

    def __init__(self, port: int, user: str) -> None:
        self.base = f'http://127.0.0.1:{port}'
        self.cookies = {'user': create_signed_value(SECRET, 'user', user).decode()}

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
def run_dashboard(serve_kwargs: dict[str, Any]) -> Callable[[Scenario], None]:
    """Serve a stand-in page with the dashboard's login, and run a scenario on it."""

    def run(scenario: Scenario) -> None:
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]

        async def main() -> None:
            kwargs = {**serve_kwargs, 'port': port, 'start': False, 'show': False}
            server = get_server(lambda: pn.pane.Markdown('dashboard'), **kwargs)
            server.start()
            try:
                await scenario(lambda user: Browser(port, user))
            finally:
                server.stop()

        asyncio.run(main())

    return run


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
        assert (await anonymous.unlock(_PASSWORD)).code == 403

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
        response = await alice.unlock(_PASSWORD, next_url='/?layout=phone')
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
        await alice.unlock(_PASSWORD)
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
        response = await browser('alice').unlock(_PASSWORD, next_url=next_url)
        assert response.code == 400

    run_dashboard(scenario)
