# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Scipp contributors (https://github.com/scipp)
import asyncio
import json
import os
from pathlib import Path
from typing import Any

import panel as pn
import pytest
from cryptography.fernet import Fernet
from tornado.httpclient import AsyncHTTPClient, HTTPClientError

from ess.livedata.dashboard.auth import configure_auth

pytestmark = pytest.mark.usefixtures('clean_auth_state')


def test_no_configuration_means_no_login() -> None:
    assert configure_auth() is None


def test_required_login_without_provider_refuses_to_start() -> None:
    """The published image sets this, so a deployment cannot run open by mistake."""
    os.environ['LIVEDATA_REQUIRE_LOGIN'] = '1'
    with pytest.raises(ValueError, match='PANEL_OAUTH_PROVIDER'):
        configure_auth()


def test_complete_configuration_enables_login_and_encryption(
    oauth_env: dict[str, str],
) -> None:
    assert configure_auth() == 'generic'
    token = pn.state.encryption.encrypt(b'token')
    key = oauth_env['PANEL_OAUTH_ENCRYPTION']
    assert Fernet(key).decrypt(token) == b'token'


def test_server_is_given_the_provider(serve_kwargs: dict[str, Any]) -> None:
    """Without the provider keyword pn.serve installs no login, whatever the env."""
    assert serve_kwargs['oauth_provider'] == 'generic'
    assert serve_kwargs['login_endpoint'] == '/oauth-redirect'


def test_oauth_variable_without_provider_refuses_to_start() -> None:
    """No provider means no login, so this dashboard would be open by mistake."""
    os.environ['PANEL_OAUTH_KEY'] = 'client-id'
    with pytest.raises(ValueError, match='PANEL_OAUTH_PROVIDER'):
        configure_auth()


def test_missing_username_claim_refuses_to_start(oauth_env: dict[str, str]) -> None:
    """Panel would otherwise look for an email claim PING does not send, and every
    login would fail."""
    del os.environ['PANEL_OAUTH_JWT_USER']
    with pytest.raises(ValueError, match='PANEL_OAUTH_JWT_USER'):
        configure_auth()


def test_any_websocket_origin_refuses_to_start(oauth_env: dict[str, str]) -> None:
    """The image sets '*'; with login it would accept the cookie from any site."""
    os.environ['BOKEH_ALLOW_WS_ORIGIN'] = 'dashboard.example.org,*'
    with pytest.raises(ValueError, match='BOKEH_ALLOW_WS_ORIGIN'):
        configure_auth()


@pytest.mark.parametrize(
    'var', ['PANEL_OAUTH_SECRET', 'PANEL_COOKIE_SECRET', 'PANEL_OAUTH_ENCRYPTION']
)
def test_missing_secret_refuses_to_start(var: str, oauth_env: dict[str, str]) -> None:
    del os.environ[var]
    with pytest.raises(ValueError, match=var) as excinfo:
        configure_auth()
    assert oauth_env['PANEL_OAUTH_SECRET'] not in str(excinfo.value)


def test_endpoints_come_from_the_discovery_document(
    oauth_env: dict[str, str], tmp_path: Path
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


def test_token_request_goes_through_proxy_from_environment(
    oauth_env: dict[str, str],
) -> None:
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
