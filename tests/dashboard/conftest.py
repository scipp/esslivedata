# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Shared test fixtures for dashboard tests."""

import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import panel as pn
import pydantic
import pytest
import scipp as sc
from cryptography.fernet import Fernet
from tornado.httpclient import AsyncHTTPClient

from ess.livedata.config.workflow_spec import (
    REDUCTION,
    WorkflowId,
    WorkflowOutputsBase,
    WorkflowSpec,
)
from ess.livedata.dashboard.active_job_registry import ActiveJobRegistry
from ess.livedata.dashboard.command_service import CommandService
from ess.livedata.dashboard.data_service import DataService
from ess.livedata.dashboard.job_orchestrator import JobOrchestrator
from ess.livedata.dashboard.job_service import JobService
from ess.livedata.dashboard.reduction import ReductionApp
from ess.livedata.fakes import FakeMessageSink


class TestWorkflowParams(pydantic.BaseModel):
    """Simple params model for testing workflows."""

    threshold: float = 100.0


class SimpleTestOutputs(WorkflowOutputsBase):
    """Simple outputs model for testing."""

    result: sc.DataArray = pydantic.Field(title='Result')


@pytest.fixture
def workflow_id():
    """Create a test WorkflowId."""
    return WorkflowId(
        instrument='test_instrument',
        name='test_workflow',
        version=1,
    )


@pytest.fixture
def workflow_id_2():
    """Create a second test WorkflowId."""
    return WorkflowId(
        instrument='test_instrument',
        name='test_workflow_2',
        version=1,
    )


@pytest.fixture
def workflow_spec(workflow_id):
    """Create a WorkflowSpec with params for testing.

    Having params ensures JobOrchestrator initializes staged configs,
    allowing tests to use public API (stage_config, commit_workflow).
    """
    return WorkflowSpec(
        instrument=workflow_id.instrument,
        name=workflow_id.name,
        version=workflow_id.version,
        title='Test Workflow',
        description='A test workflow',
        source_names=['source1', 'source2'],
        params=TestWorkflowParams,
        aux_sources=None,
        outputs=SimpleTestOutputs,
        group=REDUCTION,
    )


@pytest.fixture
def workflow_spec_2(workflow_id_2):
    """Create a second WorkflowSpec with params for testing."""
    return WorkflowSpec(
        instrument=workflow_id_2.instrument,
        name=workflow_id_2.name,
        version=workflow_id_2.version,
        title='Test Workflow 2',
        description='A second test workflow',
        source_names=['source_a', 'source_b'],
        params=TestWorkflowParams,
        aux_sources=None,
        outputs=SimpleTestOutputs,
        group=REDUCTION,
    )


@pytest.fixture
def workflow_registry(workflow_id, workflow_spec, workflow_id_2, workflow_spec_2):
    """Create a workflow registry with two workflows for testing."""
    return {workflow_id: workflow_spec, workflow_id_2: workflow_spec_2}


@pytest.fixture
def fake_message_sink():
    """Create a FakeMessageSink for testing."""
    return FakeMessageSink()


@pytest.fixture
def command_service(fake_message_sink):
    """Create a CommandService with FakeMessageSink."""
    return CommandService(sink=fake_message_sink)


@pytest.fixture
def active_job_registry(data_service, job_service):
    """Create an ActiveJobRegistry for testing."""
    return ActiveJobRegistry(data_service=data_service, job_service=job_service)


@pytest.fixture
def job_orchestrator(
    command_service, workflow_registry, active_job_registry, job_service
):
    """Create a JobOrchestrator with fakes for testing."""
    return JobOrchestrator(
        command_service=command_service,
        workflow_registry=workflow_registry,
        active_job_registry=active_job_registry,
        job_service=job_service,
        config_store=None,
    )


@pytest.fixture
def data_service():
    """Create a DataService for testing."""
    return DataService()


@pytest.fixture
def job_service():
    """Create a JobService for testing."""
    return JobService()


@pytest.fixture
def clean_auth_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Isolate login tests from the host's environment, and restore what the login
    configuration and the server set."""
    monkeypatch.setattr(pn.state, 'encryption', None)
    monkeypatch.setattr(pn.config, 'authorize_callback', None)
    monkeypatch.setattr(pn.config, 'oauth_provider', None)
    http_client = AsyncHTTPClient.configured_class()
    # A snapshot rather than monkeypatch: discovery writes to the environment.
    saved = dict(os.environ)
    prefixes = ('PANEL_', 'BOKEH_', 'LIVEDATA_OAUTH', 'LIVEDATA_REQUIRE')
    for var in list(os.environ):
        if var.startswith(prefixes) or var == 'LIVEDATA_DASHBOARD_PASSWORD':
            del os.environ[var]
    yield
    os.environ.clear()
    os.environ.update(saved)
    AsyncHTTPClient.configure(http_client)


@pytest.fixture
def oauth_env(clean_auth_state: None) -> dict[str, str]:
    """A complete OAuth configuration, set in the environment."""
    secret = 'do-not-leak-this-value'  # noqa: S105
    env = {
        'PANEL_OAUTH_PROVIDER': 'generic',
        'PANEL_OAUTH_KEY': 'client-id',
        'PANEL_OAUTH_SECRET': secret,
        'PANEL_COOKIE_SECRET': secret,
        'PANEL_OAUTH_ENCRYPTION': Fernet.generate_key().decode(),
        'PANEL_OAUTH_REDIRECT_URI': 'https://dashboard.example.org/oauth-redirect',
        'PANEL_OAUTH_JWT_USER': 'sub',
        'PANEL_OAUTH_AUTHORIZE_URL': 'https://idp.example.org/authorize',
        'PANEL_OAUTH_TOKEN_URL': 'https://idp.example.org/token',
        'PANEL_OAUTH_USER_URL': 'https://idp.example.org/userinfo',
    }
    os.environ.update(env)
    return env


@pytest.fixture
def serve_kwargs(
    oauth_env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """The arguments the dashboard passes to pn.serve, given the environment."""
    served: list[dict] = []
    monkeypatch.setattr(pn, 'serve', lambda *args, **kwargs: served.append(kwargs))
    monkeypatch.setattr('atexit.register', lambda func: func)
    app = ReductionApp(
        log_level=logging.INFO, transport='none', config_dir=str(tmp_path)
    )
    app.run_forever()
    return served[0]
