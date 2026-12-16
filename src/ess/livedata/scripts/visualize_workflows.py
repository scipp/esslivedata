#!/usr/bin/env python
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025 Scipp contributors (https://github.com/scipp)
"""Render workflow graphs for a given instrument."""

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any, get_args

import pydantic
import structlog

from ess.livedata.config.workflow_spec import (
    JobId,
    WorkflowConfig,
    WorkflowId,
    WorkflowSpec,
)
from ess.livedata.workflows.detector_view_specs import CoordinateMode

logger = structlog.get_logger(__name__)


def _load_instrument(name: str):
    from importlib import import_module

    from ess.livedata.config.instrument import instrument_registry

    import_module(f'ess.livedata.config.instruments.{name}.specs')
    instrument = instrument_registry[name]
    instrument.load_factories()
    return instrument


def _params_variants(
    spec: WorkflowSpec, params: dict[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    """Return (file name suffix, params) for each graph to render for a spec.

    The coordinate mode changes which nodes the graph contains, so specs with a
    ``coordinate_mode`` parameter are rendered once per mode they accept, unless
    ``params`` already fixes the mode. Modes the spec rejects (TOA-only specs)
    are omitted.
    """
    if 'coordinate_mode' not in spec.params.model_fields or 'coordinate_mode' in params:
        return [('', params)]
    variants = []
    for mode in get_args(CoordinateMode):
        variant = {**params, 'coordinate_mode': {'mode': mode}}
        try:
            spec.params.model_validate(variant)
        except pydantic.ValidationError:
            continue
        variants.append((f'.{mode}', variant))
    return variants


def _parse_params(text: str) -> dict[str, Any]:
    """Parse ``--params``: a JSON object, or a path to a JSON file."""
    path = Path(text)
    params = json.loads(path.read_text() if path.is_file() else text)
    if not isinstance(params, dict):
        raise argparse.ArgumentTypeError('--params must be a JSON object')
    return params


def _render(
    instrument, factory, wid: WorkflowId, spec: WorkflowSpec, params, suffix, args
) -> bool:
    """Render one workflow graph. Return whether a file was written."""
    source_name = spec.source_names[0] if spec.source_names else ""
    job_id = JobId(source_name=source_name, job_number=uuid.uuid4())
    config = WorkflowConfig(identifier=wid, job_id=job_id, params=params)
    aux_source_names = spec.aux_sources.render() if spec.aux_sources else None
    context_keys = instrument.bound_context_keys(wid, source_name)
    name = f"{wid}{suffix}"
    try:
        workflow = factory.create(
            source_name=source_name,
            config=config,
            params=factory.validate_params(config),
            aux_source_names=aux_source_names,
            context_keys=context_keys,
            transform_streams=instrument.transform_streams,
            offered_context_streams=instrument.offered_context_streams,
        )
    except Exception as e:
        logger.warning("Failed to create workflow", workflow_id=name, error=str(e))
        return False
    if not hasattr(workflow, 'visualize'):
        return False
    try:
        graph = workflow.visualize(graph_attr={'rankdir': args.rankdir})
    except Exception as e:
        logger.warning("Failed to visualize workflow", workflow_id=name, error=str(e))
        return False
    filename = name.replace('/', '_')
    graph.render(args.output_dir / filename, format=args.format, cleanup=True)
    print(f"Wrote {args.output_dir / filename}.{args.format}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instrument', required=True, help='Instrument name')
    parser.add_argument(
        '--workflow',
        metavar='ID',
        help='Workflow ID to render (see --list). Renders all if omitted.',
    )
    parser.add_argument('--format', default='svg', help='Output format (default: svg)')
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('.'),
        help='Output directory (default: current directory)',
    )
    parser.add_argument(
        '--list', action='store_true', help='List workflow IDs and exit'
    )
    parser.add_argument(
        '--rankdir',
        choices=('LR', 'TB', 'RL', 'BT'),
        default='LR',
        help='Graph layout direction (default: LR)',
    )
    parser.add_argument(
        '--params',
        type=_parse_params,
        default={},
        metavar='JSON',
        help=(
            'Workflow parameters as a JSON object or path to a JSON file, '
            'applied to every rendered workflow. Fixes parameters that change '
            'the graph structure, e.g. \'{"transmission": {"mode": "current_run"}}\'. '
            'By default, workflows with a coordinate mode are rendered once '
            'per mode.'
        ),
    )
    args = parser.parse_args()

    instrument = _load_instrument(args.instrument)
    factory = instrument.workflow_factory
    all_ids = sorted(str(wid) for wid in factory)

    if args.list:
        for wid in all_ids:
            print(wid)
        return

    if args.workflow is not None:
        target = WorkflowId.from_string(args.workflow)
        if target not in factory:
            print(f"Unknown workflow: {args.workflow}", file=sys.stderr)
            print("Available workflows:", file=sys.stderr)
            for wid in all_ids:
                print(f"  {wid}", file=sys.stderr)
            sys.exit(1)
        items = [(target, factory[target])]
    else:
        items = list(factory.items())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rendered = 0
    for wid, spec in items:
        for suffix, params in _params_variants(spec, args.params):
            if _render(instrument, factory, wid, spec, params, suffix, args):
                rendered += 1

    if not rendered:
        print("No visualizable workflows found.", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
