"""Kubernetes context display names in `sky jobs queue` and `sky serve status`.

The API server adds the display name to the records it returns; the jobs and
serve controllers do not have the server's config. The client formats the INFRA
column from it, and falls back to the context name without it (older server).
"""
# pylint: disable=protected-access

from unittest import mock

import pytest

from sky import backends
from sky import skypilot_config
from sky.jobs import state as managed_job_state
from sky.jobs import utils as jobs_utils
from sky.jobs.server import core as jobs_core
from sky.provision.kubernetes import utils as kubernetes_utils
from sky.schemas.api import responses
from sky.serve import serve_state
from sky.serve import serve_utils
from sky.serve.server import impl as serve_impl
from sky.utils import config_utils

_CONFIG = {
    'kubernetes': {
        'context_configs': {
            'ctx-a': {
                'display_name': 'train'
            },
            'ctx-b': {
                'display_name': 'shared'
            },
            'ctx-c': {
                'display_name': 'shared'
            },
            'ctx-plain': {},
        }
    }
}


@pytest.fixture(name='display_names')
def _display_names():
    with skypilot_config.replace_skypilot_config_in_process(
            config_utils.Config(_CONFIG)):
        yield


def _unwrap(fn):
    while hasattr(fn, '__wrapped__'):
        fn = fn.__wrapped__
    return fn


# ---- Server side: the helper ----


@pytest.mark.usefixtures('display_names')
def test_helper_adds_the_name_to_kubernetes_records():
    records = [
        {
            'cloud': 'Kubernetes',
            'region': 'ctx-a'
        },
        {
            'cloud': 'Kubernetes',
            'region': 'ctx-b'
        },
        {
            'cloud': 'Kubernetes',
            'region': 'ctx-plain'
        },
        {
            'cloud': 'Kubernetes',
            'region': 'ctx-unknown'
        },
        # A region of another cloud named like a context is not a context.
        {
            'cloud': 'AWS',
            'region': 'ctx-a'
        },
        {
            'cloud': '-',
            'region': '-'
        },
        {
            'job_id': 1
        },
    ]
    kubernetes_utils.add_region_display_names(records)
    assert records[0] == {
        'cloud': 'Kubernetes',
        'region': 'ctx-a',
        'region_display_name': 'train',
        'region_display_name_ambiguous': False,
    }
    assert records[1]['region_display_name'] == 'shared'
    assert records[1]['region_display_name_ambiguous'] is True
    for record in records[2:]:
        assert 'region_display_name' not in record
        assert 'region_display_name_ambiguous' not in record


@pytest.mark.usefixtures('display_names')
def test_helper_matches_the_cluster_status_helpers():
    for context in ('ctx-a', 'ctx-b', 'ctx-c', 'ctx-plain', 'nope'):
        record = {'cloud': 'Kubernetes', 'region': context}
        kubernetes_utils.add_region_display_names([record])
        assert record.get(
            'region_display_name') == kubernetes_utils.get_region_display_name(
                'Kubernetes', context)
        assert bool(record.get('region_display_name_ambiguous')) == (
            kubernetes_utils.is_region_display_name_ambiguous(
                'Kubernetes', context))


@pytest.mark.usefixtures('display_names')
def test_helper_reads_the_config_once():
    records = [{'cloud': 'Kubernetes', 'region': 'ctx-a'} for _ in range(50)]
    with mock.patch.object(
            kubernetes_utils,
            'get_context_display_names',
            wraps=kubernetes_utils.get_context_display_names) as get_names:
        kubernetes_utils.add_region_display_names(records)
    assert get_names.call_count == 1
    assert all(r['region_display_name'] == 'train' for r in records)


def test_helper_without_display_names_leaves_records_alone():
    records = [{'cloud': 'Kubernetes', 'region': 'ctx-a'}]
    with skypilot_config.replace_skypilot_config_in_process(
            config_utils.Config({})):
        kubernetes_utils.add_region_display_names(records)
    assert records == [{'cloud': 'Kubernetes', 'region': 'ctx-a'}]


# ---- Server side: managed jobs queue ----


def _queue(jobs, **kwargs):
    with mock.patch.object(jobs_core,
                           'queue_v2',
                           return_value=(jobs, len(jobs), {}, len(jobs), [])):
        records, *_ = _unwrap(jobs_core.queue_v2_api)(refresh=False, **kwargs)
    return records


@pytest.mark.usefixtures('display_names')
def test_jobs_queue_records_carry_the_name():
    records = _queue([
        {
            'job_id': 1,
            'task_id': 0,
            'cloud': 'Kubernetes',
            'region': 'ctx-a',
            'infra': 'Kubernetes (ctx-a)'
        },
        {
            'job_id': 2,
            'task_id': 0,
            'cloud': 'Kubernetes',
            'region': 'ctx-b',
            'infra': 'Kubernetes (ctx-b)'
        },
        {
            'job_id': 3,
            'task_id': 0,
            'cloud': 'AWS',
            'region': 'us-east-1',
            'infra': 'AWS (us-east-1)'
        },
    ])
    assert records[0].region_display_name == 'train'
    assert records[0].region_display_name_ambiguous is False
    assert records[1].region_display_name == 'shared'
    assert records[1].region_display_name_ambiguous is True
    assert records[2].region_display_name is None
    # The existing fields keep the context name.
    assert records[0].region == 'ctx-a'
    assert records[0].infra == 'Kubernetes (ctx-a)'
    # Only the records with a display name carry the new fields on the wire
    # (the encoder dumps with exclude_unset).
    assert 'region_display_name' in records[0].model_dump(exclude_unset=True)
    dumped = records[2].model_dump(exclude_unset=True)
    assert 'region_display_name' not in dumped
    assert 'region_display_name_ambiguous' not in dumped


@pytest.mark.usefixtures('display_names')
def test_jobs_queue_adds_the_name_with_selected_fields():
    job = {
        'job_id': 1,
        'task_id': 0,
        'status': managed_job_state.ManagedJobStatus.RUNNING,
        'job_name': 'j',
        'cloud': 'Kubernetes',
        'region': 'ctx-a',
    }
    # What the dashboard and `sky jobs queue -v` ask for includes the cloud
    # and region; the name is not a field to select.
    records = _queue([dict(job)], fields=['job_name', 'cloud', 'region'])
    assert records[0].region_display_name == 'train'
    # Without the cloud and region there is nothing to name.
    records = _queue([dict(job)], fields=['job_name'])
    dumped = records[0].model_dump(exclude_unset=True)
    assert 'region_display_name' not in dumped
    assert 'region' not in dumped


def test_jobs_queue_without_display_names_is_unchanged():
    with skypilot_config.replace_skypilot_config_in_process(
            config_utils.Config({})):
        records = _queue([{
            'job_id': 1,
            'task_id': 0,
            'cloud': 'Kubernetes',
            'region': 'ctx-a'
        }])
    assert 'region_display_name' not in records[0].model_dump(
        exclude_unset=True)


# ---- Client side: `sky jobs queue -v` INFRA column ----


def _job_row(**overrides):
    row = {
        'job_id': 1,
        'task_id': 0,
        'task_name': 'task',
        'job_name': 'job',
        'workspace': 'default',
        'resources': '1x[CPU:1]',
        'submitted_at': 1_700_000_000.0,
        'start_at': None,
        'end_at': None,
        'job_duration': 10,
        'recovery_count': 0,
        'status': managed_job_state.ManagedJobStatus.RUNNING,
        'schedule_state': 'ALIVE',
        'failure_reason': None,
        'details': None,
        'pool': None,
        'metadata': {},
        'cluster_resources': '1x[CPU:1]',
        'cloud': 'Kubernetes',
        'region': 'ctx-a',
        'zone': None,
        'infra': 'Kubernetes (ctx-a)',
    }
    row.update(overrides)
    return row


def _jobs_table(row, show_all=True):
    return jobs_utils.format_job_table([row],
                                       show_all=show_all,
                                       show_user=False)


def test_jobs_table_shows_the_display_name():
    table = _jobs_table(_job_row(region_display_name='train'))
    assert 'Kubernetes (train)' in table
    assert 'ctx-a' not in table


def test_jobs_table_shows_the_context_of_an_ambiguous_name():
    table = _jobs_table(
        _job_row(region='ctx-b',
                 infra='Kubernetes (ctx-b)',
                 region_display_name='shared',
                 region_display_name_ambiguous=True))
    assert 'Kubernetes (shared, ctx-b)' in table


def test_jobs_table_of_a_finished_job_shows_the_display_name():
    # Without a cluster handle the controller sends '-' for an unset zone.
    table = _jobs_table(_job_row(zone='-', region_display_name='train'))
    assert 'Kubernetes (train)' in table


@pytest.mark.parametrize('extra', [
    {},
    {
        'region_display_name': None,
        'region_display_name_ambiguous': None
    },
])
def test_jobs_table_without_the_field_shows_the_context(extra):
    # An older server does not send the fields; a ManagedJobRecord then
    # reads them as None.
    table = _jobs_table(_job_row(**extra))
    assert 'Kubernetes (ctx-a)' in table


def test_jobs_table_from_a_record_model():
    record = responses.ManagedJobRecord(**_job_row(region_display_name='train'))
    assert 'Kubernetes (train)' in _jobs_table(record)
    record = responses.ManagedJobRecord(**_job_row())
    assert 'Kubernetes (ctx-a)' in _jobs_table(record)


# ---- Server side: serve status ----


def _serve_status(service_records):
    runner = mock.Mock()
    runner.get_service_status.return_value = service_records
    with mock.patch.object(serve_impl.backend_utils,
                           'check_network_connection'), \
            mock.patch.object(
                serve_impl.backend_utils, 'is_controller_accessible',
                return_value=mock.Mock(
                    spec=backends.CloudVmRayResourceHandle)), \
            mock.patch.object(serve_impl.serve_runner, 'current',
                              return_value=runner), \
            mock.patch.object(serve_impl, '_readable_only',
                              side_effect=lambda records: records), \
            mock.patch.object(serve_impl, '_resolve_user_names'), \
            mock.patch.object(serve_impl, '_withhold_details_of_others'):
        return serve_impl.status(None, pool=True)


@pytest.mark.usefixtures('display_names')
def test_serve_status_replicas_carry_the_name():
    records = _serve_status([
        {
            'name': 'svc',
            'replica_info': [
                {
                    'replica_id': 1,
                    'cloud': 'Kubernetes',
                    'region': 'ctx-a',
                    'infra': 'Kubernetes (ctx-a)'
                },
                {
                    'replica_id': 2,
                    'cloud': 'Kubernetes',
                    'region': 'ctx-c',
                    'infra': 'Kubernetes (ctx-c)'
                },
                {
                    'replica_id': 3,
                    'cloud': 'AWS',
                    'region': 'us-east-1',
                    'infra': 'AWS (us-east-1)'
                },
                # Not launched yet: no cloud or region.
                {
                    'replica_id': 4
                },
            ],
        },
        {
            'name': 'no-replicas',
            'replica_info': []
        },
        {
            'name': 'no-replica-info'
        },
    ])
    replicas = records[0]['replica_info']
    assert replicas[0]['region_display_name'] == 'train'
    assert replicas[0]['region_display_name_ambiguous'] is False
    assert replicas[1]['region_display_name'] == 'shared'
    assert replicas[1]['region_display_name_ambiguous'] is True
    # The existing fields keep the context name.
    assert replicas[0]['region'] == 'ctx-a'
    assert replicas[0]['infra'] == 'Kubernetes (ctx-a)'
    assert 'region_display_name' not in replicas[2]
    assert replicas[3] == {'replica_id': 4}


# ---- Client side: `sky serve status` replica INFRA column ----


def _replica(**overrides):
    record = {
        'service_name': 'svc',
        'replica_id': 1,
        'version': 1,
        'endpoint': 'http://1.2.3.4:8080',
        'launched_at': 0,
        'status': serve_state.ReplicaStatus.READY,
        'used_by': None,
        'handle': None,
        'cloud': 'Kubernetes',
        'region': 'ctx-a',
        'infra': 'Kubernetes (ctx-a)',
        'resources_str': '1x[CPU:1]',
    }
    record.update(overrides)
    return record


@pytest.mark.parametrize('pool', [False, True])
def test_replica_table_shows_the_display_name(pool):
    table = serve_utils._format_replica_table(
        [_replica(region_display_name='train')], show_all=False, pool=pool)
    assert 'Kubernetes (train)' in table
    assert 'ctx-a' not in table


def test_replica_table_shows_the_context_of_an_ambiguous_name():
    table = serve_utils._format_replica_table([
        _replica(region='ctx-b',
                 infra='Kubernetes (ctx-b)',
                 region_display_name='shared',
                 region_display_name_ambiguous=True)
    ],
                                              show_all=False,
                                              pool=False)
    assert 'Kubernetes (shared, ctx-b)' in table


def test_replica_table_without_the_field_shows_the_context():
    table = serve_utils._format_replica_table([_replica()],
                                              show_all=False,
                                              pool=False)
    assert 'Kubernetes (ctx-a)' in table
