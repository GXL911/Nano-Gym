"""R1: real pinned NeMo apps over loopback HTTP; only policy outputs are scripted.

Run inside the separately installed upstream environment, with --output in a new
directory. Original schemas, app handlers, sessions/capture, ServerClient and
collector normalization/merge/projection/health functions are imported normally.
The experiment owns single-process uvicorn startup and six-case orchestration;
it does not exercise the distributed launcher or collection scheduling/cache CLI.
"""
import argparse
import asyncio
from collections import Counter
from copy import deepcopy
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time

import uvicorn
from r1_wire import WireLedger, WireObserver
from omegaconf import OmegaConf

from environment_servers.single_agent_turn.app import SingleAgentTurnEnvironmentServer, SingleAgentTurnEnvironmentServerConfig
from nemo_gym.base_responses_api_model import (
    BaseResponsesAPIModelConfig, SimpleResponsesAPIModel,
    merge_model_call_capture_into_record,
)
from nemo_gym.config_types import AgentServerRef, BaseServerConfig, ModelServerRef, ResourcesServerRef
from nemo_gym.global_config import (
    AGENT_REF_KEY_NAME, ATTEMPT_INDEX_KEY_NAME, ROLLOUT_ID_KEY_NAME,
    ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME,
)
from nemo_gym.openai_utils import NeMoGymResponse, NeMoGymResponseCreateParamsNonStreaming
from nemo_gym.rollout_collection import _attach_trajectory_record, _episode_record, _episode_request_body
from nemo_gym.rollout_health import run_health_checks
from nemo_gym.server_utils import ServerClient, get_response_json, raise_for_status, set_global_aiohttp_client
from resources_servers.example_single_tool_call.app import SimpleWeatherResourcesServer, SimpleWeatherResourcesServerConfig
from responses_api_agents.simple_agent.app import SimpleAgent, SimpleAgentConfig

COMMIT = '1f8afc71d45fac14872d86fe300374afa2001e7a'
ACTIVE_CASE = None
WIRE = []
WIRE_DIR = None
POLICY_SCRIPTS = {}
POLICY_CURSORS = Counter()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=True, allow_nan=False, indent=2) + '\n')


class ScriptedPolicy(SimpleResponsesAPIModel):
    async def responses(self, body: NeMoGymResponseCreateParamsNonStreaming) -> NeMoGymResponse:
        items = body.model_dump(mode='json')['input']
        marker = items[0]['content']
        # Real request validation normalizes some content forms into typed blocks.
        if isinstance(marker, list):
            marker = ''.join(item.get('text', '') for item in marker)
        cursor = POLICY_CURSORS[marker]
        output = POLICY_SCRIPTS[marker][cursor]
        POLICY_CURSORS[marker] += 1
        return NeMoGymResponse(
            id=f'{marker}-model-{cursor+1}', created_at=time.time(), model='r1-scripted-policy',
            object='response', output=deepcopy(output), tool_choice='auto', tools=[], parallel_tool_calls=False,
        )

    async def chat_completions(self, body):
        raise NotImplementedError('R1 uses Responses only')


def script(case, scenario):
    def call(label, args):
        return [{'type': 'function_call', 'id': f'{case}-{label}-item', 'call_id': f'{case}-{label}',
                 'name': 'get_weather', 'arguments': args, 'status': 'completed'}]
    final = [{'type': 'message', 'id': f'{case}-answer', 'role': 'assistant', 'status': 'completed',
              'content': [{'type': 'output_text', 'text': 'Done.', 'annotations': []}]}]
    if scenario == 'valid':
        return [call('good', '{"city":"Paris"}'), final]
    if scenario == 'invalid':
        return [call('bad', '{invalid'), final]
    return [call('bad', '{invalid'), call('good', '{"city":"Paris"}'), final]


def bind_socket():
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    sock.listen(128)
    return sock


async def experiment(output):
    global ACTIVE_CASE, WIRE_DIR, WIRE
    if output.exists():
        raise ValueError('use a new output directory; evidence is never overwritten')
    output.mkdir(parents=True)
    WIRE_DIR = output / 'wire'
    ledger = WireLedger(WIRE_DIR, lambda: ACTIVE_CASE)
    WIRE = ledger.records
    upstream = Path(__import__('nemo_gym').__file__).resolve().parent.parent
    head = subprocess.check_output(['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if head != COMMIT:
        raise ValueError(f'upstream HEAD differs: {head}')
    for relative in ['uv.lock','pyproject.toml','nemo_gym/rollout_collection.py',
                     'nemo_gym/rollout_observability.py','nemo_gym/rollout_health.py',
                     'nemo_gym/base_responses_api_agent.py','nemo_gym/base_responses_api_model.py',
                     'nemo_gym/base_environment_server.py','nemo_gym/server_utils.py',
                     'responses_api_agents/simple_agent/app.py',
                     'resources_servers/example_single_tool_call/app.py',
                     'environment_servers/single_agent_turn/app.py']:
        target = output/'upstream-sources'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((upstream/relative).read_bytes())
    save(output/'environment.json', {
        'commit': head, 'python': sys.version, 'platform': platform.platform(),
        'upstream_path': str(upstream), 'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'lock_sha256': hashlib.sha256((upstream/'uv.lock').read_bytes()).hexdigest(),
        'upstream_git_status': subprocess.check_output(['git','-C',str(upstream),'status','--porcelain','--untracked-files=no'],text=True).strip(),
        'wire_recorder_sha256': hashlib.sha256(Path(__file__).with_name('r1_wire.py').read_bytes()).hexdigest(),
        'dependencies': sorted((dict(name=d.metadata['Name'], version=d.version) for d in distributions()), key=lambda x:x['name'].lower()),
        'boundary': 'Real imported apps and loopback HTTP; scripted policy. Experiment-owned uvicorn orchestration, real collector normalization/merge/projection/health; no distributed launcher/collection scheduling CLI.',
    })
    names = ['model', 'resources', 'agent', 'environment']
    sockets = {name: bind_socket() for name in names}
    ports = {name: sock.getsockname()[1] for name, sock in sockets.items()}
    config_data = dict(observability_enabled=True, model_call_capture_dir=str(output/'captures'),
                       token_id_capture={'enabled': False}, telemetry={'enabled': False})
    for name, kind, implementation in [('model','responses_api_models','r1_scripted'),
                                       ('resources','resources_servers','example_single_tool_call'),
                                       ('agent','responses_api_agents','simple_agent'),
                                       ('environment','environment_servers','single_agent_turn')]:
        inner = dict(host='127.0.0.1',port=ports[name],entrypoint='app.py',name=name)
        if name == 'agent':
            inner.update(model_server={'type':'responses_api_models','name':'model'}, resources_server={'type':'resources_servers','name':'resources'})
        if name == 'environment':
            inner.update(agent_server={'type':'responses_api_agents','name':'agent'}, resources_server={'type':'resources_servers','name':'resources'},resources_tool_transports=['direct_http'],cleanup_timeout_seconds=5)
        config_data[name] = {kind:{implementation:inner}}
    config = OmegaConf.create(config_data)
    save(output/'effective_config.json', OmegaConf.to_container(config, resolve=True))
    client = ServerClient(head_server_config=BaseServerConfig(host='127.0.0.1',port=1),global_config_dict=config)
    def common(name):
        return dict(host='127.0.0.1',port=ports[name],entrypoint='app.py',name=name)
    servers = {
        'model': ScriptedPolicy(config=BaseResponsesAPIModelConfig(**common('model')),server_client=client),
        'resources': SimpleWeatherResourcesServer(config=SimpleWeatherResourcesServerConfig(**common('resources')),server_client=client),
        'agent': SimpleAgent(config=SimpleAgentConfig(**common('agent'),model_server=ModelServerRef(type='responses_api_models',name='model'),resources_server=ResourcesServerRef(type='resources_servers',name='resources'),max_steps=5),server_client=client),
        'environment': SingleAgentTurnEnvironmentServer(config=SingleAgentTurnEnvironmentServerConfig(**common('environment'),agent_server=AgentServerRef(type='responses_api_agents',name='agent'),resources_server=ResourcesServerRef(type='resources_servers',name='resources'),resources_tool_transports=['direct_http'],cleanup_timeout_seconds=5),server_client=client),
    }
    from nemo_gym.server_utils import GlobalAIOHTTPAsyncClientConfig
    http = set_global_aiohttp_client(GlobalAIOHTTPAsyncClientConfig(global_aiohttp_connector_limit=32,global_aiohttp_connector_limit_per_host=16))
    uv_servers, tasks, summaries, records = [], [], [], []
    try:
        for name, server in servers.items():
            server.setup_telemetry()
            app = server.setup_webserver()
            server.setup_liveness(app)
            server.setup_exception_middleware(app)
            server.setup_cancellation_middleware(app)
            server.instrument_app_for_telemetry(app)
            app.add_middleware(WireObserver, name=name, ledger=ledger)
            uv = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=ports[name], access_log=False, log_level='warning',loop='asyncio',http='httptools',lifespan='on'))
            uv_servers.append(uv)
            tasks.append(asyncio.create_task(uv.serve(sockets=[sockets[name]])))
        async with asyncio.timeout(30):
            while not all(server.started for server in uv_servers):
                for task in tasks:
                    if task.done():
                        task.result()
                await asyncio.sleep(0.05)
        for route in ['legacy','environment']:
            for scenario in ['valid','invalid','repair']:
                case = f'r1-{route}-{scenario}'
                ACTIVE_CASE = case
                POLICY_SCRIPTS[case] = script(case,scenario)
                params = {'input':[{'role':'user','content':case}], 'tools':[{
                    'type':'function','name':'get_weather','description':'Get fixed example weather.',
                    'parameters':{'type':'object','properties':{'city':{'type':'string'}},'required':['city'],'additionalProperties':False},'strict':True}]}
                row = {TASK_INDEX_KEY_NAME:len(records),ROLLOUT_INDEX_KEY_NAME:0,ROLLOUT_ID_KEY_NAME:case,
                       ATTEMPT_INDEX_KEY_NAME:0,AGENT_REF_KEY_NAME:{'type':'responses_api_agents','name':'agent'}}
                if route == 'legacy':
                    row.update(task_id=case,responses_create_params=params)
                    body, target = row, 'agent'
                else:
                    row.update(task_id={'taskset':'r1:weather','task_id':case},task_input={'responses_create_params':params,'task_data':{}})
                    body, target = _episode_request_body(row), 'environment'
                save(output/case/'collector_row.json',row)
                save(output/case/'run_request.json',body)
                async with asyncio.timeout(90):
                    response = await client.post(server_name=target,url_path='/run',json=body)
                    raw = await get_response_json(response)
                    save(output/case/'run_response.json',raw)
                    await raise_for_status(response)
                async with asyncio.timeout(5):
                    while not any(x['case']==case and x['server']==target and x['path']=='/run' for x in WIRE):
                        await asyncio.sleep(0.005)
                # The same real transformations used by collection persistence.
                record = _episode_record(raw) if route=='environment' else deepcopy(raw)
                record.update({key:row[key] for key in [TASK_INDEX_KEY_NAME,ROLLOUT_INDEX_KEY_NAME,ROLLOUT_ID_KEY_NAME,ATTEMPT_INDEX_KEY_NAME,AGENT_REF_KEY_NAME]})
                save(output/case/'collector_before_capture.json',record)
                merge_model_call_capture_into_record(record,[output/'captures'],include_payloads=True)
                save(output/case/'collector_before_projection.json',record)
                _attach_trajectory_record(row,record)
                save(output/case/'canonical_record.json',record)
                records.append(record)
                wire = [x for x in WIRE if x['case']==case]
                resource_posts = [x for x in wire if x['server']=='resources' and x['path'].endswith('/get_weather')]
                model_posts = [x for x in wire if x['server']=='model' and x['path'].endswith('/v1/responses')]
                agent_responses = [x['response'] for x in wire if x['server']=='agent' and x['path'].endswith('/v1/responses')]
                source = next(x['_ng_trajectory'] for x in agent_responses if isinstance(x,dict) and '_ng_trajectory' in x)
                expected_models = 3 if scenario=='repair' else 2
                expected_tools = 0 if scenario=='invalid' else 1
                assert len(model_posts)==expected_models,(case,len(model_posts))
                assert len(resource_posts)==expected_tools,(case,len(resource_posts))
                assert all(x['status']==200 for x in resource_posts),(case,resource_posts)
                assert record['reward']==1.0,(case,record.get('reward'))
                assert len(source['tool_calls'])==(2 if scenario=='repair' else 1)
                if scenario=='valid':
                    assert source['tool_calls'][0]['status']=='completed'
                else:
                    assert source['tool_calls'][0]['status']=='failed'
                    assert source['tool_calls'][0]['error_type']=='JSONDecodeError'
                if scenario=='repair':
                    assert source['tool_calls'][1]['status']=='completed'
                canonical = record['ng_trajectory']
                summary = dict(case=case,route=route,scenario=scenario,model_posts=len(model_posts),
                               get_weather_posts=len(resource_posts),reward=record['reward'],
                               executor_tool_calls=len(source['tool_calls']),
                               executor_statuses=[x['status'] for x in source['tool_calls']],
                               executor_errors=[x.get('error_type') for x in source['tool_calls']],
                               canonical_tool_calls=len(canonical['tool_calls']),
                               canonical_errors=[x.get('error_type') for x in canonical['tool_calls']],
                               gap_codes=[x['code'] for x in canonical['gaps']],
                               agent_close_receipts=sum(x['server']=='agent' and x['path'].endswith('/v1/agent_sessions/close') for x in wire))
                summaries.append(summary)
                print(json.dumps(summary),flush=True)
        ACTIVE_CASE = None
        path = output/'rollouts.jsonl'
        path.write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in records))
        health = run_health_checks(path,output_dir=output/'health',workers=1)
        save(output/'health_result.json',health.model_dump(mode='json'))
        save(output/'summary.json',{'kind':'R1-real-components-loopback','upstream_commit':COMMIT,'cases':summaries,'historical_e8_3_certified':False})
    finally:
        for uv in uv_servers:
            uv.should_exit=True
        await asyncio.gather(*tasks,return_exceptions=True)
        await http.close()
        for sock in sockets.values():
            sock.close()
    hashes={p.relative_to(output).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.rglob('*')) if p.is_file()}
    save(output/'sha256.json',hashes)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    asyncio.run(experiment(args.output.resolve()))
