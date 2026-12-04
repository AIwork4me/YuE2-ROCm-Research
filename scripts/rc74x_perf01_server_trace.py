#!/usr/bin/env python3
"""RC7.4-X PERF-01: real GPU kernel trace of the B3 server (matched rocprofv3).

Launches the frozen B3 server (sglang-rc7 @ e14af062, generation-rc7 venv)
under the venv-matched rocprofv3 (kernel dispatch + memory-copy tracing),
sends the frozen en_long request (same lyrics/seed as RC7.4 C02), waits for
completion, then stops the server so the profiler finalizes the trace.

Timeline evidence: request start/end wall clocks + server log AR phase
markers let the analyzer bound the decode window inside the trace.
"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path('/data/yue2/overnight/rc74-x/perf01_trace_b3')
REQ = json.loads(Path('/data/yue2/overnight/rc806-rc73c1-rc74/rc74_c02/requests.json').read_text())[0]
REQ = dict(REQ)
REQ.update(output_path=str(HERE / 'request'), artifacts_dir=str(HERE / 'request/candidate_0'))
(HERE / 'request').mkdir(parents=True, exist_ok=True)
(HERE / 'request/candidate_0').mkdir(parents=True, exist_ok=True)
(HERE / 'request.json').write_text(json.dumps([REQ]))
PORT = 31001
VENV = '/data/yue2/environments/generation-rc7'
ENV = dict(os.environ,
    ROCR_VISIBLE_DEVICES='0',
    SGLANG_YUE2_VAE_DIR='/data/yue2/models/YuE2-Vae-legacy',
    FLASHINFER_DISABLE_VERSION_CHECK='1',
    SGLANG_YUE2_FAST_SAMPLER='0', SGLANG_YUE2_STEP_GRAPH='0',
    SGLANG_YUE2_FUSED_DECODE='0', SGLANG_YUE2_FAST_NAR='0',
    SGLANG_YUE2_FA3='0', SGLANG_YUE2_BATCHED_AR='0',
    SGLANG_YUE2_SESSION='1', SGLANG_YUE2_GRAPH_POOL='1',
    MIOPEN_FIND_MODE='2',
    SGLANG_YUE2_JIT_GEMV='1',
    TORCH_EXTENSIONS_DIR='/data/yue2/rc71/jit-cache/torch-ext',
    CPATH='/opt/rocm/include',
    YUE2_WORKSPACE='/data/yue2', YUE2_VENV=VENV,
    VENV=VENV, VIRTUAL_ENV=VENV, PATH=f'{VENV}/bin:' + os.environ['PATH'],
)

def wait_health(deadline_s=420):
    t0 = time.time()
    while time.time() - t0 < deadline_s:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=3) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError('server health timeout')

def main():
    log = open(HERE / 'server_profiled.log', 'ab')
    cmd = [f'{VENV}/bin/python', f'{VENV}/bin/rocprofv3',
           '--kernel-trace', '--memory-copy-trace', '-f', 'json',
           '-d', str(HERE / 'trace_out'),
           '--',
           f'{VENV}/bin/sglang', 'serve',
           '--model-path', '/data/yue2/models/YuE2-3B',
           '--host', '127.0.0.1', '--port', str(PORT),
           '--num-gpus', '1', '--ulysses-degree', '1', '--ring-degree', '1',
           '--warmup-mode', 'off']
    t_launch = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
    print(f'[perf01] server launched under rocprofv3 pid={proc.pid} at {t_launch:.1f}', flush=True)
    boot = wait_health()
    print(f'[perf01] server healthy after {boot:.0f}s', flush=True)
    time.sleep(10)  # settle
    # warm the JIT/MIOpen paths with a tiny request first so the traced
    # request's kernels are steady-state? NO: keep the session pure — one
    # request only; JIT compile dispatches are identifiable by name.
    t0 = time.time()
    body = json.dumps(REQ).encode()
    r = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/audio/generations', data=body,
                               headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(r, timeout=900) as resp:
        out = json.loads(resp.read())
    t1 = time.time()
    print(f'[perf01] request complete in {t1-t0:.1f}s', flush=True)
    (HERE / 'timeline.json').write_text(json.dumps({
        'server_launch': t_launch, 'health_ok': t_launch + boot,
        'request_start': t0, 'request_end': t1, 'request_seconds': t1 - t0,
        'response_keys': list(out.keys()) if isinstance(out, dict) else str(type(out)),
    }, indent=1))
    time.sleep(5)
    # v1-proven termination: TERM the server's children (the scheduler does
    # the GPU work and writes its own results JSON at exit); NEVER SIGKILL.
    children = subprocess.run(['ps', '-o', 'pid=', '--ppid', str(proc.pid)],
                               capture_output=True, text=True).stdout.split()
    for c in children:
        subprocess.run(['kill', '-TERM', c])
    try:
        proc.wait(timeout=480)  # graceful: profiler converts buffers to JSON
    except subprocess.TimeoutExpired:
        print('[perf01] WARNING: wrapper did not exit in 480s', flush=True)
        proc.terminate(); proc.wait()
    print('[perf01] profiler wrapper exited; trace finalization done', flush=True)
    return 0

if __name__ == '__main__':
    sys.exit(main())
