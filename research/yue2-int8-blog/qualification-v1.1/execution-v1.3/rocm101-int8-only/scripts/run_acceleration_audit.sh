#!/usr/bin/env bash
# Launches a non-production audit server (same pinned code/config) with
# GraphAR/CUDAGraph hooks and sends one real ODE32/ABC128/semantic1024 request.
set -euo pipefail
Q="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STATE="${YUE2_QUAL_STATE:?}"
AUDIT="${STATE}/audit"
mkdir -p "$AUDIT/server" "$AUDIT/out"
export YUE2_AUDIT_DIR="$AUDIT"
export PYTHONPATH="$AUDIT:${PYTHONPATH:-}"
export YUE2_SG_AUDIT=1
export PORT="${AUDIT_PORT:-30095}"
export OUT_DIR="$AUDIT/server"
export LOG="$AUDIT/server.log"
export YUE2_AUDIT_ENTRY="${Q}/execution-v1.3/rocm101-int8-only/scripts/sglang_entry_audit.py"
rm -f "$LOG"
setsid nohup bash "$AUDIT/serve_audit.sh" B >/dev/null 2>&1 &
PID=$!
echo "$PID" > "$AUDIT/launcher.pid"
python - "$PID" "$PORT" "$LOG" <<'PY'
import json,os,sys,time,urllib.request
pid=int(sys.argv[1]); port=int(sys.argv[2]); log=sys.argv[3]
def get(path, timeout=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return r.status, r.read()
for _ in range(240):
    try:
        st,b=get('/health')
        if st==200 and json.loads(b).get('status')=='ok': break
    except Exception: pass
    time.sleep(1)
else:
    raise SystemExit('audit server health timeout; see '+log)
print('audit server health OK')
PY
# wait for identity/audit state then send one real request
python - "$PORT" "$AUDIT" "$STATE" <<'PY'
import json,os,sys,time,urllib.request,pathlib
port=int(sys.argv[1]); audit=pathlib.Path(sys.argv[2]); state=pathlib.Path(sys.argv[3])
def post(path,payload,timeout=1200):
    data=json.dumps(payload).encode()
    req=urllib.request.Request(f"http://127.0.0.1:{port}{path}",data=data,headers={'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(req,timeout=timeout) as r: return r.status,json.loads(r.read())
def get(path,timeout=120):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}",timeout=timeout) as r: return r.status,json.loads(r.read())
# identity endpoint (warm up server imports)
for _ in range(120):
    try:
        st,ident=get('/v1/audio/identity'); break
    except Exception: time.sleep(1)
else: raise SystemExit('identity timeout')
(audit/'identity.json').write_text(json.dumps(ident,indent=2))
# snapshot counters before request (sum across all worker process states)
def read_states():
    merged={'replays_total':0,'graph_objects':{},'captures':[],'graphar_instances':[],'hook_errors':[],'topk_backend':None,'nar_backend':None,'topk_supported':None,'versions':None}
    for p in sorted(audit.glob('state_*.json')):
        try: d=json.loads(p.read_text())
        except Exception: continue
        merged['replays_total']+=int(d.get('replays_total',0))
        for k,v in (d.get('graph_objects') or {}).items():
            e=merged['graph_objects'].setdefault(k,{'replays':0}); e['replays']+=int(v.get('replays',0))
        merged['captures'].extend(d.get('captures') or [])
        merged['graphar_instances'].extend(d.get('graphar_instances') or [])
        merged['hook_errors'].extend(d.get('hook_errors') or [])
        for k in ('topk_backend','nar_backend','topk_supported','versions','topk_backend_file'):
            if d.get(k) is not None: merged[k]=d[k]
    return merged
for _ in range(30):
    if list(audit.glob('state_*.json')): break
    time.sleep(0.5)
before=read_states()
song=json.loads((state/'inputs/upstream_song.json').read_text())
payload={"style":song.get('style') or "", "lyrics":song.get('lyrics') or "",
 "cot":"full","cfg_scale":1.0,"abc":None,"seed":999001,"ode_steps":32,
 "abc_max_tokens":128,"semantic_max_tokens":1024,"vae_core_frames":1024,"vae_halo_frames":16,
 "output_path":str(audit/'out'),"output_file_name":"audit.wav","id":"accel_audit_v13"}
t0=time.time(); st,resp=post('/v1/audio/generations',payload); wall=time.time()-t0
(audit/'response.json').write_text(json.dumps(resp,indent=2))
time.sleep(2.0)
after=read_states()
captures=after.get('captures',[])
graphar=after.get('graphar_instances',[])
res={
 'schema':'yue2-v13-acceleration-audit/1',
 'http_status':st,'wall_s':wall,
 'response_timing':resp.get('yue2_timing'),
 'yue2_nar_fast':resp.get('yue2_nar_fast'),
 'runtime_identity':resp.get('yue2_runtime_identity'),
 'audit_versions':after.get('versions'),
 'topk_backend':after.get('topk_backend'), 'topk_backend_file':after.get('topk_backend_file'),
 'topk_supported':after.get('topk_supported'),
 'nar_backend':after.get('nar_backend'),
 'graphar_instances':graphar,
 'captures':captures,
 'replays_before':before.get('replays_total',0),
 'replays_after':after.get('replays_total',0),
 'replays_this_request':after.get('replays_total',0)-before.get('replays_total',0),
 'graph_objects':after.get('graph_objects'),
 'hook_errors':after.get('hook_errors'),
}
(audit/'AUDIT_RESULT.json').write_text(json.dumps(res,indent=2,sort_keys=True))
print(json.dumps({'http':st,'wall_s':round(wall,2),'timing':resp.get('yue2_timing'),'topk':res['topk_backend'],'nar':res['nar_backend'],'captures':len(captures),'replays_this_request':res['replays_this_request']},indent=1))
PY
kill -TERM -"$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null || true
sleep 5
ps -p "$PID" -o pid,stat,cmd 2>/dev/null || true
echo "AUDIT_DONE $AUDIT/AUDIT_RESULT.json"
