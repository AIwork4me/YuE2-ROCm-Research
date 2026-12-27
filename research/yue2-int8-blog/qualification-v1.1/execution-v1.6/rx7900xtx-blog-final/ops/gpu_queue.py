#!/usr/bin/env python3
"""Single-GPU persistent job queue for MISSION YuE2 INT8 1.6 (gfx1100 only).

Usage:
  gpu_queue.py submit --id ID --name NAME --priority N --script /abs/path.sh [--cwd DIR] [--timeout S]
  gpu_queue.py daemon            # persistent worker (singleton via worker.lock flock)
  gpu_queue.py run-once          # drain pending jobs serially, then exit
  gpu_queue.py wait --id ID [--timeout S]
  gpu_queue.py status
  gpu_queue.py show --id ID

Only the queue worker may execute GPU jobs. All jobs are persisted json and logs.
"""
from __future__ import annotations
import argparse, fcntl, hashlib, json, os, subprocess, sys, time, traceback, uuid
from datetime import datetime, timezone
from pathlib import Path

STATE = Path(os.environ.get('YUE2_V16_STATE', '/home/rocm/yue2-int8-blog-1.4/state-v16')).resolve()
PENDING = STATE / 'queue' / 'pending'
RUNNING = STATE / 'queue' / 'running'
DONE = STATE / 'queue' / 'done'
LOGS = STATE / 'queue' / 'logs'
LEDGER = STATE / 'gpu_jobs.jsonl'
GPU_LOCK = STATE / 'gpu.lock'
WORKER_LOCK = STATE / 'queue' / 'worker.lock'

def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00','Z')

def ensure_dirs():
    for d in (STATE, PENDING, RUNNING, DONE, LOGS, STATE / 'queue'):
        d.mkdir(parents=True, exist_ok=True)

def atomic_write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    os.replace(tmp, path)

def ledger(event):
    ensure_dirs()
    with LEDGER.open('a', encoding='utf-8') as f:
        f.write(json.dumps(event, ensure_ascii=False) + '\n')

def read_json(p):
    return json.loads(p.read_text())

def load_job(jid):
    for d in (PENDING, RUNNING, DONE):
        p = d / f'{jid}.json'
        if p.exists(): return p, read_json(p)
    return None, None

def submit(args):
    ensure_dirs()
    jid = args.id or f'job_{datetime.now().strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}'
    existing, _ = load_job(jid)
    if existing:
        print(f'ERROR: job id already exists: {existing}', file=sys.stderr); return 2
    script = Path(args.script).resolve()
    if not script.is_file():
        print(f'ERROR: script missing: {script}', file=sys.stderr); return 2
    job = {
        'id': jid, 'name': args.name or jid, 'priority': int(args.priority),
        'script': str(script), 'cwd': args.cwd or str(Path.cwd()), 'timeout_s': int(args.timeout),
        'env': dict(args.env or []), 'submit_time': utcnow(), 'submit_unix': time.time(),
        'retry_count': 0, 'max_retries': int(args.max_retries), 'status': 'PENDING',
    }
    atomic_write_json(PENDING / f'{jid}.json', job)
    ledger({'event':'submit','job_id':jid,'name':job['name'],'priority':job['priority'],'ts':job['submit_time']})
    print(jid); return 0

def pick_next():
    items = []
    for p in PENDING.glob('*.json'):
        try:
            j = read_json(p); items.append((j.get('priority',0), j.get('submit_unix',0), p.name, j))
        except Exception:
            continue
    if not items: return None
    # higher priority first; earlier submit breaks ties
    items.sort(key=lambda x: (-x[0], x[1], x[2]))
    return items[0][3]

def make_lock_payload(job, pid):
    return {'job_id': job['id'], 'name': job['name'], 'pid': pid, 'acquired_utc': utcnow()}

def run_job(job, lf):
    jid = job['id']
    pend = PENDING / f'{jid}.json'
    job['status'] = 'RUNNING'
    job['acquire_time'] = utcnow(); job['start_time'] = utcnow(); job['pid'] = os.getpid()
    atomic_write_json(RUNNING / f'{jid}.json', job)
    try: pend.unlink()
    except FileNotFoundError: pass
    logp = LOGS / f'{jid}.log'
    # persistent lock payload (flock is on an open fd separately)
    GPU_LOCK.write_text(json.dumps(make_lock_payload(job, os.getpid())))
    ledger({'event':'acquire','job_id':jid,'name':job['name'],'ts':job['acquire_time'],'pid':os.getpid()})
    env = os.environ.copy()
    for kv in job.get('env') or []:
        if '=' in kv:
            k,v = kv.split('=',1); env[k]=v
    rc = None; err = None; t0=time.time()
    with logp.open('ab') as log:
        log.write(f'=== V16 GPU JOB {jid} name={job["name"]} start={utcnow()} ===\n'.encode())
        log.flush()
        try:
            # start_new_session puts bash + all grandchildren in a dedicated process group.
            # On timeout, kill the WHOLE group (the old subprocess.run(timeout=) only
            # killed the bash wrapper and left python workers orphaned).
            proc = subprocess.Popen(['/bin/bash', job['script']], cwd=job.get('cwd') or str(Path.cwd()),
                                    env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = proc.wait(timeout=job.get('timeout_s') or None)
            except subprocess.TimeoutExpired:
                rc = 124; err = 'timeout'
                try: os.killpg(proc.pid, 9)
                except Exception: pass
                try: proc.wait(timeout=15)
                except Exception: pass
        except Exception as e:
            rc = 125; err = repr(e); traceback.print_exc()
        log.write(f'\n=== V16 GPU JOB {jid} exit={rc} end={utcnow()} elapsed={round(time.time()-t0,3)}s ===\n'.encode())
        log.flush()
    finish = utcnow()
    job['finish_time'] = finish; job['exit_code'] = rc; job['wall_s'] = round(time.time()-t0,3)
    job['program_success'] = (rc == 0); job['status'] = 'SUCCESS' if rc == 0 else 'FAILED'
    if err: job['error'] = err
    # optional verdict supplied by the job at a path specified in job['verdict_path']?
    # We read a conventional file: <id>.verdict.json in state-v16/verdicts
    vp = STATE / 'verdicts' / f'{jid}.json'
    if vp.is_file():
        try:
            v = read_json(vp); job['scientific_verdict'] = v.get('verdict', v.get('status','UNKNOWN')); job['verdict_path']=str(vp); job['verdict_detail']=v
        except Exception as e: job['scientific_verdict']='VERDICT_READ_ERROR'; job['verdict_error']=str(e)
    else:
        job['scientific_verdict'] = 'NOT_EVALUATED'
    try:
        job['output_log_sha256'] = hashlib.sha256(logp.read_bytes()).hexdigest()
        job['output_log_bytes'] = logp.stat().st_size
    except Exception: pass
    atomic_write_json(DONE / f'{jid}.json', job)
    try: (RUNNING / f'{jid}.json').unlink()
    except FileNotFoundError: pass
    ledger({'event':'finish','job_id':jid,'name':job['name'],'ts':finish,'exit_code':rc,'wall_s':job['wall_s'],
            'scientific_verdict':job['scientific_verdict'],'output_log_sha256':job.get('output_log_sha256')})
    try: GPU_LOCK.write_text('')
    except Exception: pass
    print(f'DONE {jid} rc={rc} wall={job["wall_s"]}s verdict={job["scientific_verdict"]}', flush=True)
    return rc

def recover_stale():
    # any RUNNING job whose pid no longer exists is interrupted; requeue if retries remain
    for p in list(RUNNING.glob('*.json')):
        try: j = read_json(p)
        except Exception: continue
        pid = j.get('pid')
        alive = False
        if pid:
            try: os.kill(int(pid), 0); alive = True
            except Exception: alive = False
        if alive: continue
        j['status']='INTERRUPTED'; j['finish_time']=utcnow(); j['exit_code']=-9
        j['program_success']=False; j['scientific_verdict']='NOT_EVALUATED'
        p.unlink(missing_ok=True)
        if j.get('retry_count',0) < j.get('max_retries',0):
            j['retry_count']=j.get('retry_count',0)+1; j['status']='PENDING'; j.pop('pid',None)
            atomic_write_json(PENDING / f'{j["id"]}.json', j)
            ledger({'event':'requeue_interrupted','job_id':j['id'],'ts':utcnow(),'retry_count':j['retry_count']})
        else:
            atomic_write_json(DONE / f'{j["id"]}.json', j)
            ledger({'event':'interrupted','job_id':j['id'],'ts':utcnow()})

def worker_loop(once=False):
    ensure_dirs()
    wf = WORKER_LOCK.open('a+')
    try:
        fcntl.flock(wf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('worker already running', flush=True); return 0
    wf.seek(0); wf.write(str(os.getpid())); wf.flush()
    recover_stale()
    while True:
        job = pick_next()
        if job is None:
            if once: return 0
            time.sleep(2); continue
        # GPU lock is exclusive and also protects against external misuse
        gpu_fd = GPU_LOCK.open('a+')
        try:
            fcntl.flock(gpu_fd.fileno(), fcntl.LOCK_EX)
            run_job(job, gpu_fd)
        finally:
            try: fcntl.flock(gpu_fd.fileno(), fcntl.LOCK_UN)
            except Exception: pass
            gpu_fd.close()
        if once: return 0

def cmd_status():
    ensure_dirs()
    print('STATE', STATE)
    print('pending', len(list(PENDING.glob('*.json'))), 'running', len(list(RUNNING.glob('*.json'))), 'done', len(list(DONE.glob('*.json'))))
    for d in (RUNNING, PENDING, DONE):
        for p in sorted(d.glob('*.json')):
            try:
                j=read_json(p); print(d.name.lower(), j.get('id'), 'prio', j.get('priority'), 'rc', j.get('exit_code'), 'verdict', j.get('scientific_verdict'), j.get('name'))
            except Exception: pass
    return 0

def cmd_wait(args):
    p = DONE / f'{args.id}.json'
    t0=time.time()
    while time.time()-t0 < args.timeout:
        if p.exists():
            print(p.read_text()); return 0
        time.sleep(2)
    print(f'TIMEOUT waiting for {args.id}', file=sys.stderr); return 124

def main():
    ap = argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd', required=True)
    s=sub.add_parser('submit'); s.add_argument('--id'); s.add_argument('--name'); s.add_argument('--priority', type=int, default=100); s.add_argument('--script', required=True); s.add_argument('--cwd'); s.add_argument('--timeout', type=int, default=0); s.add_argument('--max-retries', type=int, default=0); s.add_argument('--env', action='append'); s.set_defaults(fn=submit)
    sub.add_parser('daemon').set_defaults(fn=lambda a: worker_loop(False))
    sub.add_parser('run-once').set_defaults(fn=lambda a: worker_loop(True))
    sub.add_parser('status').set_defaults(fn=lambda a: cmd_status())
    w=sub.add_parser('wait'); w.add_argument('--id', required=True); w.add_argument('--timeout', type=int, default=3600); w.set_defaults(fn=cmd_wait)
    a=ap.parse_args(); return a.fn(a)
if __name__ == '__main__': raise SystemExit(main())
