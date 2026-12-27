#!/usr/bin/env python3
"""F12 clean-clone verification for MISSION YuE2 INT8 1.6 (v1.6 branch)."""
import tempfile
import argparse, hashlib, json, re, subprocess, sys, time
from pathlib import Path

REPO_REL = 'research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final'
MANIFEST_SKIP = {'MANIFEST_SHA256.txt', 'PUBLICATION_MANIFEST.json', 'REMOTE_VERIFICATION.json'}
EXPECTED_GATES = ['BASELINE_INTEGRITY','ENVIRONMENT_IDENTITY','B1_GPU_EXECUTED','INT8_REFERENCE_VALIDATED','INT8_FIRST_DIVERGENCE_IDENTIFIED','INT8_ACTIVATION_NUMERICS','INT8_FORCED_REPLAY','INT8_PRODUCTION_PERFORMANCE','VAE_COMPLETE_PAIRING','VAE_NUMERICS','VAE_REPEATABILITY','VAE_WINNER_STABILITY','ASR_BATCH_CAUSAL_EXPERIMENT','ASR_ENVIRONMENT_ISOLATION','NATIVE_PER_ANOMALY_AUDIT','R_B_PERFORMANCE_ABLATION','HIP_GRAPH_REGRESSION','FOUR_METRIC_COVERAGE','WINNER_SELECTION_CORRECTNESS','RTF_COHORT_CORRECTNESS','BLOG_CLAIMS_AUDITED','GITHUB_PUBLISHED','REMOTE_VERIFIED']

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1<<20), b''): h.update(c)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--clone',required=True); ap.add_argument('--sha',required=True); ap.add_argument('--out',required=True)
    a=ap.parse_args(); clone=Path(a.clone).resolve(); E=clone/REPO_REL
    out={'schema':'yue2-v16-remote-verification/1','verified_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'clone':'clean-checkout','expected_sha':a.sha,'repo':'https://github.com/AIwork4me/YuE2-ROCm-Research'}; errors=[]
    def run(cmd,cwd=None,timeout=600):
        p=subprocess.run(cmd,cwd=str(cwd or clone),capture_output=True,text=True,timeout=timeout); return p.returncode,p.stdout,p.stderr
    rc,head,_=run(['git','rev-parse','HEAD']); head=head.strip(); out['clone_head']=head; out['head_matches_sha']=head==a.sha
    if head!=a.sha: errors.append('clone head mismatch')
    rc,log1,_=run(['git','log','-1','--format=%H %s']); out['commit_subject']=log1.strip()
    rc, status, _ = run(['git','status','--porcelain','--untracked-files=no'])
    if rc or status: errors.append('tracked files differ from committed tree')
    # manifest
    ep=E/'MANIFEST_SHA256.txt'; entries=[]; bad=[]; miss=[]; mismatch=[]
    for line in ep.read_text().splitlines():
        if not line.strip(): continue
        try: want,rel=line.split('  ',1)
        except ValueError: bad.append(line); continue
        entries.append((want,rel))
        if rel.startswith('/') or '..' in Path(rel).parts or not rel.startswith(REPO_REL+'/'): bad.append(rel); continue
        p=clone/rel
        if not p.is_file(): miss.append(rel); continue
        got=sha(p)
        if got!=want: mismatch.append({'path':rel,'want':want,'got':got})
    out['manifest']={'entries':len(entries),'n_bad_path':len(bad),'n_missing':len(miss),'n_mismatch':len(mismatch),'bad_path':bad[:20],'missing':miss[:20],'mismatch':mismatch[:20]}
    out['manifest_sha256']=sha(ep); out['manifest_entries']=len(entries); out['manifest_sha256_file_bytes']=ep.stat().st_size
    if len(entries) != len(set(rel for _, rel in entries)): errors.append('duplicate manifest path')
    if bad or miss or mismatch: errors.append('manifest verification failed')
    mset={str(Path(rel).relative_to(REPO_REL)) for _,rel in entries}
    actual=set()
    for p in E.rglob('*'):
        if p.is_file() and p.name not in MANIFEST_SKIP and '__pycache__' not in p.parts and p.suffix!='.pyc': actual.add(str(p.relative_to(E)))
    out['n_extra']=len(actual-mset); out['extra_files_not_in_manifest']=sorted(actual-mset)[:50]; out['manifest_missing_from_clone_files']=sorted(mset-actual)[:20]
    if actual!=mset: errors.append('clone file set != manifest set')
    public = json.loads((E/'PUBLICATION_MANIFEST.json').read_text())
    records = {row['path']: row for row in public['files']}
    if (len(entries) != public['n_files_public'] or len(records) != len(public['files'])
            or set(records) != mset or public['n_bytes_public'] != sum(r['bytes'] for r in records.values())
            or any(records[str(Path(rel).relative_to(REPO_REL))]['sha256'] != want
                   or records[str(Path(rel).relative_to(REPO_REL))]['bytes'] != (clone/rel).stat().st_size
                   for want, rel in entries)):
        errors.append('publication manifest disagreement')
    projection = json.loads((E/'analysis/PUBLIC_PROJECTION.json').read_text())
    base = E.parents[1]
    exports = projection['files']
    if (len({item['public_path'] for item in exports}) != len(exports)
            or len(exports) != 376 or clone/projection['root'] != base):
        errors.append('public projection size, uniqueness or root')
    invalid = []
    for item in exports:
        path = (base/item['public_path']).resolve()
        if not path.is_relative_to(base) or not path.is_file() or sha(path) != item['public_sha256']:
            invalid.append(item['public_path'])
    out['public_projection'] = {'files': len(exports), 'mismatch': len(invalid)}
    if invalid: errors.append('public projection mismatch')
    out['public_cpu_checks'] = {}
    for script, flags in [('scripts/v16_f07_analysis.py', []),
                          ('scripts/v16_f07_replay_analysis.py', ['--check']),
                          ('scripts/v16_natural_rtf.py', ['--check']),
                          ('analysis/f08_v16/f08_recompute.py', ['--check']),
                          ('tests/test_v16_public_checks.py', [])]:
        rc, stdout, stderr = run([sys.executable, '-B', str(E/script), *flags])
        out['public_cpu_checks'][script] = rc
        if rc: errors.append('CPU check failed ' + script)
    # A prior success receipt must never stand in for the current run.
    tmp = tempfile.TemporaryDirectory()
    fresh = Path(tmp.name) / 'recompute.json'
    r=subprocess.run([sys.executable,str(E/'scripts'/'v16_independent_recompute.py'),'--out',str(fresh)],cwd=clone,capture_output=True,text=True,timeout=1200)
    out['recompute_rc']=r.returncode; out['recompute_stderr_tail']=r.stderr[-500:]; out['recompute_stdout_tail']=r.stdout[-500:]
    try:
        rec=json.loads(fresh.read_text()); out['recompute']={'verdict':rec.get('verdict'),'n_errors':rec.get('n_errors'),'counts':rec.get('counts'),'checks':rec.get('checks')};
        if rec.get('n_errors')!=0 or rec.get('verdict')!='PASS' or r.returncode!=0: errors.append('independent recompute failed')
    except Exception as e: out['recompute_error']=str(e); errors.append('recompute output missing')
    r=subprocess.run([sys.executable,str(E/'tests'/'test_v16_f10_metrics.py')],cwd=clone,capture_output=True,text=True,timeout=600)
    out['f10_tests_rc']=r.returncode; out['f10_tests_tail']=(r.stdout+r.stderr)[-800:]; out['f10_tests_ok']=('OK' in (r.stdout+r.stderr) or 'PASS' in (r.stdout+r.stderr))
    if r.returncode!=0 or not out['f10_tests_ok']: errors.append('F10 tests failed')
    # final acceptance gate shape
    try:
        fa=json.loads((E/'FINAL_ACCEPTANCE.json').read_text()); gates=fa.get('gates',{}); out['gate_names_expected_ok']=(list(gates)==EXPECTED_GATES); out['gate_status']={k:(v.get('status') if isinstance(v,dict) else v) for k,v in gates.items()}; out['gate_counts']=fa.get('gate_counts'); out['judgements']=fa.get('judgements');
        if list(gates)!=EXPECTED_GATES: errors.append('gate names mismatch')
    except Exception as e: out['gate_error']=str(e); errors.append('FINAL_ACCEPTANCE unreadable')
    if fa['anchors']['manifest_entry_count'] != len(entries): errors.append('declared manifest entry count')
    # graph recompute consistency
    try:
        g=json.loads((E/'analysis'/'f08_v16'/'GRAPH_RECOMPUTE_V16.json').read_text()); c=g['counts']; out['graph_checks']={'warmup_excluded_requests':c['request_begin_excl_warmup']==18,'ar_warmup_excluded':c['ar_replays_excl_warmup']==42547,'nar_warmup_excluded':c['nar_replays_excl_warmup']==1152,'ar_all':c['ar_replays_all']==43701,'nar_all':c['nar_replays_all']==1216,'accounting_all':c['ar_accounting_reconciled']==19};
        if not all(out['graph_checks'].values()): errors.append('graph recompute numbers mismatch')
    except Exception as e: out['graph_error']=str(e); errors.append('graph recompute missing')
    # doc relative link check
    broken=[]; n_links=0
    for md in E.rglob('*.md'):
        text=md.read_text(errors='ignore')
        for m in re.finditer(r'\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)', text):
            t=m.group(1).strip('<>')
            if t.startswith(('http:','https:','mailto:','data:')): continue
            n_links+=1; tgt=(md.parent/t).resolve(); alt=(E/t).resolve()
            if not tgt.exists(): broken.append({'md':str(md.relative_to(E)),'target':t})
    out['doc_links']={'n_relative_links':n_links,'n_broken':len(broken),'broken_sample':broken[:30]}; out['doc_links_ok']=not broken
    if broken: errors.append('broken document links')
    rc, status, _ = run(['git','status','--porcelain','--untracked-files=no'])
    if rc or status: errors.append('verification changed tracked files')
    out['errors']=errors; out['verdict']='PASS' if not errors else 'FAIL'
    tmp.cleanup()
    Path(a.out).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'verdict':out['verdict'],'head_matches_sha':out['head_matches_sha'],'manifest':out['manifest'],'n_extra':out['n_extra'],'recompute':out.get('recompute',{}).get('verdict'),'tests_ok':out['f10_tests_ok'],'graph_checks':out.get('graph_checks'),'doc_links':out['doc_links'],'errors':errors},indent=1)[:5000])
    return 0 if not errors else 2
if __name__=='__main__': sys.exit(main())
