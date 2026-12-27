#!/usr/bin/env python3
import json,csv,collections,hashlib,pathlib
import argparse, gzip
parser = argparse.ArgumentParser(description="Reconcile F08 directly against the exported replay events")
parser.add_argument("--check", action="store_true", help="compare without overwriting the frozen report")
args = parser.parse_args()
O=pathlib.Path(__file__).resolve().parent
source=O.parents[1]/"analysis/f02/raw/graph_replay_events_instrumented.jsonl.gz"
raw=gzip.decompress(source.read_bytes())
ev=[json.loads(line) for line in raw.splitlines() if line.strip()]
by=collections.Counter(e['event'] for e in ev)
begin=[e for e in ev if e['event']=='request_begin']; end=[e for e in ev if e['event']=='request_end']; acct=[e for e in ev if e['event']=='ar_accounting']
warm=lambda e:'warmup' in str(e.get('request_id','')).lower()
warm_ids=sorted({e['request_id'] for e in begin if warm(e)})
non=[e for e in begin if not warm(e)]
ar=[e for e in ev if e['event']=='ar_replay']; nar=[e for e in ev if e['event']=='nar_velocity_replay']
ar_w=sum(warm(e) for e in ar); nar_w=sum(warm(e) for e in nar)
counts={'request_begin_all':len(begin),'request_begin_excl_warmup':len(non),'warmup_request_ids':warm_ids,'ar_replays_all':len(ar),'ar_replays_warmup':ar_w,'ar_replays_excl_warmup':len(ar)-ar_w,'nar_replays_all':len(nar),'nar_replays_warmup':nar_w,'nar_replays_excl_warmup':len(nar)-nar_w,'ar_accounting_rows':len(acct),'ar_accounting_reconciled':sum(bool(e.get('reconciliation_ok')) for e in acct)}
# per request event counts
reqs=collections.defaultdict(lambda:collections.Counter())
for e in ev:
 rid=e.get('request_id');
 if rid: reqs[rid][e['event']]+=1
# counts from request_end
endcounts={e['request_id']:e.get('counts',{}) for e in end}
# graph kinds
captures=[e for e in ev if e['event']=='graph_capture_start'];
cap_by=collections.Counter(e.get('graph_kind') for e in captures)
replays_by_kind=collections.Counter(e.get('graph_kind') for e in ar+nar)
paths=collections.Counter(e.get('path') for e in ev if e['event']=='ar_path')
cache_res=collections.Counter(e.get('result') for e in ev if e['event']=='graph_cache_acquire')
evict=sum(1 for e in ev if e['event']=='graph_eviction'); recapture=sum(1 for e in captures if e.get('recapture'))
topk=collections.Counter(e.get('path') for e in ev if e['event']=='topk_call')
scopes=collections.Counter((e.get('scope') or e.get('outer_scope') or '') for e in ev if e['event']=='topk_call')
# reconcile warm-excluded per request from event raw vs request_end counts
mismatch=[]
for rid in sorted(reqs):
 c=endcounts.get(rid)
 if not c: continue
 for k,event_name in [('ar_replays_total','ar_replay'),('nar_velocity_replays','nar_velocity_replay'),('topk_calls','topk_call')]:
  if c.get(k)!=reqs[rid][event_name]: mismatch.append({'request_id':rid,'metric':k,'request_end':c.get(k),'raw_events':reqs[rid][event_name]})
# accounting: sum total observed vs event count
sum_ar_obs=sum(e.get('total_replays_observed',0) for e in acct); sum_ar_exp=sum(e.get('total_replays_expected',0) for e in acct)
# ar replay phase totals
phase=collections.Counter(e.get('phase') for e in ar); phase_nowarm=collections.Counter(e.get('phase') for e in ar if not warm(e))
out={'schema':'yue2-v16-f08-graph-recompute/1','event_file_sha256':hashlib.sha256(raw).hexdigest(),'event_count':len(ev),'counts':counts,'captures_by_kind':dict(cap_by),'recapture_captures':recapture,'ar_paths':dict(paths),'cache_acquire_results':dict(cache_res),'graph_evictions':evict,'topk_paths':dict(topk),'topk_scopes':dict(scopes),'ar_phase_all':dict(phase),'ar_phase_excl_warmup':dict(phase_nowarm),'accounting_sum_observed':sum_ar_obs,'accounting_sum_expected':sum_ar_exp,'per_request_end_vs_raw_mismatches':mismatch,'per_request_counts':{rid:dict(reqs[rid]) for rid in sorted(reqs)}}
out["topk_scope_counts"]=dict(collections.Counter("+".join(e.get("scopes", [])) for e in ev if e["event"]=="topk_call"))
report=O/'GRAPH_RECOMPUTE_V16.json'
if args.check:
    if out != json.loads(report.read_text()) or mismatch:
        raise SystemExit("F08 event reconciliation failed")
else:
    report.write_text(json.dumps(out,indent=1)+'\n')
print(json.dumps({k:out[k] for k in ('counts','captures_by_kind','recapture_captures','ar_paths','cache_acquire_results','graph_evictions','topk_paths','topk_scopes','ar_phase_all','ar_phase_excl_warmup','accounting_sum_observed','accounting_sum_expected','per_request_end_vs_raw_mismatches')},indent=1))
