#!/usr/bin/env python3
"""F04 report part 2: quality, complete pairing, winner stability, groups."""
import json, statistics, difflib
from pathlib import Path
F=Path('/home/rocm/yue2-int8-blog-1.4/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.6/rx7900xtx-blog-final')
A=F/'analysis/f04_vae_v16'
def J(n): return json.loads((A/n).read_text())
def m(xs): return sum(xs)/len(xs) if xs else None
def md(xs): return statistics.median(xs) if xs else None
def sf(x,n=2): return 'n/a' if x is None else f'{x:.{n}f}'

pr=J('PREREGISTRATION_V16_F04.json'); q=J('V16_F04_QUALITY_ANALYSIS.json')
HA=set(pr['selection']['reporting_groups']['history_anomaly']); RG=set(pr['selection']['reporting_groups']['representative']); ORIG=set(pr['selection']['required_original7'])
rows=q['candidate_rows']; P=q['prompt_results']
for c in rows: c['rg']='history_anomaly' if c['prompt_index'] in HA else 'representative'
L=[]; a=L.append
a('## 4. Quality — complete 4-arm evaluation (24 prompts × {c0,c1} × {V0,V1})')
a('')
a('**Design.** Every prompt has four arms: V0-c0, V0-c1, V1-c0, V1-c1. Every arm gets (A) historical Transformers fallback PER (4 real ASR repeats), (B) formal Native ROCm vLLM PER (4 real ASR repeats), and SongBench, MuQ-MuLan, AllMusicCaps. V1 audio is byte-identical to the frozen v1.4 formal candidate audio (proof below), so the frozen v1.4 fallback PER / four-metric ledger and v1.5 native PER ledger are the V1 arm values. All 48 V0 arms are newly evaluated (fallback PER, native PER, 3 metrics).')
a('')
a('**V1 identity proof.** 48/48 V1 decodes reproduce the formal v1.4 audio: FLAC sha256, PCM24 sha256, and interleaved-float32 sha256 all equal; boundary+anchor fp32 equals v1.5. (see V1_IDENTITY_CHECK.json) → reuse of frozen V1 scores is identity-proven, not caching.')
a('')
# completeness counts
def nn(key): return sum(1 for c in rows if c.get(key) is not None)
a('**Completeness.**')
a('')
a('| cell | n / 48 |')
a('|---|---|')
for k in ['native_v0_per','native_v1_per','fallback_v0_per','fallback_v1_per','songbench_v0','songbench_v1','mulan_v0','mulan_v1','allmusiccaps_v0','allmusiccaps_v1']:
    a(f'| {k} | {nn(k)} |')
a('')
a('All 24 prompts x 4 arms = 96 arms complete: `VAE_COMPLETE_PAIRING` = PASS.' if all(nn(k)==48 for k in ['native_v0_per','native_v1_per','fallback_v0_per','fallback_v1_per','songbench_v0','songbench_v1','mulan_v0','mulan_v1','allmusiccaps_v0','allmusiccaps_v1']) else 'INCOMPLETE CELLS PRESENT — see table.')
a('')
# PER deltas
def dstat(key):
    ds=[c[key] for c in rows if c.get(key) is not None]
    if not ds: return None
    return {'n':len(ds),'mean':m(ds),'median':md(ds),'min':min(ds),'max':max(ds),'gt1':sum(1 for x in ds if abs(x)>1),'gt5':sum(1 for x in ds if abs(x)>5),'v0_worse':sum(1 for x in ds if x>0)}
a('**Per-candidate PER delta (V0 minus V1, percentage points; positive = V0 worse).**')
a('')
a('| slice | n | mean | median | min | max | |Δ|>1pp | |Δ|>5pp | V0 worse |')
a('|---|---|---|---|---|---|---|---|---|')
for bk in ['native','fallback']:
    for g in ['all','history_anomaly','representative']:
        if g=='all': ds=[c for c in rows]; nm='all'
        else: ds=[c for c in rows if c['rg']==g]; nm=g
        key=bk+'_delta_pp'
        vals=[c[key] for c in ds if c.get(key) is not None]
        if not vals: continue
        s=dstat_for= {'n':len(vals),'mean':m(vals),'median':md(vals),'min':min(vals),'max':max(vals),'gt1':sum(1 for x in vals if abs(x)>1),'gt5':sum(1 for x in vals if abs(x)>5),'v0_worse':sum(1 for x in vals if x>0)}
        a(f'| {bk} {nm} | {s["n"]} | {sf(s["mean"])} | {sf(s["median"])} | {sf(s["min"])} | {sf(s["max"])} | {s["gt1"]} | {s["gt5"]} | {s["v0_worse"]} |')
a('')
for bk in ['native','fallback']:
    dd=[(c.get(bk+'_delta_pp'),c['slot']) for c in rows if c.get(bk+'_delta_pp') is not None]
    if dd:
        dd.sort(key=lambda x:-abs(x[0])); a(f'Top |ΔPER| {bk}: ' + ', '.join(f'{s} {d:+.2f}pp' for d,s in dd[:8]))
a('')
# text changes
a('**ASR text changes (selected repeat text, V0 vs V1, same evaluator).**')
a('')
for bk in ['native','fallback']:
    same=sum(1 for c in rows if c.get(bk+'_text_same') is True); tot=sum(1 for c in rows if c.get(bk+'_text_same') is not None)
    ch=[c['slot'] for c in rows if c.get(bk+'_text_same') is False]
    a(f'- {bk}: selected text equal {same}/{tot}; changed slots ({len(ch)}): {ch[:60]}')
a('')
# truncation/empty
a('**Truncation / empty.**')
a('')
for bk in ['native','fallback']:
    v0t=sum(1 for c in rows if (c.get(bk+'_v0_trunc') or 0)>0); v1t=sum(1 for c in rows if (c.get(bk+'_v1_trunc') or 0)>0)
    newt=[c['slot'] for c in rows if (c.get(bk+'_v0_trunc') or 0)>0 and (c.get(bk+'_v1_trunc') or 0)==0]
    res=[c['slot'] for c in rows if (c.get(bk+'_v0_trunc') or 0)==0 and (c.get(bk+'_v1_trunc') or 0)>0]
    v0e=sum(1 for c in rows if (c.get(bk+'_v0_empty') or 0)>0); v1e=sum(1 for c in rows if (c.get(bk+'_v1_empty') or 0)>0)
    a(f'- {bk}: arms with any truncated repeat — V0 {v0t}, V1 {v1t}; new on V0 {newt}; resolved on V0 {res}; arms with empty — V0 {v0e}, V1 {v1e}.')
a('')
# winner flips
a('**Winner flips and winner margins.** Winner = candidate minimizing the frozen tuple `(PER, edits, |hyp−ref|, candidate_index)`.')
a('')
for bk in ['native','fallback']:
    fl=q['flips_'+bk]
    a(f'- **{bk}: {len(fl)}/24 winner flips** → prompts {fl}')
a('')
a('| evaluator | prompt | group | V0 c0 / c1 % | V0 winner | V1 c0 / c1 % | V1 winner | margin V0 pp | margin V1 pp | noise max pp | flip beyond noise? |')
a('|---|---|---|---|---|---|---|---|---|---|---|')
for bk in ['native','fallback']:
    for pi in q['flips_'+bk]:
        rec=P[str(pi)]; ar=rec['arms']
        def pe(v,c): return ar[f'{v}_{c}'][bk]['per']*100
        def rng(v,c): return (max(ar[f'{v}_{c}'][bk]['pers'])-min(ar[f'{v}_{c}'][bk]['pers']))*100
        noise=max(rng(v,c) for v in ['V0','V1'] for c in ['c0','c1'])
        m0=rec['winner_margin_pp'][bk]['V0']; m1=rec['winner_margin_pp'][bk]['V1']
        beyond=(min(m0,m1) > noise)
        a(f'| {bk} | {pi} | {"hist" if pi in HA else "rep"} | {pe("V0","c0"):.2f} / {pe("V0","c1"):.2f} | c{rec["winners"][bk]["V0"]} | {pe("V1","c0"):.2f} / {pe("V1","c1"):.2f} | c{rec["winners"][bk]["V1"]} | {m0:.2f} | {m1:.2f} | {noise:.2f} | {beyond} |')
a('')
a('Winner margins for all 24 prompts (same evaluator):')
a('')
a('| prompt | group | native margin V0 | native margin V1 | fallback margin V0 | fallback margin V1 |')
a('|---|---|---|---|---|---|')
for pi in sorted(map(int,P)):
    rec=P[str(pi)]; wm=rec['winner_margin_pp']
    a(f'| {pi} | {"hist" if pi in HA else "rep"} | {wm["native"]["V0"]:.2f} | {wm["native"]["V1"]:.2f} | {wm["fallback"]["V0"]:.2f} | {wm["fallback"]["V1"]:.2f} |')
a('')
# 4-metric differences
a('**4-metric differences (V0 minus V1 per candidate; SongBench Global Avg, MuQ-MuLan, AllMusicCaps).**')
a('')
a('| metric | n | mean Δ | median Δ | min Δ | max Δ | |Δ|>0.01 | V0 higher |')
a('|---|---|---|---|---|---|---|---|')
for k in ['songbench','mulan','allmusiccaps']:
    ds=[c.get(k+'_delta') for c in rows if c.get(k+'_delta') is not None]
    a(f'| {k} | {len(ds)} | {sf(m(ds),5)} | {sf(md(ds),5)} | {sf(min(ds),5)} | {sf(max(ds),5)} | {sum(1 for x in ds if abs(x)>0.01)} | {sum(1 for x in ds if x>0)} |')
a('')
# self repeat noise
a('**V0/V1 self-repeat noise (within-arm, 4 ASR repeats).**')
a('')
for bk in ['native','fallback']:
    r0=[c.get(bk+'_v0_repeat_range_pp') for c in rows if c.get(bk+'_v0_repeat_range_pp') is not None]
    r1=[c.get(bk+'_v1_repeat_range_pp') for c in rows if c.get(bk+'_v1_repeat_range_pp') is not None]
    d0=[c.get(bk+'_v0_text_distinct') for c in rows if c.get(bk+'_v0_text_distinct') is not None]
    d1=[c.get(bk+'_v1_text_distinct') for c in rows if c.get(bk+'_v1_text_distinct') is not None]
    a(f'- {bk}: per-range pp V0 mean {sf(m(r0),3)} max {sf(max(r0) if r0 else None,3)}; V1 mean {sf(m(r1),3)} max {sf(max(r1) if r1 else None,3)}; arms with >1 distinct text V0 {sum(1 for x in d0 if x>1)}/48, V1 {sum(1 for x in d1 if x>1)}/48.')
a('')
# group summary
a('**History-anomaly vs representative groups (reported separately).**')
a('')
a('| group | prompts | candidates | native mean Δ | native max |Δ| | native flips | fallback flips | text changes (native) | new trunc (native) | songbench mean Δ | mulan mean Δ | allmusiccaps mean Δ |')
a('|---|---|---|---|---|---|---|---|---|---|---|---|')
for g in ['history_anomaly','representative']:
    rs=[c for c in rows if c['rg']==g]
    nv=[c['native_delta_pp'] for c in rs if c.get('native_delta_pp') is not None]
    fbn=sum(1 for pi in q['flips_native'] if pi in (HA if g=='history_anomaly' else RG)); fbf=sum(1 for pi in q['flips_fallback'] if pi in (HA if g=='history_anomaly' else RG))
    tc=sum(1 for c in rs if c.get('native_text_same') is False); nt=sum(1 for c in rs if (c.get('native_v0_trunc') or 0)>0 and (c.get('native_v1_trunc') or 0)==0)
    sb=[c['songbench_delta'] for c in rs if c.get('songbench_delta') is not None]; mu=[c['mulan_delta'] for c in rs if c.get('mulan_delta') is not None]; ac=[c['allmusiccaps_delta'] for c in rs if c.get('allmusiccaps_delta') is not None]
    a(f'| {g} | {len(set(c["prompt_index"] for c in rs))} | {len(rs)} | {sf(m(nv))} | {sf(max([abs(x) for x in nv]) if nv else None)} | {fbn} | {fbf} | {tc} | {nt} | {sf(m(sb),4)} | {sf(m(mu),4)} | {sf(m(ac),4)} |')
a('')
# original 7 table
a('**Original 7 prompts: complete 4-arm table (native PER %, fallback PER %), winner.**')
a('')
a('| prompt | V0-c0 native | V0-c1 native | V1-c0 native | V1-c1 native | V0 winner | V1 winner | flip | V0-c0 fb | V0-c1 fb | V1-c0 fb | V1-c1 fb |')
a('|---|---|---|---|---|---|---|---|---|---|---|---|')
for pi in sorted(ORIG):
    rec=P[str(pi)]; ar=rec['arms']
    def pc(v,c,bk): return ar[f'{v}_{c}'][bk]['per']*100
    w=rec['winners']['native']; wf=rec['winners']['fallback']
    a(f'| {pi} | {pc("V0","c0","native"):.2f} | {pc("V0","c1","native"):.2f} | {pc("V1","c0","native"):.2f} | {pc("V1","c1","native"):.2f} | c{w["V0"]} | c{w["V1"]} | {rec["winner_flip"]["native"]} | {pc("V0","c0","fallback"):.2f} | {pc("V0","c1","fallback"):.2f} | {pc("V1","c0","fallback"):.2f} | {pc("V1","c1","fallback"):.2f} |')
a('')
# save
(A/'_report_quality.md').write_text('\n'.join(L)+'\n')
print('quality md lines',len(L))