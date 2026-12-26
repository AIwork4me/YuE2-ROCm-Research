#!/usr/bin/env python3
"""Publish latest partial scoring snapshot into all reviewer-facing summaries (dynamic, no hand numbers)."""
import json,pathlib,re,time,datetime
D=pathlib.Path(__file__).resolve().parents[1]
rc=json.loads((D/'analysis/recomputed_scores_summary_v14.json').read_text())
a=rc['aggregates']; n=rc['candidate_rows']; ar=rc['asr_repeats']; mr=rc['metric_rows']; sel=rc['selected_rows']
ts=sorted({json.loads(l)['slot_id'] for l in (D/'asr_repeats_B.jsonl').read_text().splitlines() if json.loads(l).get('truncated')})
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
zh=('> **最新计分快照（'+stamp+'，%d/384）：** 已对 %d 条正式候选完成 4/5 指标并独立复算（%d ASR repeats、%d 个候选指标值、%d 个选优 prompt；Q3O 仍缺）。选优 %d 条可描述性汇总：micro PER **%.4f%%**、mean SongBench **%.6f**、MuQ-MuLan **%.6f**、AllMusicCaps **%.6f**（n=%d，不外推）。全部表见 SCORING_RESULTS_LATEST.md。ASR 截断：%s（各 4/4, 4096 token 上限，保留未删）——须披露的弱项/异常，不是技术坏行。其余 %d 条候选和 Q3O 仍待完成。' % (n,n,ar,mr,sel,sel,a['micro_PER_pct'],a['mean_songbench_selected'],a['mean_mulan_selected'],a['mean_allmusiccaps_selected'],sel,'、'.join(ts),384-n))
en=('> **LATEST SCORING SNAPSHOT '+stamp+' (%d/384):** 4/5 metrics complete and independently recomputed for %d formal candidates: %d ASR repeats, %d candidate metric values, %d selected prompts; Q3O missing. Selected-%d descriptive aggregates: micro PER **%.4f%%**, mean SongBench **%.6f**, MuQ-MuLan **%.6f**, AllMusicCaps **%.6f** (n=%d, not extrapolated). Full table: SCORING_RESULTS_LATEST.md. ASR truncations: %s (4/4 each, 4096-token cap, retained) — disclose, not a technical bad row. Remaining %d candidates and Q3O pending.' % (n,n,ar,mr,sel,sel,a['micro_PER_pct'],a['mean_songbench_selected'],a['mean_mulan_selected'],a['mean_allmusiccaps_selected'],sel,' and '.join(ts),384-n))
for f in ['FINAL_REPORT_ZH.md','BLOG_ZH.md']:
    p=D/f; ls=p.read_text().splitlines()
    ls=[zh if (x.startswith('> **最新计分快照') or x.startswith('> **计分更新')) else x for x in ls]
    p.write_text('\n'.join(ls)+'\n')
for f in ['BLOG_EN.md','TECHNICAL_BRIEF_EN.md']:
    p=D/f; ls=p.read_text().splitlines()
    ls=[en if (x.startswith('> **LATEST SCORING SNAPSHOT') or x.startswith('> **SCORING UPDATE')) else x for x in ls]
    p.write_text('\n'.join(ls)+'\n')
p=D/'README.md'; s=p.read_text()
s=re.sub(r'\*\*Status \([^\n]*', '**Status ('+stamp+'):** environment verified; generation in progress (**%d/384** formal B valid); four of five metrics scored for these %d and independently recomputed (SCORING_RESULTS_LATEST.md); Q3O still pending; not full WSB.'%(n,n), s)
p.write_text(s)
# evidence index: header, top, section6
p=D/'EVIDENCE_INDEX.md'; s=p.read_text()
s=re.sub(r'^# EVIDENCE_INDEX.*$', '# EVIDENCE_INDEX — v1.4（最新快照 '+stamp+'）', s, count=1, flags=re.M)
s=re.sub(r'\*\*This snapshot status.*?\*\*.*', '**This snapshot status ('+stamp+'):** environment PASS; **%d/384** formal generations valid; **4/5 metrics scored for those %d (%d ASR repeats, %d candidate metric values, %d selected prompts)** and independently recomputed; Q3O, %d candidates and full acceptance remain PENDING. Check STATUS.json, SCORING_STATUS.json, SCORING_RESULTS_LATEST.md and LIVE_PROGRESS.md for live numbers.'%(n,n,ar,mr,sel,384-n), s, count=1)
i=s.find('## 6.')
sec=('## 6. Scoring, selection and publishing (PARTIAL: 4/5 metrics for %d candidates)\n\n'%n +
 'Completed and independently recomputed: SCORING_RESULTS_LATEST.md, SCORING_STATUS.json, asr_repeats_B.jsonl (%d), metric_results_B.jsonl (%d), candidate_scores_B.csv (%d), selected_192_B.csv (%d), evidence/scoring/ (coverage/failures/copies), analysis/recomputed_scores_summary_v14.json.\n'%(ar,mr,n,sel) +
 'Missing: Q3O for all %d (24GB placement PENDING), the other %d candidates, %d ASR repeats, %d selections. See SCORING_RESULTS_LATEST.md for the partial selected-%d aggregates and the truncated-ASR anomalies (%s). No full-WSB quality claim. Remote readback is NOT_EXECUTED (no push/PR update).\n'%(n,384-n,1536-ar,192-sel,sel,', '.join(ts)))
if i>=0: s=s[:i]+sec
p.write_text(s)
# claims block
claims=('## '+stamp+' 最新计分主张（%d/384；4/5 指标；仍非全量 WSB）\n\n'%n +
 '| ID | 主张 | 证据 | 状态 |\n|---|---|---|---|\n' +
 '| C25 | %d/384 候选的 4 指标完成、%d 个 ASR repeats、%d 条选优 | SCORING_RESULTS_LATEST.md；candidate_scores_B.csv、selected_192_B.csv、asr_repeats_B.jsonl、metric_results_B.jsonl；analysis/recomputed_scores_summary_v14.json | PASS（仅 %d 条/%d prompt，非全量） |\n'%(n,ar,sel,n,sel) +
 '| C26 | 选优 %d 条：micro PER=%.4f%%、mean SongBench=%.6f、MuQ-MuLan=%.6f、AllMusicCaps=%.6f；Q3O=PENDING | analysis/recomputed_scores_summary_v14.json | PASS（描述性 n=%d；不外推） |\n'%(sel,a['micro_PER_pct'],a['mean_songbench_selected'],a['mean_mulan_selected'],a['mean_allmusiccaps_selected'],sel) +
 '| C27 | ASR 截断 repeats 所在：%s；各 4/4，finish_reason=length，4096 tokens，保留未删 | asr_repeats_B.jsonl | PASS（观测事实；非技术坏行） |\n'%'、'.join(ts) +
 '| C28 | ASR 后端全部 %d repeats 为 transformers-rocm-fallback，非 native vLLM | asr_repeats_B.jsonl | PASS（如实披露；NATIVE_PER 仍未过） |\n'%ar +
 '| C29 | 全量 1536 ASR / 1920 指标 / 192 选优 / Q3O 已完成 | 实际 %d / %d / %d / 0 | **REJECTED**（全量仍 PENDING） |\n'%(ar,mr,sel))
p=D/'BLOG_CLAIMS.md'; s=p.read_text(); i=re.search(r'^## .*最新计分主张.*$', s, flags=re.M)
if i: s=s[:i.start()]+claims
else: s=s.rstrip()+'\n\n'+claims
p.write_text(s)
# scoring status
st={'schema':'yue2-v14-scoring-status/1','updated_utc':stamp,'campaign_id':'YUE2-INT8-1.4-RX7900XTX-WSL2-B','status':'PARTIAL_4_OF_5_METRICS_%d_OF_384_CANDIDATES'%n,'evaluator_identity':'wsb_metrics-2026.09.09.2-rocm101-patched-v14','evaluator_release':'2026.09.09.2 (rebuilt with audited ROCm patches)','asr_backend':'transformers-rocm-fallback','counts':{'generation_valid':n,'generation_target':384,'asr_repeats':ar,'asr_repeats_target':1536,'candidate_metric_values':mr,'candidate_metric_values_target':1920,'selected_prompts':sel,'selected_prompts_target':192,'selected_metric_values':sel*4,'selected_metric_values_target':960,'q3o_values':0},'metrics_complete':['PER','SongBench','MuQ-MuLan','AllMusicCaps'],'metrics_missing':['Q3O'],'selection_recomputed':rc['recomputed_selection'],'aggregates_selected_current':a,'failures':{'count':n,'all_are':'Q3O metric_absent pending'},'truncated_asr_slots':ts,'partial_notes':['This is %d candidates from %d prompt pairs, not a representative benchmark sample.'%(n,sel),'ASR truncations: %s (4/4 each at 4096 tokens), retained.'%', '.join(ts),'No native vLLM; ASR transformers fallback only; no full-WSB or quality non-inferiority claim.','Q3O 24GB placement remains PENDING.']}
(D/'SCORING_STATUS.json').write_text(json.dumps(st,indent=2)+'\n')
print('published snapshot',stamp,n,sel,ar,mr,'trunc',ts)
