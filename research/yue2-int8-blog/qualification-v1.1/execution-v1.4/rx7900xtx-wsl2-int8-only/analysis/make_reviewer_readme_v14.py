#!/usr/bin/env python3
"""Regenerate the Windows delivery README_FOR_REVIEWER.md from the current v1.4 recompute summary."""
import json,pathlib,datetime
D=pathlib.Path(__file__).resolve().parents[1]
rc=json.loads((D/'analysis/recomputed_scores_summary_v14.json').read_text())
a=rc['aggregates']; n=rc['candidate_rows']; ar=rc['asr_repeats']; mr=rc['metric_rows']; sel=rc['selected_rows']
ts=sorted({json.loads(l)['slot_id'] for l in (D/'asr_repeats_B.jsonl').read_text().splitlines() if json.loads(l).get('truncated')})
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
p=pathlib.Path('/mnt/c/Users/Rocm/Desktop/YuE2/delivery/README_FOR_REVIEWER.md')
md = '# READ ME FIRST — YuE2 INT8 1.4 / RX 7900 XTX 24 GB / WSL2 review delivery\n\n'
md += '**Date:** '+stamp+' · **Campaign:** YUE2-INT8-1.4-RX7900XTX-WSL2-B  \n'
md += '**Status:** **PARTIAL — not full acceptance.** This is %d/384 candidates, not a completed 384-song benchmark.\n\n' % n
md += '## Current headline\n\n'
md += '- **%d/384 formal B generations valid**, all EOS/EOS.\n' % n
md += '- **%d real ASR repeats** (%d × 4); backend transformers-rocm-fallback only.\n' % (ar,n)
md += '- **%d candidate metric values** = %d × 4 of 5 metrics (PER, SongBench, MuQ-MuLan, AllMusicCaps). **Q3O = 0, pending.**\n' % (mr,n)
md += '- **%d selected prompts** (4-metric only: %d values of 960, Q3O absent).\n' % (sel,sel*4)
md += '- Selected-%d descriptive aggregates (n=%d; no CI; not extrapolated): **micro PER %.4f%%**, mean SongBench **%.6f**, mean MuQ-MuLan **%.6f**, mean AllMusicCaps **%.6f**.\n' % (sel,sel,a['micro_PER_pct'],a['mean_songbench_selected'],a['mean_mulan_selected'],a['mean_allmusiccaps_selected'])
md += '- ASR repeats truncated at 4096 tokens (4/4 each, finish_reason=length, retained): **%s**. Disclose as anomalies.\n' % ', '.join(ts)
md += '- Independent CPU recompute PASS_PARTIAL; 7 protocol tests OK; current SHA manifest verified on this copy.\n\n'
md += '## Read in this order\n\n'
md += '1. **SCORING_RESULTS_LATEST.md** — auto-generated all-candidate table, winners, anomalies.\n'
md += '2. **FINAL_REPORT_ZH.md** — full Chinese report (initial snapshot plus latest addendum).\n'
md += '3. **BLOG_ZH.md** / **BLOG_EN.md** — review drafts.\n'
md += '4. **EVIDENCE_INDEX.md** + **MANIFEST_SHA256.txt** — evidence map and hashes.\n'
md += '5. **AUTHOR_REVIEW.md**, **BLOG_CLAIMS.md**, **VRAM_24GB.md**, **NUMERICS.md**, **ACCELERATION_AUDIT.md**, **B4_SAFE_REVIEW.md**, **PR55_DIFF_AUDIT.md**, **INCIDENTS.md**.\n\n'
md += '## Critical caveats (must retain in any rewrite)\n\n'
md += '- %d/384 candidates, sequentially encountered; **not representative**, no full-WSB quality conclusion.\n' % n
md += '- Q3O pending; no Q3O value; Q3O 24GB full-length placement unresolved.\n'
md += '- No same-machine BF16 baseline → no speed-up or non-inferiority claim. NUMERICS gate FAIL: dequant rel L2 0.00151846 > 1e-4 (not lossless).\n'
md += '- 24GB capacity: several second songs depend on WDDM shared spill (e.g. p187_c1 25,790 MiB torch reserved, shared 5.88 GiB, committed 28.66 GiB). Never say pure 24 GB residency.\n'
md += '- ASR truncations retained: %s.\n' % ', '.join(ts)
md += '- No accepted listening audio: non-WSB probe stalled in NAR, aborted (INCIDENTS.md INC-001); excluded from all denominators.\n'
md += '- No upload, PR update, merge, remote readback, AMD/author endorsement. The supervisor is stopped at a pause point.\n\n'
md += '## How to continue (state is in WSL)\n\n'
md += 'ROOT=/home/rocm/yue2-int8-blog-1.4  \nD=$ROOT/repo/research/yue2-int8-blog/qualification-v1.1/execution-v1.4/rx7900xtx-wsl2-int8-only\n\n'
md += 'rm -f $ROOT/state-v14/SUPERVISOR_PAUSE  \nbash $ROOT/ops/start_supervisor_v14.sh  \n# after candidates complete: bash $ROOT/ops/run_scoring_four_v14.sh\n\n'
md += 'State: $ROOT/state-v14/ (ledger, supervisor state, candidate audio, scoring receipts).  \nPublic copy: C:\\Users\\Rocm\\Desktop\\YuE2\\delivery\\execution-v1.4-rx7900xtx-wsl2-int8-only\\\n'
p.write_text(md)
print('wrote reviewer README',n,sel,ar,stamp)