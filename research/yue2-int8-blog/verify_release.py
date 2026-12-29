#!/usr/bin/env python3
"""Read-only, offline RC 1.7 audit. Use --r3 for the independent source join."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
Q = ROOT / 'qualification-v1.1'
E = Q / 'execution-v1.6'
RX = E / 'closeout-rx7900xtx-final'
F = E / 'rx7900xtx-blog-final'
J = E / 'blog-review'
W = Q / 'execution-v1.6q/radeon8060s-q3o'
H = Q / 'execution-v1.3/rocm101-int8-only'
PY = [sys.executable, '-B']


def require(test, label):
    if not test:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def table(path, count):
    data = rows(path)
    result = {r['slot_id']: r for r in data}
    require(len(data) == len(result) == count, str(path))
    return result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files():
    allowed = {'.csv','.json','.jsonl','.txt','.md','.py','.sh','.ps1','.patch','.diff','.cu','.h','.c'}
    manifest = ROOT/'MANIFEST_SHA256.txt'
    actual = []
    for p in sorted(ROOT.rglob('*')):
        if '__pycache__' in p.parts or '.pytest_cache' in p.parts or p == manifest:
            continue
        require(not p.is_symlink(), str(p))
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        require(p.suffix in allowed, rel)
        actual.append(f'{sha(p)}  {rel}')
        data = p.read_text(encoding='utf-8')
        require(not re.search(r'(?:gh[pousr]_|github_pat_|hf_)[a-zA-Z0-9_]{24,}|-----BEGIN [A-Z ]*PRIVATE KEY', data), rel)
        require(not re.search(r'/home/[\w.-]+/|(?:[A-Za-z]:[\\/]+|/mnt/[a-z]/)Users[\\/]+[\w.-]+[\\/]', data), rel)
        if p.suffix == '.py':
            compile(data, rel, 'exec')
        elif p.suffix == '.sh':
            subprocess.run(['bash','-n',str(p)], check=True)
        elif p.suffix in {'.patch','.diff'}:
            subprocess.run(['git','apply','--stat',str(p)], cwd=REPO, check=True, stdout=subprocess.DEVNULL)
        elif p.suffix == '.md':
            for link in re.findall(r'\]\(([^)]+)\)', data):
                if link.startswith(('https://', '#')):
                    continue
                target = (p.parent / link.split('#')[0]).resolve()
                require(target.is_relative_to(REPO) and target.exists(), f'{rel} -> {link}')
    require(sorted(actual) == manifest.read_text().splitlines(), 'RC manifest differs from checkout')
    inventory = rows(ROOT/'provenance/INVENTORY.csv')
    require(len(inventory) == len({x['source'] for x in inventory}) == 3298, 'source path inventory')
    for r in inventory:
        if r['destination']:
            path = (REPO / r['destination']).resolve()
            require(path.is_relative_to(REPO) and path.is_file(), r['source'])
    print(f'PASS. {len(actual)} files, {len(inventory)} source paths, local links and syntax', flush=True)


def check_comparisons():
    h = table(H/'historical_384.csv',384)
    candidates = table(RX/'public_evidence/candidates_384.csv',384)
    q = table(J/'numeric/q3o_384.csv',384)
    fallback = table(F/'v14_fallback_inherited/selected_192_B.csv',192)
    memory = table(Q/'execution-v1.4/rx7900xtx-wsl2-int8-only/memory_384.csv',384)
    for key, row in memory.items():
        require(row['audio_sha256'] == candidates[key]['audio_sha256'] and int(row['windows_samples'])>0
                and row['wddm_shared_spill_observed']=='True', 'adapter counters')
    peaks = [max(int(r['windows_gpu_'+field+'_peak_bytes']) for r in memory.values())
             for field in ('dedicated','shared','committed')]
    require(peaks==[25213605511,6978355488,30772903804], 'WDDM adapter peaks')
    r3 = W/'windows-native-r3'
    runtime = table(r3/'Q3O_RUNTIME_384.csv',384)
    require(q.keys() == candidates.keys() == runtime.keys() == h.keys(), 'four ledgers')
    require(len({v['prompt_index'] for v in fallback.values()}) == 192, 'fallback set')
    require(all(v['audio_sha256'] == candidates[k]['audio_sha256'] and v['prompt_index'] == candidates[k]['prompt_index']
                for k,v in fallback.items()), 'fallback audio')
    require(sum(candidates[k]['selected'] == 'False' for k in fallback) == 55, 'selection flips')
    for i in range(192):
        group = [h[f'B_p{i:03d}_c{j}'] for j in range(2)]
        rank = lambda r: (float(r['per']),int(r['asr_edits']),
                          abs(int(r['asr_ref_phonemes'])-int(r['asr_hyp_phonemes'])), int(r['candidate_index']))
        require([x['selected'] for x in sorted(group,key=rank)] == ['1','0'], 'historical winners')
        for r in group:
            require(float(r['per']) == int(r['asr_edits'])/int(r['asr_ref_phonemes']), 'historical PER')
    delta = np.array([float(q[k]['q3o'])-float(h[k]['q3o']) for k in sorted(h)
                      if h[k]['audio_sha256'] == candidates[k]['audio_sha256']])
    saved = read(J/'SOURCE_RECOMPUTE.json')['supplemental_source_checks']
    draws = np.random.default_rng(74074).choice(delta, size=(20000,len(delta)))
    ci = np.percentile(draws.mean(1), [2.5,97.5])
    require(len(delta) == 223 and sum(delta == 0) == 177, 'historical match')
    np.testing.assert_allclose([delta.mean(), np.abs(delta).mean(), *ci],
                               [saved['mean_delta'], saved['mean_absolute_change'], *saved['paired_ci95']], rtol=0,atol=1e-12)
    fingerprint = read(r3/'WINDOWS_RUNTIME_FINGERPRINT.json')['fingerprint_sha256']
    require(len({r['engine_variant'] for r in runtime.values()}) == 1, 'engine mixture')
    for key,r in runtime.items():
        require(r['runtime_fingerprint_sha256'] == fingerprint and r['platform_canary_all_ok'] == 'True'
                and r['status'] == 'complete' and r['finish_reason'] == 'stop', key)
        require(float(r['score']) == float(q[key]['q3o']) and r['seed'] == candidates[key]['seed']
                and r['input_samples'] == q[key]['input_samples'] and r['feature_frames'] == q[key]['feature_frames']
                and (int(r['input_samples'])+159)//160 == int(r['feature_frames']), key)
    placement = read(r3/'Q3O_MEMORY_PLACEMENT.json')['placement']
    require(placement['resident_layers'] == 42 and placement['streamed_layers'] == list(range(42,48)), 'placement')
    components = read(r3/'Q3O_COMPONENT_LOADING.json')
    require(not components['talker_loaded'] and not components['code2wav_loaded'] and components['visual_forward_calls']==0, 'components')
    require(read(r3/'Q3O_AUDIO_ENCODER_VALIDATION.json')['passed'], 'encoder reference')
    require(read(r3/'Q3O_COVERAGE.json')['coverage_full'], 'coverage')
    require(math.isclose(sum(float(v['inference_seconds']) for v in runtime.values()) / 3600,14.65,abs_tol=1e-5), 'Q3O time')
    print('PASS. Historical 384/192, 55 flips, 223 matched files, R3 runtime and 384 scores',flush=True)


def check_replay():
    root = F/'analysis'
    trials = [('f02_v16/compare_R_B0',213,0.0597325918499683),
              ('f02_v16/compare_R_B1',0,0.0), ('f03_v16/B2_REPLAY_VS_REXACT',254,0.06131889699887462)]
    for name,errors,peak in trials:
        steps = rows(root/(name+'.csv'))
        require([int(r['index']) for r in steps] == list(range(9435)),name)
        mismatches = [i for i,r in enumerate(steps) if r['top1_match']=='0']
        require(len(mismatches) == errors and all(r['top1_match'] in ('1','0') for r in steps),name)
        require(max(float(r['relative_l2']) for r in steps) == peak,name)
        if name.endswith('B0'):
            require(mismatches[0]==728,'canonical tie convention')
    b2 = read(root/'f03_v16/B2_QUANT_VERIFY.json')['pairs']
    oracle = read(root/'f01_ref_v16/results/oracle_vs_b0_b1.json')['pairs']
    b1 = read(root/'f01_v16/B1_QUANT_VERIFY.json')['pairs']
    require(b1['R_exact vs B1']['mismatch']==0 and b1['R_legacy vs B0']['mismatch']==668,'legacy control')
    require(oracle['R_oracle vs B1']['code_mismatch']==b2['R_exact vs B2']['code_mismatch']==25
            and b2['R_oracle vs B2']['code_mismatch']==0,'reference disagreement')
    print('PASS. Reproduced 3 × 9,435 replay rows and the numerical failures',flush=True)


def check_reports(source):
    def run(*cmd, cwd=ROOT):
        return subprocess.check_output(PY+list(map(str,cmd)),cwd=cwd,text=True)
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        run(RX/'scripts/scan_strict.py',ROOT)
        run(ROOT/'scripts/verify_public_package.py','--package',ROOT)
        require(len(rows(ROOT/'blog/CLAIMS.csv'))==156,'historical claims')
        run(RX/'verify_closeout.py','--receipt',tmp/'rx.json')
        report = read(tmp/'rx.json')
        require(report['verdict']=='PASS' and report['checks_passed']==350,'RX')
        result = json.loads(run(J/'verify_joint.py',*(['--r3',source.resolve()] if source else [])))
        expected = read(J/'SOURCE_RECOMPUTE.json')
        if not source:
            expected.update(full_source_binding=False,supplemental_source_checks=None)
        require(result==expected,'joint result')
        run('-m','unittest','-q','test_joint',cwd=J)
        run(F/'analysis/f01_ref_v16/selftest_oracle.py')
        for folder in ('scripts','tests'):
            shutil.copytree(W/folder,tmp/folder,ignore=shutil.ignore_patterns('__pycache__'))
        attacks = json.loads(run(tmp/'tests/gen_coverage_negative_tests.py',cwd=tmp))
        require(all(attacks[k] for k in ('all_expectations_met','first_eight_refused','r3_five_refused','last_accepted')), 'negative controls')
        print('PASS. 62 formal requests, 156 pointers, 350 RX checks, 40 confidence intervals, 13 negative controls')
        print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r3',type=Path,help='External, pinned R3 evidence directory')
    args = parser.parse_args()
    verify_files()
    check_comparisons()
    check_replay()
    check_reports(args.r3)
