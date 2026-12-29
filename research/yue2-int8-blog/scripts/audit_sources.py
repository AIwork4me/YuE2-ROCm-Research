"""Audit the RC against frozen git objects, without checking out or printing raw evidence."""
import argparse
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
ARCHIVE = REPO
P = ROOT.relative_to(REPO).as_posix()
Q = P+'/qualification-v1.1'
F = Q+'/execution-v1.6/rx7900xtx-blog-final'
C = Q+'/execution-v1.6/closeout-rx7900xtx-final/public_evidence'
J = Q+'/execution-v1.6/blog-review'
W = Q+'/execution-v1.6q/radeon8060s-q3o/windows-native-r3'
H = Q+'/execution-v1.3/rocm101-int8-only'
PROV = ROOT/'provenance'
PINS = {
    'base': '97f8bbebc169fbfaf431636ff5ebe6495930e2a9',
    '55': 'd09fc2a2fa4bee129b5c9b1243ccd59e6dd6204f',
    '56': '2e3b34817af7a717ad1c84b81440eb70cf425c8a',
    '57': '452b5c3ce5d098576ff98f460c84f54272be03f5',
    '58': 'd0dcf2acb9faa0d0824b753f6bb6ff2d8d43befe',
    '59': '53c0241740adb755a2b84da2574e608c3c7e1ca6',
}


def tree(ref):
    data = subprocess.check_output(['git','-C',str(ARCHIVE),'ls-tree','-r',PINS[ref]]).decode()
    return {line.split('\t',1)[1]:line.split('\t')[0].split()[2] for line in data.splitlines()}


def blob(p):
    data = p.read_bytes()
    return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()


def audit():
    base = tree('base')
    heads = {k:{p:h for p,h in tree(k).items() if base.get(p)!=h} for k in list(PINS)[1:]}
    a,b = heads['58'],heads['59']
    common = a.keys() & b.keys()
    if any(a[p]!=b[p] for p in common):
        raise ValueError('incompatible source tips')
    union = a | b
    retired = sorted(set().union(*(set(t) for t in heads.values())) - union.keys())
    if len(union)!=3298 or [Path(p).name for p in retired] != ['GRAPH_REPLAY_EVENTS.jsonl','graph_replay_events_instrumented.jsonl']:
        raise ValueError('unaccounted source changes')
    direct = {p:blob(REPO/p) for p in union if p.startswith(P+'/') and (REPO/p).is_file()}
    for p in union:
        if not p.startswith(P+'/') and not p.startswith('evidence/') and (REPO/p).is_file():
            direct[p] = blob(REPO/p)
    kept = {direct[p]:p for p in sorted(direct) if direct[p]==union[p]}
    derived = {H+'/candidate_scores_B.csv':H+'/historical_384.csv',H+'/selected_192_B.csv':H+'/historical_384.csv',
               W+'/Q3O_RESULTS_B.jsonl':J+'/numeric/q3o_384.csv',W+'/WSB_BOOTSTRAP_CI.csv':J+'/numeric/five_metrics_ci.csv'}
    for rel in json.loads((REPO/C/'SOURCES.json').read_text())['sources']:
        origin = Q+'/'+rel if rel.startswith('execution-') else F+'/'+rel
        if origin not in union:
            raise ValueError(origin)
        derived[origin] = C+'/SOURCES.json'
    memory = Q+'/execution-v1.4/rx7900xtx-wsl2-int8-only'
    for path in union:
        if path.startswith(memory+'/evidence/24gb_receipts/') and path.endswith('.json'):
            derived[path] = memory+'/memory_384.csv'
    out = io.StringIO()
    writer = csv.writer(out,lineterminator='\n')
    writer.writerow(['source','tip','decision','destination'])
    counts = collections.Counter()
    for path,sha in sorted(union.items()):
        dest = ''
        if path in direct:
            decision = 'identical' if direct[path]==sha else 'adapted'
            dest = path
        elif path in derived:
            decision,dest = 'derived',derived[path]
        elif sha in kept:
            decision,dest = 'duplicate',kept[sha]
        elif path.startswith('evidence/'):
            decision = 'unchanged_main'
        elif '/listening/' in path or path.endswith(('.svg','.png','.mp3')):
            decision = 'omit_media'
        elif path.endswith(('.so','.o','.npz','.gz','.npy','.ukdb','.log')) or '/build/' in path or '/logs/' in path:
            decision = 'omit_artifact'
        elif path.endswith(('.json','.jsonl','.csv','.txt','.tsv','.lock')):
            decision = 'omit_data'
        else:
            decision = 'archive_only'
        counts[decision]+=1
        writer.writerow([path,'both' if path in common else ('58' if path in a else '59'),decision,dest])
    return {'pins':PINS,'source_changes':{k:len(v) for k,v in heads.items()},'shared_paths':len(common),
            'shared_edits_since_57':sum(a[p]!=heads['57'].get(p) for p in common),
            'removed_by_both_since_57':retired,
            'union':len(union),'decisions':dict(sorted(counts.items()))},out.getvalue()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='Maintainer only. Refresh inventory after reviewing changes')
    parser.add_argument('--archive',type=Path,default=REPO,help='Git repository holding pinned commits')
    options = parser.parse_args()
    ARCHIVE = options.archive
    summary,inventory = audit()
    write = options.write
    for name,value in [('INVENTORY.csv',inventory),('integration.json',json.dumps(summary,indent=2)+'\n')]:
        path = PROV/name
        if write:
            path.write_bytes(value.encode())
        if path.read_bytes()!=value.encode():
            raise ValueError('source inventory differs for '+name)
    print(json.dumps(summary,indent=2))
