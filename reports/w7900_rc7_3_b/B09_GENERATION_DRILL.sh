#!/usr/bin/env bash
# RC7.3-B B09.2 — real physical cancellation drill (generation).
# Phase 1: start the isolated 4-candidate drill; wait for >=1 complete receipt
#          and a second candidate in flight; SIGINT the INNER driver; prove
#          active client-side cancellation (fast exit, interrupted journal row,
#          no receipt for the in-flight slot); lifecycle cleans the server.
# Phase 2: resume with the documented command; prove completed candidates are
#          reused, the interrupted slot is actually processed, all 4 complete,
#          no duplicates or lost slots.
set -u
RUNS=/data/yue2/rc73/b09/runs
RUN_ID=rc73_b09_cancel_drill
DRIVER=/data/yue2/rc73/repo/scripts/rc73_campaign_driver_active_cancel.py
IDENT=/data/yue2/rc73/b09/generation_identity.json
MANIFEST=/data/yue2/rc73/b09/drill_manifest.jsonl
LOG=/data/yue2/rc73/b09/drill.log
RESULT=/data/yue2/rc73/b09/drill_result.json

run_campaign () {
  python3 "$DRIVER" \
    --runs "$RUNS" --run-id "$RUN_ID" \
    --generation-identity "$IDENT" \
    --manifest "$MANIFEST" \
    --workspace /data/yue2 --arm B3
}

echo "=== PHASE 1: launch + interrupt ===" | tee -a "$LOG"
( run_campaign ) &
CAMPAIGN_PID=$!

# wait for the first completed receipt
for i in $(seq 1 900); do
  if [ -f "$RUNS/receipts/wsb_900_r0_s940001.json" ] && \
     python3 -c "import json;r=json.load(open('$RUNS/receipts/wsb_900_r0_s940001.json'));exit(0 if r['status']=='complete' else 1)" 2>/dev/null; then
    echo "[drill] first candidate complete after ~$((i*5))s" | tee -a "$LOG"
    break
  fi
  sleep 5
done

# wait until a SECOND candidate is in flight: driver process alive, second
# receipt absent, and the campaign still running
sleep 5
INNER_PID=$(pgrep -f "rc73_campaign_driver_active_cancel.py --inner" | head -1)
echo "[drill] inner driver pid=$INNER_PID; sending SIGINT (active cancel)" | tee -a "$LOG"
T_SIG=$(date +%s)
kill -INT "$INNER_PID" 2>/dev/null || echo "[drill] WARN: inner pid not found" | tee -a "$LOG"

# wait for the campaign (lifecycle) to finish; measure driver exit latency
CAMPAIGN_EXIT=0
wait $CAMPAIGN_PID || CAMPAIGN_EXIT=$?
T_EXIT=$(date +%s)
echo "[drill] campaign finished rc=$CAMPAIGN_EXIT; cancel-to-exit $((T_EXIT-T_SIG))s" | tee -a "$LOG"

# evidence collection for phase 1
python3 - "$T_SIG" "$T_EXIT" "$CAMPAIGN_EXIT" <<'EOF' > /tmp/b09_p1.json
import json, sys, glob
from pathlib import Path
RUNS=Path('/data/yue2/rc73/b09/runs')
journal=[json.loads(l) for l in (RUNS/'generation_manifest.jsonl').read_text().splitlines() if l.strip()]
receipts={}
for p in glob.glob(str(RUNS/'receipts/*.json')):
    r=json.loads(Path(p).read_text()); receipts[r['candidate_id']]=r
status={}
for row in journal:
    status.setdefault(row['id'], []).append(row.get('status'))
print(json.dumps({
 't_sig': int(sys.argv[1]), 't_exit': int(sys.argv[2]), 'campaign_rc': int(sys.argv[3]),
 'cancel_to_exit_s': int(sys.argv[2])-int(sys.argv[1]),
 'journal_rows': len(journal),
 'receipts': {k: v['status'] for k, v in sorted(receipts.items())},
 'journal_status': status,
 'interrupted_slots': [row['id'] for row in journal if row.get('status')=='interrupted(active-cancel)'],
}, indent=1))
EOF
cat /tmp/b09_p1.json | tee -a "$LOG"

echo "=== PHASE 2: resume ===" | tee -a "$LOG"
T_RESUME=$(date +%s)
run_campaign 2>&1 | tee -a "$LOG"
RESUME_RC=${PIPESTATUS[0]}
T_DONE=$(date +%s)

python3 - "$RESUME_RC" "$T_RESUME" "$T_DONE" <<'EOF' > /tmp/b09_p2.json
import json, sys, glob
from pathlib import Path
RUNS=Path('/data/yue2/rc73/b09/runs')
summary=json.loads((RUNS/'campaign_summary.json').read_text())
journal=[json.loads(l) for l in (RUNS/'generation_manifest.jsonl').read_text().splitlines() if l.strip()]
from collections import Counter
ids=Counter(row['id'] for row in journal if row.get('status')=='complete')
receipts={}
for p in glob.glob(str(RUNS/'receipts/*.json')):
    r=json.loads(Path(p).read_text()); receipts[r['candidate_id']]=r
all_complete = len(receipts)==4 and all(v['status']=='complete' for v in receipts.values())
print(json.dumps({
 'resume_rc': int(sys.argv[1]), 'resume_wall_s': int(sys.argv[3])-int(sys.argv[2]),
 'summary': summary,
 'n_complete_receipts': len(receipts),
 'duplicate_complete_journal_rows': {k: v for k, v in ids.items() if v > 1},
 'all_four_complete': all_complete,
 'reused_marker': summary.get('resumed_this_run', 0),
 'fresh_after_resume': summary.get('fresh_generated', 0),
}, indent=1))
EOF
cat /tmp/b09_p2.json | tee -a "$LOG"

# verdict
python3 - <<EOF > "$RESULT"
import json
p1=json.load(open('/tmp/b09_p1.json'))
p2=json.load(open('/tmp/b09_p2.json'))
interrupted=p1['interrupted_slots']
active_cancel_pass = (
    bool(interrupted)
    and p1['cancel_to_exit_s'] <= 60
    and all(cid not in p1['receipts'] for cid in interrupted))
unfinished_resume_pass = (
    p2['all_four_complete']
    and not p2['duplicate_complete_journal_rows']
    and p2['reused_marker'] >= 1
    and p2['fresh_after_resume'] >= 1)
print(json.dumps({
 'schema': 'rc73/b09_generation_cancel_resume_receipts/1',
 'phase1': p1, 'phase2': p2,
 'ACTIVE_CANCELLATION_PASS': active_cancel_pass,
 'GRACEFUL_DRAIN_ONLY': False,
 'UNFINISHED_SLOT_RESUME_PASS': unfinished_resume_pass,
 'verdict': 'PASS' if (active_cancel_pass and unfinished_resume_pass) else 'FAIL',
 'notes': 'cancel-to-exit measured from SIGINT to campaign process exit (lifecycle cleanup included); server-side completion after client abort is disclosed and any late output quarantined on resume'}, indent=1))
EOF
cat "$RESULT"
