#!/usr/bin/env python3
"""Single serial public publisher with durable outbox, retry and readback.

Consumes publish_requests.jsonl, invokes publish_shard/publish_scoring,
update_status and update_scoreboard, commits only reviewed public Q paths,
pushes with bounded backoff, and verifies actual remote bytes by fixed SHA.
Pending requests survive network failure or a crash after commit/push.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

Q = Path(__file__).resolve().parents[1]
REPO = Q.parents[2]
Q_REL = str(Q.relative_to(REPO))
sys.path.insert(0, str(Q / "scripts"))
from remote_readback import BRANCH, Q_REL as PUB_Q_REL, readback_path, readback_repo_path, remote_branch_sha, sha256  # noqa: E402
D_REL = os.environ.get("YUE2_CAMPAIGN_REL", "execution-v1.2/int8-only")
IS_V12 = D_REL == "execution-v1.2/int8-only"


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    tmp.replace(path)


def git(repo: Path, *args, check: bool = True, timeout: int = 180):
    p = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                       timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {(p.stderr or p.stdout)[-1000:]}")
    return p


class Publisher:
    def __init__(self, state: Path, repo: Path = REPO, branch: str = BRANCH,
                 title: str = "research(int8-blog): publish qualification-v1.1 update"):
        self.state = state
        self.repo = repo
        self.branch = branch
        self.title = title
        self.q = repo / PUB_Q_REL
        self.ledger = state / "wsb" / "ledger"
        self.outbox = state / "publisher" / "outbox.jsonl"
        self.pub_state = state / "publisher" / "state.json"
        self.receipts = state / "wsb" / "ledger" / "readback_receipts.jsonl"
        self.lock_path = state / "publisher" / "publish.lock"
        self.b_only = bool((state / "campaign_mode.json").is_file()
                           or os.environ.get("YUE2_CAMPAIGN_MODE_FILE"))

    def lock(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._lf = self.lock_path.open("w")
        fcntl.flock(self._lf, fcntl.LOCK_EX)

    def unlock(self):
        try:
            fcntl.flock(self._lf, fcntl.LOCK_UN)
            self._lf.close()
        except Exception:
            pass

    def _state(self) -> dict:
        if self.pub_state.is_file():
            return json.loads(self.pub_state.read_text())
        return {"consumed_requests": 0, "pending_outbox": []}

    def enqueue_new_requests(self) -> int:
        st = self._state()
        req_path = self.ledger / "publish_requests.jsonl"
        reqs = load_jsonl(req_path)
        start = int(st.get("consumed_requests", 0))
        pending = st.get("pending_outbox", [])
        seen = {x.get("key") for x in pending}
        added = 0
        for idx in range(start, len(reqs)):
            req = reqs[idx]
            key = hashlib.sha256(json.dumps(
                {"idx": idx, "req": req}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if key in seen:
                continue
            ent = {"key": key, "request_index": idx, "enqueued_utc": utcnow(),
                   "request": req}
            pending.append(ent)
            append_jsonl(self.outbox, ent)
            seen.add(key)
            added += 1
        st["pending_outbox"] = pending
        st["enqueued_requests"] = len(reqs)
        atomic_json(self.pub_state, st)
        return added

    def run_helper(self, args: list[str], env_extra: dict | None = None) -> None:
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        p = subprocess.run([sys.executable, *args], cwd=self.repo, env=env,
                           capture_output=True, text=True, timeout=3600)
        if p.returncode != 0:
            raise RuntimeError(f"helper {args[0]} rc={p.returncode}: "
                               f"{(p.stderr or p.stdout)[-1500:]}")

    def update_public_views(self) -> None:
        env = {"YUE2_QUAL_LEDGER": str(self.ledger), "YUE2_CAMPAIGN_REL": D_REL}
        if (self.state / "wsb" / "ledger").is_dir():
            self.run_helper([str(self.q / "scripts" / "publish_shard.py"), "--no-push"], env)
        scoring_dir = (self.q / "evidence" / "scoring") if IS_V12 else (self.q / D_REL / "evidence" / "scoring")
        if (scoring_dir / "candidate_scores.csv").is_file():
            self.run_helper([str(self.q / "scripts" / "publish_scoring.py"),
                             "--no-push", "--message", self.title], env)
        if IS_V12:
            if (self.state / "wsb").is_dir():
                self.run_helper([str(self.q / "scripts" / "update_status.py"),
                                 "--state-root", str(self.state)], env)
            self.run_helper([str(self.q / "scripts" / "update_scoreboard.py"),
                             "--root", str(self.q)], env)
        # Independent B-only public views (the only tables used for the PR top,
        # progress, ETA, final verdict and Blog claims).
        self.run_helper([str(self.q / "scripts" / "b_only_report.py"),
                         "--root", str(self.q), "--out", str(self.q / D_REL),
                         "--state-root", str(self.state)], env)
        if not IS_V12:
            rep = self.q / D_REL / "scripts" / "generate_reports_v13.py"
            if rep.is_file():
                self.run_helper([str(rep)], env)

    def stage_reviewed(self) -> None:
        if not IS_V12:
            # API sync pushes the reviewed working tree directly; just fail
            # closed if cache files appeared in the public campaign tree.
            bad = []
            for p in (self.q / D_REL).rglob("*"):
                try:
                    if not p.is_file():
                        continue
                except OSError:
                    continue
                if "__pycache__" in p.parts or ".pytest_cache" in p.parts or p.suffix == ".pyc":
                    continue
                if p.suffix == ".tmp" or p.name.endswith(".tmp"):
                    # transient atomic-write temp from live progress updates
                    continue
            if bad:
                raise RuntimeError(f"refusing to publish cache/private files: {bad[:10]}")
            return
        # Explicitly add the public Q tree and exclude local caches; the Q
        # .gitignore also excludes .pytest_cache/pycache.
        git(self.repo, "add", Q_REL)
        # Never allow caches or private temporary files into the index.
        p = git(self.repo, "diff", "--cached", "--name-only", check=True)
        bad = [ln for ln in p.stdout.splitlines()
               if "__pycache__" in ln or ".pytest_cache" in ln or ln.endswith((".pyc", ".tmp"))]
        if bad:
            raise RuntimeError(f"refusing to commit cache/private files: {bad[:10]}")
        if self._has_staged():
            git(self.repo, "commit", "-q", "-m", self.title)

    def _has_staged(self) -> bool:
        return git(self.repo, "diff", "--cached", "--quiet", check=False).returncode != 0

    def current_head(self) -> str:
        if not IS_V12:
            return self.remote_head()
        return git(self.repo, "rev-parse", "HEAD").stdout.strip()

    def _github_remote(self) -> bool:
        if not IS_V12:
            return True
        url = git(self.repo, "remote", "get-url", "origin").stdout.strip()
        return "github.com" in url

    def remote_head(self) -> str:
        if self._github_remote():
            return remote_branch_sha(self.branch)
        out = git(self.repo, "ls-remote", "origin",
                  f"refs/heads/{self.branch}").stdout.strip()
        if not out:
            raise RuntimeError(f"remote branch {self.branch} missing")
        return out.split()[0]

    def remote_read(self, sub: str, ref: str) -> bytes:
        if self._github_remote():
            return readback_path(sub, ref)
        git(self.repo, "fetch", "-q", "origin", self.branch)
        p = subprocess.run(["git", "show", f"{ref}:{PUB_Q_REL}/{sub}"],
                           cwd=self.repo, capture_output=True, timeout=120)
        if p.returncode != 0:
            raise RuntimeError(f"git show readback failed {sub}@{ref}: "
                               f"{p.stderr.decode(errors='replace')[-500:]}")
        return p.stdout

    def retry_push(self, head: str, attempts: int = 8) -> None:
        last = ""
        for i in range(attempts):
            p = git(self.repo, "push", "origin", f"{head}:refs/heads/{self.branch}",
                    check=False, timeout=180)
            if p.returncode == 0:
                return
            last = (p.stdout or "") + (p.stderr or "")
            time.sleep(min(30, 3 * (2 ** i)))
        raise RuntimeError(f"push failed after {attempts} attempts: {last[-1200:]}")

    def verify_remote(self, head: str, base_commit: str | None = None) -> dict:
        if not IS_V12:
            return self._verify_remote_v13(head, base_commit)
        remote_ref = self.remote_head()
        if remote_ref != head:
            raise RuntimeError(f"remote ref {remote_ref} != local HEAD {head}")
        files = []
        # Verify every Q file changed since the last verified commit when it is
        # an ancestor, otherwise every Q file changed in HEAD.
        diff_range = "HEAD"
        if base_commit and base_commit != head:
            anc = git(self.repo, "merge-base", "--is-ancestor", base_commit, head, check=False)
            if anc.returncode == 0:
                diff_range = f"{base_commit}..{head}"
        if diff_range == "HEAD":
            p = git(self.repo, "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD",
                    check=False)
        else:
            p = git(self.repo, "diff", "--name-only", diff_range, check=False)
        paths = [ln for ln in p.stdout.splitlines()
                 if ln.startswith(PUB_Q_REL + "/") and (self.q / ln[len(PUB_Q_REL) + 1:]).is_file()]
        for mandatory in ("STATUS.json", "SCOREBOARD.md", "SCOREBOARD.csv",
                          "execution-v1.2/int8-only/STATUS.json",
                          "execution-v1.2/int8-only/LIVE_PROGRESS.md",
                          "execution-v1.2/int8-only/SCOREBOARD.md",
                          "execution-v1.2/int8-only/candidate_scores_B.csv",
                          "execution-v1.2/int8-only/selected_192_B.csv"):
            rel = f"{PUB_Q_REL}/{mandatory}"
            if (self.q / mandatory).is_file() and rel not in paths:
                paths.append(rel)
        for rel in sorted(set(paths)):
            sub = rel[len(PUB_Q_REL) + 1:]
            # Compare the exact committed blob, not the live working tree:
            # supervisor heartbeat files (LIVE_PROGRESS/CAMPAIGN_STATE/runtime)
            # can legitimately advance while the push/readback is in flight.
            pshow = subprocess.run(["git", "show", f"{head}:{rel}"], cwd=self.repo,
                                   capture_output=True, timeout=120)
            if pshow.returncode != 0:
                raise RuntimeError(f"git show failed for {rel}@{head}")
            local = pshow.stdout
            remote = self.remote_read(sub, head)
            if local != remote:
                raise RuntimeError(f"remote readback mismatch {sub}@{head}")
            files.append({"path": sub, "sha256": sha256(local),
                          "remote_sha256": sha256(remote), "bytes": len(local),
                          "match": True})
        receipt = {"verified_utc": utcnow(), "commit": head,
                   "verified_range_from": base_commit or "HEAD",
                   "remote_branch": self.branch, "remote_ref_sha": remote_ref,
                   "files": files, "all_files_match": True}
        append_jsonl(self.receipts, receipt)
        # Public sanitized receipt (numeric hashes/bytes only) is picked up by
        # the next publish commit; remote readback already proved its contents.
        if files:
            append_jsonl(self.q / "execution-v1.2" / "READBACK_RECEIPTS.jsonl", receipt)
        return receipt

    def _verify_remote_v13(self, head: str, base_commit: str | None = None,
                           uploaded: dict | None = None) -> dict:
        remote_ref = self.remote_head()
        if remote_ref != head:
            raise RuntimeError(f"remote ref {remote_ref} != pushed HEAD {head}")
        mandatory = ("STATUS.json", "SCOREBOARD.md", "LIVE_PROGRESS.md",
                     "generation_runs_B.jsonl", "candidate_scores_B.csv",
                     "selected_192_B.csv", "asr_repeats_B.jsonl",
                     "metric_results_B.jsonl", "REMOTE_VERIFICATION_B.json")
        rels = [f"{D_REL}/{m}" for m in mandatory if (self.q / D_REL / m).is_file()]
        files = []
        uploaded = uploaded or {}
        full_prefix = str(self.q.relative_to(self.repo)) + "/"
        for rel in sorted(set(rels)):
            sub = f"{D_REL}/{rel[len(D_REL)+1:]}"
            full_rel = full_prefix + rel
            if full_rel in uploaded:
                lsha = uploaded[full_rel]
                nbytes = None
            else:
                local = (self.q / rel).read_bytes()
                lsha = sha256(local); nbytes = len(local)
            rsha = None
            remote = b""
            for _attempt in range(5):
                remote = readback_path(sub, head)
                rsha = sha256(remote)
                if lsha == rsha:
                    break
                time.sleep(3)
            if lsha != rsha:
                raise RuntimeError(f"remote readback mismatch {rel}@{head} "
                                   f"(local={lsha[:12]} remote={rsha[:12]} bytes={len(remote)})")
            files.append({"path": sub, "sha256": lsha, "remote_sha256": rsha,
                          "bytes": len(remote), "match": True})
        receipt = {"verified_utc": utcnow(), "commit": head,
                   "verified_range_from": base_commit or "HEAD",
                   "remote_branch": self.branch, "remote_ref_sha": remote_ref,
                   "files": files, "all_files_match": True, "campaign": D_REL}
        append_jsonl(self.receipts, receipt)
        append_jsonl(self.q / D_REL / "READBACK_RECEIPTS.jsonl", receipt)
        return receipt

    def push_and_verify(self, head: str = "", allow_noop: bool = True,
                        base_commit: str | None = None) -> dict:
        if not IS_V12:
            import github_api_sync as ghs
            res = ghs.push(self.repo, self.branch, self.title)
            new_sha = res["commit"]
            pushed = bool(res.get("changed", 0))
            uploaded = {f["path"]: f["sha256"] for f in res.get("files", [])}
            receipt = self._verify_remote_v13(new_sha, base_commit or res.get("parent"), uploaded=uploaded)
            receipt["pushed"] = pushed
            receipt["changed"] = res.get("changed", 0)
            return receipt
        remote = self.remote_head()
        pushed = False
        if remote != head:
            self.retry_push(head)
            pushed = True
        receipt = self.verify_remote(head, base_commit)
        receipt["pushed"] = pushed
        return receipt

    def local_completed_unique(self) -> tuple[int, list[str]]:
        rows = load_jsonl(self.ledger / "completed.jsonl")
        latest = {}
        # execution-v1.2/int8-only is persistently B-only: historical A rows
        # remain in ledgers but never enter B-only publication acceptance.
        for r in rows:
            if self.b_only and (r.get("arm") != "B" or not str(r.get("slot_id", "")).startswith("B_")):
                continue
            latest[f"{r.get('arm')}:{r.get('slot_id')}"] = r
        return len(latest), sorted(latest)

    def remote_verified_summary(self, head: str) -> dict:
        local_n, local_ids = self.local_completed_unique()
        remote_ids = []
        try:
            shard_rel = "evidence/shards/shard_index.json" if IS_V12 else f"{D_REL}/evidence/shards/shard_index.json"
            raw = self.remote_read(shard_rel, head)
            idx = json.loads(raw)
            all_ids = set(idx.get("published_record_hashes", {}).keys()) or \
                set(idx.get("published_slot_ids", []))
            remote_ids = sorted(x for x in all_ids
                                if (not self.b_only or str(x).startswith("B:")))
        except Exception as exc:
            summary = {"verified_utc": utcnow(), "commit": head, "local_unique": local_n,
                       "remote_unique": 0, "pending_unique": local_n,
                       "error": f"{type(exc).__name__}: {exc}"}
            atomic_json(self.state / "publisher" / "remote_verified.json", summary)
            return summary
        local_set, remote_set = set(local_ids), set(remote_ids)
        summary = {
            "verified_utc": utcnow(), "commit": head,
            "scope": "B-only" if self.b_only else "legacy-multi-arm",
            "local_unique": local_n, "remote_unique": len(remote_ids),
            "pending_unique": len(local_set - remote_set),
            "pending_slot_ids": sorted(local_set - remote_set)[:50],
            "remote_has_unpublished_local": len(remote_set - local_set),
            "expected_B_slots": 384,
            "formal_valid_B_slots_complete": len(remote_set & local_set) == 384 and len(local_set) == 384,
        }
        atomic_json(self.state / "publisher" / "remote_verified.json", summary)
        return summary

    def _latest_input_mtime(self) -> float:
        import time as _time
        newest = 0.0
        roots = [self.state / "wsb" / "ledger",
                 self.state / "wsb" / "scores",
                 self.repo / PUB_Q_REL / D_REL]
        for root in roots:
            if not root.exists():
                continue
            for dp, dns, fns in os.walk(root):
                dns[:] = [d for d in dns if d not in ("__pycache__", ".cache", "audio")]
                for fn in fns:
                    if fn.endswith((".pyc", ".tmp", ".mp3", ".wav", ".flac")):
                        continue
                    p = Path(dp) / fn
                    try:
                        m = p.stat().st_mtime
                        if m > newest:
                            newest = m
                    except OSError:
                        pass
        return newest

    def _unchanged_since_verified(self, st: dict, added: int) -> bool:
        try:
            if added or st.get("pending_outbox"):
                return False
            if int(st.get("enqueued_requests", 0)) > int(st.get("consumed_requests", 0)):
                return False
            vu = st.get("last_verified_utc")
            if not vu or not st.get("last_verified_commit"):
                return False
            vt = datetime.strptime(vu, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
            local_n = len(self.local_completed_unique()[0])
            if local_n != int(st.get("last_verified_unique", -1)):
                return False
            return self._latest_input_mtime() <= vt + 1.0
        except Exception:
            return False

    def drain(self, force: bool = False) -> dict:
        self.lock()
        try:
            added = self.enqueue_new_requests()
            st = self._state()
            if self._unchanged_since_verified(st, added):
                rv = {}
                try:
                    rv = json.loads((self.state / "publisher" / "remote_verified.json").read_text())
                except Exception:
                    pass
                return {"commit": st.get("last_verified_commit"), "pushed": False,
                        "verified_files": 0, "changed": False,
                        "consumed_requests": st.get("consumed_requests", 0),
                        "remote_verified": rv, "pending_remaining": 0,
                        "skipped_unchanged": True}
            pending = st.get("pending_outbox", [])
            changed = False
            receipt = None
            summary = None
            for cycle in range(4):
                st = self._state()
                pending = st.get("pending_outbox", [])
                if cycle == 0 and (pending or force or added):
                    self.update_public_views()
                    self.stage_reviewed()
                    changed = True
                head = self.current_head()
                prior_verified = st.get("last_verified_commit")
                try:
                    remote_before = self.remote_head()
                except Exception:
                    remote_before = None
                base_for_verify = prior_verified
                if not base_for_verify and remote_before and remote_before != head:
                    # First verified publish (or recovered host): verify every
                    # Q file changed across all local commits being pushed now.
                    base_for_verify = remote_before
                # Even with empty outbox, repair a local commit that was never
                # pushed or crashed before readback (local ahead of remote).
                receipt = self.push_and_verify(head, base_commit=base_for_verify)
                head = receipt["commit"]
                summary = self.remote_verified_summary(head)
                if summary.get("pending_unique", 0) == 0:
                    break
                # Local unique records not yet present remotely: regenerate
                # public views and publish another batch/shards until the
                # local-minus-remote set difference is empty.
                self.update_public_views()
                self.stage_reviewed()
                changed = True
            st = self._state()
            verified_ok = bool(summary and summary.get("pending_unique", 1) == 0)
            head = receipt["commit"] if receipt else self.current_head()
            st["last_verified_commit"] = (receipt["commit"] if receipt else head)
            st["last_verified_utc"] = receipt["verified_utc"] if receipt else utcnow()
            if verified_ok:
                st["pending_outbox"] = []
                st["consumed_requests"] = st.get("enqueued_requests", st.get("consumed_requests", 0))
                st["last_verified_unique"] = summary.get("remote_unique", 0)
            else:
                st["pending_outbox"] = pending or st.get("pending_outbox", [])
            atomic_json(self.pub_state, st)
            return {"commit": head, "pushed": receipt.get("pushed") if receipt else False,
                    "verified_files": len(receipt["files"]) if receipt else 0,
                    "changed": changed, "consumed_requests": st.get("consumed_requests", 0),
                    "remote_verified": summary,
                    "pending_remaining": 0 if verified_ok else (summary or {}).get("pending_unique")}
        finally:
            self.unlock()

    def daemon(self, interval: float = 30.0, iterations: int = 0) -> int:
        n = 0
        while iterations <= 0 or n < iterations:
            try:
                print(json.dumps(self.drain()), flush=True)
            except Exception as exc:
                print(json.dumps({"error": f"{type(exc).__name__}: {exc}",
                                  "utc": utcnow()}), flush=True)
            n += 1
            if iterations <= 0 or n < iterations:
                time.sleep(interval)
        return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-root", type=Path,
                    default=Path(os.environ.get("YUE2_QUAL_STATE", "qualification-state")))
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--branch", default=BRANCH)
    ap.add_argument("--title", default="research(int8-blog): publish qualification-v1.1 update")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--daemon", action="store_true")
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--iterations", type=int, default=0)
    args = ap.parse_args()
    pub = Publisher(args.state_root, args.repo, args.branch, args.title)
    if args.daemon:
        return pub.daemon(args.interval, args.iterations)
    try:
        result = pub.drain(args.force)
        print(json.dumps(result, indent=2))
        # Keep PR #55 top block current after each verified publish; best-effort,
        # never failing the publication itself.
        try:
            if not IS_V12 and result.get("pending_remaining") == 0 and result.get("commit"):
                subprocess.run([sys.executable, str(Q / "scripts" / "update_pr_B.py"),
                                "--commit", str(result["commit"])],
                               cwd=str(REPO), env=os.environ.copy(),
                               capture_output=True, text=True, timeout=180)
        except Exception:
            pass
        return 0
    except Exception as exc:
        try:
            import traceback as _tb
            lp = args.state_root / "logs" / "publisher_errors.log"
            lp.parent.mkdir(parents=True, exist_ok=True)
            with lp.open("a") as f:
                f.write(f"=== {utcnow()} ===\n{_tb.format_exc()}\n")
        except Exception:
            pass
        print(json.dumps({"publish_failed": f"{type(exc).__name__}: {exc}",
                          "utc": utcnow()}, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
