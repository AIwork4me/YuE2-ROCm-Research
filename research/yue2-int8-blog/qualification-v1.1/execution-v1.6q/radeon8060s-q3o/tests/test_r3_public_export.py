"""Regression tests for the public R3 journal and numeric claim exporter."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from r3_evidence import public_journal
from r3_final_report import thinker_claim


def test_private_fragments_removed_on_export():
    payload = {"generated_tokens": 2, "text_head": "secret", "extra":
               [{"text_tail": "secret", "first_ids": [25], "last_ids": [42], "done": True}]}
    result = public_journal(json.dumps(payload) + "\n")
    assert json.loads(result) == {"generated_tokens": 2, "extra": [{"done": True}]}


def test_rank_order_and_set_agreement_are_separate():
    s = dict(gpu_argmax=1, cpu_argmax=1, gpu_top5=[1, 2, 3, 5, 4], cpu_top5=[1, 2, 3, 4, 5], cosine=0.999)
    message = thinker_claim({"steps": 1, "steps_detail": [s]})
    assert "ordered top-5 0/1" in message and "unordered top-5 1/1" in message
    assert "0.9990000" in message
    assert "incomplete" in thinker_claim({"steps": 1})
