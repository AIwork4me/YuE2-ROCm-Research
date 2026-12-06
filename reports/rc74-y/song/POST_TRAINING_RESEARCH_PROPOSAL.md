# Duration-Conditioned Post-Training — Falsifiable Research Proposal

Status: **proposal only**. This mission does not modify official weights and
does not run unauthorized large-scale training.

## Observation that motivates it

The symbolic plan determines duration almost exactly (MAE 1.86 s), but the
prompt-conditioned plan distribution does not cover short targets and cannot
be steered reliably by selection (0% below 130 s; 14.8% at 180 s with oracle
equal to selection).

## Hypothesis

A lightweight duration-conditioned controller at the **ABC plan layer** can
raise target hit rate to ≥80% at 60/120/180 s without changing note-level
music quality.

## Arms

| arm | change | falsifies if |
|---|---|---|
| P0 | frozen model, prompt hint only | no hit-rate gain |
| P1 | plan-level rejection sampling with structured target (bars/BPM) | < 50% at 180 s or cost/accept > 4x |
| P2 | LoRA/adapter on the ABC head conditioned on target bars/BPM | < 80% at 180/120 s or SongBench drop > 0.3 |
| P3 | duration-conditioned fine-tune of ABC decoder | no gain over P2 |

## Pre-registered gates

* Prompt-grouped split; 192-prompt roster split by prompt, no candidate leak.
* Primary: hit rate at 60/120/180 s with ±3/±6/±10 s; ≥80% for P2/P3.
* Secondary: SongBench non-inferiority (margin −0.3), natural dual EOS ≥95%,
  complete-song integrity 100%, PER not worse than +2 pp.
* Cost: expected attempts, GPU-seconds per accepted song, peak VRAM.
* Any plan edit must be musical (bars/notes), never truncation or speed change.

## Required assets

* Frozen 192-prompt roster + official evaluator bundle (recovered here).
* A training/validation split that excludes the RC7.5 test prompts.
* Author permission for derivative weights if released.
