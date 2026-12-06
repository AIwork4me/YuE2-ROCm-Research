# ABC-Only Planning Interface Contract

Implementation: `scripts/abc_only_plan.py` (executed on real armA/pilot ABCs).

## Input

* One or more `score.abc` files, or a candidate root whose children contain
  `score.abc`.
* Optional target duration and tolerance.

## Output (`rc74y-abc-plan/1`)

```json
{
  "schema": "rc74y-abc-plan/1",
  "plans": [{"id": "...", "bpm": 130.0, "meter_beats_per_bar": 4.0,
             "bars": 105, "voices": 2,
             "estimated_seconds": 193.846, "structural_ok": true}],
  "selection": {"target_seconds": 180, "tolerance_seconds": 10,
                "selected": {...}, "predicted_hit": true,
                "n_candidates": 2}
}
```

## Guarantees

* Runs before semantic AR / NAR / VAE; no audio is read or modified.
* No truncation, padding, time-stretching, or ODE-step change is performed or
  suggested by this interface.
* Selection is deterministic: closest estimated duration, then lexicographic
  candidate id.
* Structurally invalid ABCs (no bars / no voice) are rejected.

## Known limits

* The estimate is from ABC headers and bar counts; it is validated on the
  historical armA distribution (MAE 1.86 s), not on every future model/decoder.
* It can only select or reject existing plans. It cannot create a target-length
  plan; that requires plan regeneration/editing or a trained controller.
