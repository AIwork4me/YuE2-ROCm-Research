# RC7.4-Y Y05 — Symbolic Planning and Duration RCA

## Data

* 176 complete candidates with `score.abc` + `result.json` recovered from the
  historical armA archive (88 prompts x 2 candidates). This is historical
  evidence used here as an **exploratory** duration study; it is not a fresh
  RC7.4-Y generation set and is never used as quality evidence.
* Fresh RC7.4-Y pilot artifacts (16 candidates) have ABC/result artifacts too
  and are used for complete-song integrity, not for fitting.

## Findings

1. **The generated ABC is an almost exact duration plan.** A simple estimate

   ```
   seconds = bars * beats_per_bar * 60 / BPM
   ```

   from the ABC `M:` / `Q:` headers reaches R² = 0.9949 and MAE = 1.86 s over
   176 songs (130.0–360.0 s). The semantic codec stream then realizes that
   plan at exactly 25 frames/s: regressing audio seconds on semantic token
   count gives slope 0.0400009 s/token and R² ≈ 1.0.
2. **Lyrics length alone is a weak predictor** (R² = 0.034, MAE 29.0 s). The
   prior 18-point "5 s per lyric line" dose-response was a small-sample
   artifact; the causal variable is the planned bar count.
3. **Selection alone cannot reach targets below the model's natural range.**
   The paired candidate pool spans 130.0–360.0 s. Targets 30/40/60/120 s have
   0% hit rate for D0, D3 and even the oracle selector.
4. **At 180 s ± 10 s**, choosing the candidate with the closest ABC estimate
   raises the hit rate from 11.4% (D0) to 14.8% (D3); the oracle is also 14.8%,
   so there is no remaining headroom in the candidate pool. Expected attempts
   per accepted song ≈ 6.8, and the mean accepted cost is ≈ 1,477 GPU-seconds
   at the measured RC7.4 Safe RTF 0.99.
5. **A product 95% target is not achievable by inference-time selection.**
   Reaching it needs plan generation/editing conditioned on the target
   (regenerate ABC until bars/BPM land in-band) or duration-conditioned
   post-training. Neither can be honestly claimed this mission.

## Implications for the runtime

* Duration control should be implemented at the **symbolic plan layer**, not
  by truncating audio or changing ODE steps.
* ABC-only pre-audio selection is cheap (no NAR/VAE) and can reject an
  off-target plan before the expensive semantic/NAR/VAE stages.
* Plan regeneration has a real cost: if the model's plan distribution is not
  steered, rejection sampling is expensive and bounded attempts must be
  budgeted explicitly.

## Scope limits

* Historical armA runtime is the original B3-style runtime, not B4-Safe. No
  claim is made that the exact ABC-duration mapping is identical under every
  future kernel.
* Holdout is prompt-grouped (`prompt_index % 5 == 0`, 18 prompts) but the data
  is not a fresh 768-song campaign.
