# Q3O_MULTI_AUDIO_ERRATUM_CLOSURE (RC807-R.1 R1-03.4)

## The #41 erratum

The RC7.3-C.1 C15 arm_C_524 receipt showed the multi-audio default mode
raising `ValueError: The total number of <|audio_pad|> tokens ... 1 ... and
2 audio inputs`, which the RC807-R closure flagged as a possible reproducer
contract error rather than an upstream defect.

## Root cause (confirmed)

The C15 harness repeated the LITERAL placeholder string
`<audio><|audio|></audio>` to build multi-audio prompts. In transformers
5.24 the placeholder was renamed `<|audio|>` -> `<|audio_pad|>`, so the
prompt (built with the version-correct token) never matched the replacement
target: the multi-audio text kept ONE placeholder while TWO audio inputs
were passed. The processor correctly refused (fail-loud contract).

**Verdict: Reproducer Contract Error CONFIRMED — the upstream 5.24 default
multi-audio path is functional when the prompt uses the installed
tokenizer's own audio token string.**

## Closure matrix (this session, transformers 5.24.0, frozen processor
snapshot 26291f793822fb6be9555850f06dfe95f2d7e695)

| Case | Result |
|---|---|
| two audio inputs (31.7 s + 12.3 s), two placeholders, default | valid; frames recorded; per-audio retention recorded |
| same, truncation=False | valid |
| same, truncation=True (explicit) | valid; frames truncated accordingly |
| two audios, ONE placeholder (contract violation) | ValueError (fail-loud) — the historical erratum's behavior, correctly |
| single audio control | valid |
| empty input | IndexError (fail-closed; the historical report's "RuntimeError" wording is version-specific detail) |

Receipts: `Q3O_MULTI_AUDIO_CLOSURE.json` (frames, masks, input_ids lengths,
per-audio expected frames, exceptions).

## Boundary conclusions retained

- The historical report's "default multiple-audio 6000-frame" claim is NOT
  supported by the actual default behavior (frames follow the real audio
  lengths; only explicit truncation caps them).
- This is a Processor-level CPU closure only; it does NOT upgrade any GPU
  judge equivalence claim (the ROCm judge's mixed-score pairing with the
  frozen CUDA judge remains NOT_ESTABLISHED, unchanged).
