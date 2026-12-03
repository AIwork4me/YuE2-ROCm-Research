# Decisions

- Research continues from draft PR #25 head ec66da4. Source edits and Release builds use isolated checkouts and output directories. The original experimental source checkouts contain pre-existing changes and builds.
- Historic benchmark comparisons retain unknown cells when the raw chain of custody is incomplete.
- Profiling patches are opt-in diagnostics. The diagnostic Graph timer synchronizes its end marker and can change scheduling.
- The VAE observer compares a common convolution context separately from short-window padding. The strict PCM comparison remains bitwise.
- The existing experiment protocol and original two requests define the measurement workload.
