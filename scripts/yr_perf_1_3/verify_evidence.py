"""Check selected report claims against the request, engine log, and PCM file."""

import argparse
import json
from pathlib import Path

from scripts.yr_perf_1_0.cold_baseline import inspect_wave
from scripts.yr_perf_1_3.audit_effective_contract import audit


def verify(request, log, wave_path, claims):
    observation = audit(request, log)
    violations = set(observation["violations"])
    semantic = observation["effective_observed"]["semantic"]
    if not semantic or claims["effective_semantic_max_tokens"] != semantic[-1]["max_tokens"]:
        violations.add("E_EFFECTIVE_BUDGET")
    if not semantic or claims["cfg_branches"] != semantic[-1]["branches"]:
        violations.add("E_CFG_BRANCHES")
    audio = inspect_wave(wave_path)
    if observation["actual"]["vae_audio_frames_observed"] != audio["audio_frames"]:
        violations.add("E_VAE_AUDIO_FRAMES")
    if claims["audio_frames"] != audio["audio_frames"]:
        violations.add("E_AUDIO_FRAMES")
    if claims["duration_class"] == "natural_180s" and not 162 <= audio["audio_seconds"] <= 198:
        violations.add("E_AUDIO_DURATION_CLASS")
    if claims["semantic_natural_eos"] != observation["actual"]["semantic"]["natural_eos"]:
        violations.add("E_SEMANTIC_EOS")
    return sorted(violations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("claims", type=Path)
    args = parser.parse_args()
    violations = verify(json.loads(args.request.read_bytes()), args.log.read_text(encoding="utf-8"),
                        args.audio, json.loads(args.claims.read_bytes()))
    print(json.dumps({"violations": violations}, indent=2))
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
