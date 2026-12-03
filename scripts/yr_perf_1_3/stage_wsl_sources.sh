#!/usr/bin/env bash
set -euo pipefail

root=${1:-"$HOME/yue2-research/upstream"}
mkdir -p "$root"
cd "$root"

stage() {
    local project=$1 revision=$2 arm=$3 expected
    expected="${project##*/}-$revision"
    if [[ ! -f "$arm.tar.gz" ]]; then
        curl -fsSL --connect-timeout 15 --max-time 120 --retry 1 \
            "https://codeload.github.com/$project/tar.gz/$revision" -o "$arm.tar.gz.partial"
        mv "$arm.tar.gz.partial" "$arm.tar.gz"
    fi
    sha256sum "$arm.tar.gz"
    if [[ ! -d "$expected" ]]; then
        tar -xzf "$arm.tar.gz"
    fi
    test -d "$expected"
    printf 'arm=%s revision=%s source=%s\n' "$arm" "$revision" "$expected"
}

stage yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork c67d541a40f8bf851e9fc1e925f5316638838cd6 sglang-pr5-base
stage yiakwy-xpu-ml-framework-team/AMD-sglang-benchmark-fork 3ec259fc297582d343d5791060aa64b9441e6c51 sglang-pr5-head
stage yiakwy-xpu-ml-framework-team/flash-float-jit-kernels f475f82c27c120d11f1f58e0123a5bce030246e7 flash-pr38-head
stage AIwork4me/yue2.cpp 81f3200e8b138b9a20077422d40bcfaaf204b353 yue2-cpp
stage AIwork4me/ggml 39927eae359a6a57118c179e63287d699627fb20 ggml
