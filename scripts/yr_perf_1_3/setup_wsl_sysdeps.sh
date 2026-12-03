#!/usr/bin/env bash
set -euo pipefail
profile=${1:-"$HOME/yue2-research/environments/jammy-user-deps"}
mkdir -p "$profile"
cd "$profile"
for package in libatomic1 libgomp1; do
    uri=$(apt-get --print-uris download "$package" | awk -F"'" 'NF>2 {print $2; exit}')
    [[ "$uri" == */ubuntu/pool/* ]] || { echo "Unable to resolve Ubuntu package $package" >&2; exit 1; }
    url="https://archive.ubuntu.com/ubuntu/pool/${uri#*/ubuntu/pool/}"
    curl -fsSL --max-time 30 --retry 1 "$url" -o "$package.deb"
    sha256sum "$package.deb"
    dpkg-deb -x "$package.deb" .
done
