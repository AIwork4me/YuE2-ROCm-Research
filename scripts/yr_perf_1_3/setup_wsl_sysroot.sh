#!/usr/bin/env bash
set -euo pipefail

profile=${1:-"$HOME/yue2-research/environments/jammy-sysroot"}
mkdir -p "$profile/debs" "$profile/root"
cd "$profile"
packages=(libc6=2.35-0ubuntu3 libc6-dev=2.35-0ubuntu3 linux-libc-dev=5.15.0-25.25 libstdc++-11-dev libgcc-11-dev libgcc-s1 libstdc++6)
for package in "${packages[@]}"; do
    request=$(apt-get --print-uris download "$package")
    uri=$(awk -F"'" 'NF>2 {print $2; exit}' <<<"$request")
    [[ "$uri" == */ubuntu/pool/* ]] || { echo "Unable to resolve $package" >&2; exit 1; }
    filename="debs/${package%%=*}.deb"
    if [[ ! -f "$filename" ]]; then
        relative="${uri#*/ubuntu/pool/}"
        curl -fsSL --max-time 45 "https://archive.ubuntu.com/ubuntu/pool/$relative" -o "$filename.partial" ||
            curl -fsSL --max-time 45 "https://security.ubuntu.com/ubuntu/pool/$relative" -o "$filename.partial" ||
            curl -fsSL --max-time 45 "${uri/http:/https:}" -o "$filename.partial"
        mv "$filename.partial" "$filename"
    fi
    sha=$(grep -oE 'SHA(256|512):[0-9a-f]+' <<<"$request")
    case "$sha" in
        SHA256:*) printf '%s  %s\n' "${sha#*:}" "$filename" | sha256sum -c - ;;
        SHA512:*) printf '%s  %s\n' "${sha#*:}" "$filename" | sha512sum -c - ;;
    esac
    dpkg-deb -x "$filename" root
done
