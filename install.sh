#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
dir=$PWD
cd - >/dev/null
export LC_ALL=C.UTF-8
if [[ $(uname -sm) != "Linux x86_64" ]]; then echo 'SnapHead requires Linux x86-64.' >&2; exit 1; fi
if command -v python3 >/dev/null && python3 -IB -c 'import sys;sys.exit(sys.version_info < (3,9))'; then
  exec python3 -IB "$dir/installer/install.py" "$@"
fi
# Use the same pinned interpreter for a machine with no suitable Python.
cache=""
root="$HOME/.local/opt/snaphead"
offline=no
next=""
for arg in "$@";do
  case "$next" in cache) cache="$arg";next="";continue;; root) root="$arg";next="";continue;; esac
  case "$arg" in --cache) next=cache;; --root) next=root;; --cache=*) cache="${arg#*=}";; --root=*) root="${arg#*=}";; --offline) offline=yes;; --plan) cat "$dir/installer/sources.json"; exit 0;; esac
done
cache=${cache:-"$root/cache"}
digest=92940a1bb748262da34872b027228165fb2d421618492875ad9fe135da19e360
url='https://github.com/astral-sh/python-build-standalone/releases/download/20260320/cpython-3.10.20%2B20260320-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz'
mkdir -p "$cache"
tmp=$(mktemp -d "$cache/.bootstrap-XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
file="$cache/$digest"
if [[ ! -f "$file" ]];then
  if [[ $offline == yes ]];then echo 'Offline cache missing Python bootstrap.' >&2;exit 1;fi
  curl -q --proto '=https' --proto-redir '=https' --retry 3 -fsSL "$url" -o "$tmp/python.tgz"
  [[ $(sha256sum < "$tmp/python.tgz") == "$digest  -" ]]
  mv "$tmp/python.tgz" "$file"
fi
[[ $(sha256sum < "$file") == "$digest  -" ]] || { echo 'Bootstrap integrity failure' >&2;exit 1; }
tar -xzf "$file" -C "$tmp"
"$tmp/python/bin/python3.10" -IB "$dir/installer/install.py" "$@"
