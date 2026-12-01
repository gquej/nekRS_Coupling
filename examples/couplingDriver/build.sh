#!/bin/bash
# Builds the coupling driver against an INSTALLED nekRS (NEKRS_HOME), with the public header only.
# Usage: NEKRS_HOME=<prefix> bash build.sh [output dir, default: this folder]
set -e
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here}"
: "${NEKRS_HOME:?set NEKRS_HOME to the nekRS install prefix}"
mpicxx -std=gnu++17 -O2 -g -I"$NEKRS_HOME/include/lib" "$here/couplingDriver.cpp" -o "$out/couplingDriver" \
  -L"$NEKRS_HOME/lib" -lnekrs -Wl,-rpath,"$NEKRS_HOME/lib" -Wl,-rpath,"$NEKRS_HOME/occa/lib"
echo "built $out/couplingDriver"
