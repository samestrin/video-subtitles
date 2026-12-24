#!/usr/bin/env bash
# Fail unless the release tag in GITHUB_REF_NAME is v<version> from pyproject.toml.
# Run from the repository root; release.yml's verify job calls it before anything is built.
set -euo pipefail

ref="${GITHUB_REF_NAME:-}"
project=$(grep -m1 '^version = ' pyproject.toml | cut -d '"' -f 2)

if [ "${ref#v}" = "$ref" ] || [ "${ref#v}" != "$project" ]; then
  echo "Tag ${ref:-<none>} does not match pyproject version ${project} (expected v${project})" >&2
  exit 1
fi
echo "Tag ${ref} matches pyproject version ${project}"
