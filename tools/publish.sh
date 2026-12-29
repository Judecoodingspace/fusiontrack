#!/usr/bin/env bash
# Offline backup is opt-in. Push only the explicit research repository.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
python -B tools/context.py --check
if [[ -n "$(git status --porcelain)" ]]; then
    echo "Review and commit outstanding files before publishing." >&2
    exit 1
fi
sha=$(git rev-parse HEAD)
if (( $# > 1 )) || [[ $# == 1 && $1 != --backup-only ]]; then
    echo "Usage: bash tools/publish.sh [--backup-only]" >&2
    exit 2
fi
if [[ ${1:-} == --backup-only ]]; then
    mountpoint -q /fusiontrackdata || { echo "Persistent volume not mounted" >&2; exit 1; }
    folder=/fusiontrackdata/backups/FusionTrack
    mkdir -p "$folder"
    tmp=$(mktemp -d)
    file="fusiontrack-$(date -u +%Y%m%dT%H%M%SZ)-${sha:0:12}.bundle"
    git bundle create "$tmp/$file" HEAD "$(git symbolic-ref HEAD)"
    git bundle verify "$tmp/$file"
    cp -n "$tmp/$file" "$folder/"
    cmp "$tmp/$file" "$folder/$file"
    (cd "$folder" && sha256sum "$file" > "$file.sha256")
    echo "Backup $folder/$file"
    (cd "$folder" && sha256sum -c "$file.sha256")
    exit 0
fi
url=https://github.com/Judecoodingspace/fusiontrack.git
git push "$url" "$sha:refs/heads/main"
remote=$(git ls-remote "$url" refs/heads/main | cut -f1)
[[ "$remote" == "$sha" ]] || exit 1
echo "Verified https://github.com/Judecoodingspace/fusiontrack/blob/$sha/GPT_CONTEXT.md"
