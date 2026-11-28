#!/bin/bash
# Double-click this file to build the competition ZIP on your Desktop.
# It leaves out things judges must NOT get (.venv, .git, .env / API keys, caches).
cd "$(dirname "$0")" || exit 1
echo "=== SurgeSense submission ZIP ==="
read -r -p "Team name (no spaces): " TEAM
read -r -p "Team number: " NUM
NAME="${TEAM// /}-${NUM// /}"
echo
ls ./*.mp4 ./*.mov >/dev/null 2>&1 && echo "OK   video found" || echo "WARNING: no video (.mp4 or .mov) in this folder yet"
ls ./*.pdf >/dev/null 2>&1 && echo "OK   PDF document found" || echo "WARNING: no three-page document (.pdf) in this folder yet"
if grep -rIlE --exclude-dir=.venv --exclude-dir=.git "gsk_[A-Za-z0-9]{20,}" . ; then
  echo "STOP: an API key was found in the file(s) above. Remove it, then try again."
  read -r -p "Press Enter to close"; exit 1
fi
TMP=$(mktemp -d)
rsync -a --exclude ".venv" --exclude ".git" --exclude ".env" --exclude "__pycache__" --exclude ".DS_Store" \
      --exclude ".claude" --exclude ".agents" --exclude "setup_log.txt" --exclude "installed_versions.txt" \
      --exclude "make_submission_zip.command" --exclude "docs/THREE_PAGE_DOCUMENT_DRAFT.md" ./ "$TMP/$NAME/"
rm -f "$HOME/Desktop/$NAME.zip"
(cd "$TMP" && zip -rq "$HOME/Desktop/$NAME.zip" "$NAME")
rm -rf "$TMP"
echo
echo "Made $HOME/Desktop/$NAME.zip  ($(du -h "$HOME/Desktop/$NAME.zip" | cut -f1))"
echo "Upload it at stripecompetition.com -> Profile -> My Submissions."
open -R "$HOME/Desktop/$NAME.zip"
read -r -p "Press Enter to close"
