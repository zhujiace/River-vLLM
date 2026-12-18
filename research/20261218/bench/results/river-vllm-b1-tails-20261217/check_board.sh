#!/usr/bin/env bash
set -eu
export NODE_PATH=${NODE_PATH:-/tmp/river-b1-board-pw-1217/node_modules}
export CHROME=${CHROME:-$HOME/.cache/ms-playwright/chromium_headless_shell-1217/chrome-headless-shell-linux64/chrome-headless-shell}
node "$(dirname "$0")/check_board.cjs" "$@"
