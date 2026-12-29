#!/usr/bin/env bash
set -eu
bin="$HOME/.local/state/rua-robodojo/main-tmux"
exec /lib64/ld-linux-x86-64.so.2 --library-path "$bin/usr/lib/x86_64-linux-gnu" "$bin/usr/bin/tmux" "$@"
