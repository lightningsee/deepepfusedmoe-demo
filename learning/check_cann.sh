#!/usr/bin/env bash
set -euo pipefail

printf 'ASCEND_HOME_PATH=%s\n' "${ASCEND_HOME_PATH:-<unset>}"
printf 'ASCEND_TOOLKIT_HOME=%s\n' "${ASCEND_TOOLKIT_HOME:-<unset>}"

status=0
if bisheng_path=$(type -P bisheng); then
    printf 'bisheng: %s\n' "$(readlink -f -- "$bisheng_path")"
else
    echo 'bisheng: not found in PATH. Source the CANN set_env.sh first.' >&2
    status=1
fi

# Paths passed on the command line can point to a custom CANN installation.
roots=("${ASCEND_HOME_PATH:-}" "${ASCEND_TOOLKIT_HOME:-}" /usr/local/Ascend "${HOME:-}/Ascend" "$@")
mapfile -t headers < <(
    for root in "${roots[@]}"; do
        if [[ -n $root && -d $root ]]; then
            root=$(cd -- "$root" && pwd -P)
            find -L "$root" -type f -path '*/acl/acl.h' -print 2>/dev/null || true
        fi
    done | sort -u
)

if ((${#headers[@]} == 0)); then
    echo 'acl/acl.h: not found in the searched CANN directories.' >&2
    echo 'For a custom installation, pass its directory as an argument.' >&2
    exit 1
fi

for header in "${headers[@]}"; do
    printf 'ACL header:  %s\n' "$header"
    printf 'Include dir: %s\n' "${header%/acl/acl.h}"
done

exit "$status"
