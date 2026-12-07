#!/usr/bin/env bash
set -euo pipefail

probe_setup() {
    local setup=$1 compiler=$2
    # Use a clean shell so one CANN installation cannot supply another's headers.
    env -i HOME="$HOME" PATH=/usr/local/bin:/usr/bin:/bin \
        bash --noprofile --norc -s -- "$setup" "$compiler" <<'BASH'
setup=$1
compiler=$2
if ! source "$setup" >/dev/null; then
    echo 'Could not load this environment.'
    exit 1
fi
if ! bisheng_path=$(type -P bisheng); then
    echo 'This environment did not expose bisheng.'
    exit 1
fi
printf 'bisheng: %s\n' "$(readlink -f -- "$bisheng_path")"

check_header() {
    printf '#include "acl/acl.h"\n' | "$compiler" "$@" -x c++ -E - >/dev/null 2>&1
}

if check_header; then
    echo 'ACL header: the Host compiler finds it after sourcing.'
    printf 'Build with:\n  source %q\n  bash learning/build.sh\n' "$setup"
    exit 0
fi

shopt -s nullglob
for root in "${ASCEND_HOME_PATH:-}" "${ASCEND_TOOLKIT_HOME:-}" "${setup%/*}"; do
    [[ -n $root && -d $root ]] || continue
    for include_dir in "$root/include" "$root/runtime/include" "$root"/*-linux/include; do
        [[ -f $include_dir/acl/acl.h ]] || continue
        if check_header -I "$include_dir"; then
            printf 'Include dir: %s\n' "$include_dir"
            printf 'Build with an explicit include path:\n  source %q\n' "$setup"
            printf '  CPLUS_INCLUDE_PATH=%q bash learning/build.sh\n' "$include_dir"
            exit 2
        fi
    done
done

echo 'The Host compiler could not preprocess acl/acl.h with this environment.'
exit 1
BASH
}

if [[ ${1:-} == --probe ]]; then
    shift
    if ! compiler=$(type -P "${CXX:-c++}"); then
        echo 'A Host C++ compiler is needed to check the ACL header.' >&2
        exit 1
    fi
    setups=("$@")
    if ((${#setups[@]} == 0)); then
        setups=(/usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh
                "$HOME/Ascend/cann/set_env.sh" "$HOME/Ascend/ascend-toolkit/set_env.sh")
    fi

    recommended_setup=''
    fallback_setup=''
    for setup in "${setups[@]}"; do
        if [[ ! -r $setup ]]; then
            printf 'Skipping unavailable script: %s\n' "$setup"
            continue
        fi
        setup=$(realpath -s -- "$setup")
        printf '\nTrying %s\n' "$setup"
        if probe_setup "$setup" "$compiler"; then
            [[ -n $recommended_setup ]] || recommended_setup=$setup
        elif [[ $? == 2 && -z $fallback_setup ]]; then
            fallback_setup=$setup
        fi
    done

    if [[ -n $recommended_setup ]]; then
        printf '\nRecommended: source %q\n' "$recommended_setup"
        exit 0
    fi
    if [[ -n $fallback_setup ]]; then
        printf '\nRecommended: source %q and use the include path shown for it.\n' "$fallback_setup"
        exit 0
    fi
    echo 'No usable CANN setup found. Pass the path to a custom set_env.sh after --probe.' >&2
    exit 1
fi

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
