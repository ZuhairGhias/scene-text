#!/system/bin/sh
set -eu
cd "$1"
shift
runner="$1"; device="$2"; model_a="$3"; model_b="$4"; want_a="$5"; want_b="$6"; shape="$7"; input="$8"; blocks="$9"
shift 9
owns_lock=0
release_lock() {
    if [ "$owns_lock" = 1 ]; then
        cmd power set-wakelock release PARTIAL_WAKE_LOCK >/dev/null && echo 'power temporary partial wake lock released'
        owns_lock=0
    fi
}
trap release_lock EXIT
trap 'exit 1' HUP INT TERM
locks=$(cmd power set-wakelock list 2>/dev/null) || locks=unavailable
if [ "${1:-}" = no-wake-lock ]; then
    echo 'power Android default policy'
elif echo "$locks" | grep 'PARTIAL_WAKE_LOCK' | grep -q 'held=true'; then
    echo 'power existing partial wake lock'
elif [ "$locks" != unavailable ] && cmd power set-wakelock acquire PARTIAL_WAKE_LOCK >/dev/null 2>&1; then
    owns_lock=1
    echo 'power temporary partial wake lock acquired'
else
    echo 'power Android default policy'
fi
"./$runner" "--device=$device" "--module=$model_a" "--pair_b=$model_b" --function=dbnet "--input=$shape=@$input" "--pair_expected_a=$want_a" "--pair_expected_b=$want_b" "--pair_blocks=$blocks" --pair_warmups=4
