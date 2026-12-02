#!/bin/bash
# sh/remote_run.sh - git pull on the build machine, build there, copy the binary to a Slurm H100
# cluster, submit it with Slurm, optionally wait and fetch the results into data/h100/.
#
# Runs on a Linux shell with ssh + scp (WSL, ...). Set the hosts first:
#   export BUILD_HOST=user@build-machine   # has CUDA, CMake, Qt 5, OpenCV and a clone of this repo
#   export CLUSTER=user@cluster            # Slurm login node with H100 nodes
#   export KEY=~/.ssh/id_ed25519           # optional; default ssh keys otherwise
#
# usage: sh/remote_run.sh [options] [-- <args of run 1> [:: <args of run 2> ...]]
#   -t TARGET   make target / binary name in bin/ (default test_benchmark)
#   -n NAME     binary name on the cluster (default TARGET_MMDD-HHMM)
#   -T TIME     Slurm time limit per run (default 04:00:00)
#   -w SECONDS  after submitting, poll the jobs up to SECONDS, then fetch every --results=DIR
#   -B SECONDS  max wait for the build (default 150; a build still running is resumed on rerun)
#   -s          pull + build only (no copy, no submit)
#   -x          discard local (uncommitted) changes on sevan before the pull
#   -b BRANCH   git branch sevan builds (default: the current branch of this checkout)
#   -f JOBS     only wait/fetch: comma separated job ids; needs -w and the same run args
# Each run's args go to the binary; give every run its own --results=DIR.
# example:
#   sh/remote_run.sh -w 120 -- --size=4096 --batch=16384 --results=r4096 :: --size=4096 --batch=1024 --results=r4096_small
set -euo pipefail

KEY=${KEY:-}
SEVAN=${BUILD_HOST:?set BUILD_HOST=user@build-machine}
SEVAN_SRC=workspace/hfft
SEVAN_BUILD=workspace/build-hfft
CLUSTER=${CLUSTER:?set CLUSTER=user@cluster-login-node}
CLUSTER_DIR=hfft
REPO=$(cd "$(dirname "$0")/.." && pwd)
RESULTS_LOCAL=$REPO/data/h100
# no key file at KEY: ssh / scp use the default keys (~/.ssh)
IDENTITY=""
[ -n "$KEY" ] && [ -f "$KEY" ] && IDENTITY="-i $KEY"
SSH="ssh $IDENTITY -o BatchMode=yes -o ConnectTimeout=15"
SCP="scp -q $IDENTITY -o BatchMode=yes -o ConnectTimeout=15"

TARGET=test_benchmark; NAME=""; TIME=04:00:00; WAIT=0; BUILD_WAIT=150; SYNC_ONLY=0; JOBS=""; DISCARD=0
while getopts "t:n:T:w:B:sf:xb:" o; do
    case $o in
        t) TARGET=$OPTARG ;; n) NAME=$OPTARG ;; T) TIME=$OPTARG ;; w) WAIT=$OPTARG ;;
        B) BUILD_WAIT=$OPTARG ;; s) SYNC_ONLY=1 ;; f) JOBS=$OPTARG ;; x) DISCARD=1 ;; b) BRANCH=$OPTARG ;; *) sed -n '2,20p' "$0"; exit 2 ;;
    esac
done
shift $((OPTIND - 1)); [ "${1:-}" = "--" ] && shift
NAME=${NAME:-${TARGET}_$(date +%m%d-%H%M)}

# the cluster forces a menu: commands go through `terminal` on stdin; output between markers
cluster() {
    printf '%s\n' "cd ~/$CLUSTER_DIR; echo @@B; $1; echo @@E; exit" | timeout 90 $SSH -T "$CLUSTER" terminal 2>&1 \
        | sed 's/\x1b\[[0-9;?]*[a-zA-Z]//g' | sed -n '/^@@B/,/^@@E/p' | grep -v '^@@' || true
}

# split the run args at "::"
RUNS=(); cur=""
for a in "$@"; do
    if [ "$a" = "::" ]; then RUNS+=("$cur"); cur=""; else cur+="${cur:+ }$a"; fi
done
[ -n "$cur" ] && RUNS+=("$cur")

results_dirs() { for r in "${RUNS[@]}"; do grep -oE -- '--results=[^ ]+' <<< "$r" | cut -d= -f2; done; }

wait_and_fetch() {
    local ids=$1 end=$((SECONDS + WAIT)) s=""
    while :; do
        s=$(cluster "squeue -h -j $ids -o '%i %T %M'")
        if ! grep -qE 'PENDING|RUNNING' <<< "$s"; then break; fi
        if [ $SECONDS -ge $end ]; then
            echo "still in the queue:"; echo "$s"
            echo "resume: $0 -f $ids -w <seconds> -- ${RUNS[*]:+...same run args...}"; return 3
        fi
        sleep 30
    done
    for j in ${ids//,/ }; do echo "== job $j"; cluster "tail -2 logs/hfft_$j.log; grep -hE 'skip:|out of memory|error' logs/hfft_$j.log | tail -5"; done
    mkdir -p "$RESULTS_LOCAL"
    for d in $(results_dirs); do
        $SCP -r "$CLUSTER:$CLUSTER_DIR/$d" "$RESULTS_LOCAL/" && echo "fetched $RESULTS_LOCAL/$d" || echo "no results dir $d"
    done
}

if [ -n "$JOBS" ]; then wait_and_fetch "$JOBS"; exit $?; fi

# 1. update the build machine (sevan below) from git (nothing is copied from this machine). Local changes on
#    sevan block the pull; -x discards them (tracked files only, untracked files stay).
BRANCH=${BRANCH:-$(git -C "$(dirname "$0")/.." branch --show-current 2>/dev/null)}
echo "== git pull on $SEVAN:$SEVAN_SRC (branch ${BRANCH:-current})"
$SSH "$SEVAN" "cd $SEVAN_SRC && git fetch -q && \
    if [ -n \"\$(git status --porcelain --untracked-files=no)\" ]; then \
        if [ $DISCARD = 1 ]; then git checkout -- . && echo 'discarded local changes'; \
        else echo 'sevan has local changes (rerun with -x to discard them):'; git status --short --untracked-files=no; exit 4; fi; \
    fi && { [ -z \"$BRANCH\" ] || git checkout -q \"$BRANCH\"; } && git pull -q --ff-only && git log --oneline -1"

# 2. build on sevan in the background (survives this shell); a running build is waited for, not restarted
echo "== build $TARGET on sevan"
$SSH "$SEVAN" "cd $SEVAN_BUILD && if [ -f build_remote_run.pid ] && kill -0 \$(cat build_remote_run.pid) 2>/dev/null; \
    then echo '(build already running)'; \
    else rm -f build_remote_run.log; nohup sh -c 'make -j\$(nproc) $TARGET > build_remote_run.log 2>&1; echo rc=\$? >> build_remote_run.log' \
        > /dev/null 2>&1 & echo \$! > build_remote_run.pid; fi"
end=$((SECONDS + BUILD_WAIT))
while :; do
    rc=$($SSH "$SEVAN" "grep -oE '^rc=[0-9]+' $SEVAN_BUILD/build_remote_run.log 2>/dev/null | tail -1" || true)
    [ -n "$rc" ] && break
    if [ $SECONDS -ge $end ]; then echo "build still running; rerun the same command to continue"; exit 3; fi
    sleep 10
done
if [ "$rc" != "rc=0" ]; then
    echo "build FAILED ($rc):"; $SSH "$SEVAN" "grep -E ' error|Error ' $SEVAN_BUILD/build_remote_run.log | head -15"; exit 1
fi
echo "build ok"
[ $SYNC_ONLY = 1 ] && exit 0

# 3. sevan -> here -> cluster (sevan cannot reach the cluster). First the binaries of finished jobs
#    go (a job deletes its own at its end, see sh/cluster/submit.sh; this catches the rest): every
#    test_* in ~/hfft whose name is not the job name of a queued or running job of ours.
cluster 'for f in test_*; do [ -f "$f" ] || continue; squeue -h -u "$USER" -o %j | grep -qxF "$f" || rm -f "$f"; done' > /dev/null
echo "== copy bin/$TARGET -> $CLUSTER:$CLUSTER_DIR/$NAME"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
$SCP "$SEVAN:$SEVAN_SRC/bin/$TARGET" "$tmp/$NAME"
md5sum "$tmp/$NAME"
$SCP "$tmp/$NAME" "$CLUSTER:$CLUSTER_DIR/$NAME"
[ ${#RUNS[@]} -eq 0 ] && { echo "no run args: copied only"; exit 0; }

# 4. submit one Slurm job per run
cmds="chmod +x $NAME"
# the job name is the binary's: submit.sh deletes the binary after the last job that runs it
for r in "${RUNS[@]}"; do cmds+="; sbatch --time=$TIME --job-name=$NAME submit.sh $NAME $r"; done
out=$(cluster "$cmds"); echo "$out"
ids=$(grep -oE 'Submitted batch job [0-9]+' <<< "$out" | awk '{print $4}' | paste -sd,)
[ -z "$ids" ] && { echo "submit FAILED"; exit 1; }
echo "jobs: $ids"
echo "wait/fetch later: $0 -f $ids -w 1800 -- $(printf '%s :: ' "${RUNS[@]}" | sed 's/ :: $//')"

# 5. optional wait + fetch
[ "$WAIT" -gt 0 ] && wait_and_fetch "$ids"
exit 0
