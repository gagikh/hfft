# Cluster folder (one-time setup)

`sh/remote_run.sh` copies the binary to `~/hfft` on the cluster (`$CLUSTER`) and submits it with
`sbatch submit.sh <binary> <args>`. The folder needs, once:

```
~/hfft/submit.sh      this folder's submit.sh
~/hfft/logs/          Slurm output (logs/hfft_<job>.log)
~/hfft/lib-cu13/      the CUDA 13 libraries the binary needs (cufft, nvidia-ml, ...); and libcufft
```

Copy it the way `sh/remote_run.sh` reaches the cluster (through this machine; sevan cannot reach it),
e.g. `scp sh/cluster/submit.sh $CLUSTER:hfft/` after `mkdir -p hfft/logs` there.

On the build machine (`$BUILD_HOST`, called sevan in the scripts), once:

```
cd ~/workspace && git clone https://github.com/gagikh/hfft.git
mkdir -p build-hfft && cd build-hfft
cmake -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=90a-real ../hfft
```
