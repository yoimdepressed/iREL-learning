# Using the ADA cluster

ADA is the institute's shared GPU cluster (HPC). You don't run things directly
on it. You *ask* the scheduler, **SLURM**, for GPUs/CPUs/time, and it gives you
a slot on a compute node when one is free. This is the workflow the seniors
walked us through.

> Exact partitions, account names, quotas and paths change, so check the
> cluster's own docs or ask a senior for the current values. The commands
> below are the standard SLURM ones.

## The mental model

```
your laptop ──ssh──► login node ──(sinteractive / sbatch)──► compute node with GPUs
                      (no heavy work here!)                   (where training runs)
```

- The **login node** is shared by everyone. Only use it to edit files, submit
  jobs and check status. **Never train on it.**
- **Compute nodes** have the GPUs. You only get there through SLURM.

## Logging in

```bash
ssh <username>@ada.iiit.ac.in          # off campus you may need the VPN first
```

Set up SSH keys (`ssh-copy-id`) so you don't type your password every time.
Use **`tmux`** or **`screen`** so a dropped connection doesn't kill your
session.

## Interactive jobs (for debugging)

```bash
sinteractive -c 8 -g 1                  # ADA's shortcut: 8 CPUs, 1 GPU, drops you into a shell on a compute node
# standard SLURM equivalent:
srun --gres=gpu:1 -c 8 --mem=32G --time=02:00:00 --pty bash
nvidia-smi                              # confirm you actually got a GPU
```

Good for testing code and checking memory. Don't keep an idle interactive GPU
for hours, because other people are waiting for it.

## Batch jobs (for real training)

Write a script and submit it. It runs even after you log out.

```bash
#!/bin/bash
#SBATCH --job-name=train-moe
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out          # %x = job name, %j = job id

source ~/miniconda3/etc/profile.d/conda.sh
conda activate myenv

# copy data to the node's fast local scratch, run, copy results back
mkdir -p /scratch/$USER && rsync -a ~/data/ /scratch/$USER/data/
python train.py --data /scratch/$USER/data --out /scratch/$USER/out
rsync -a /scratch/$USER/out/ ~/results/
```

```bash
sbatch train.sh
```

## Checking on things

| Command | What it does |
|---|---|
| `squeue -u $USER` | your jobs: `PD` = pending (waiting for resources), `R` = running |
| `scancel <jobid>` | kill a job |
| `sinfo` | node states: `idle` (free), `mix` (partly used), `alloc` (full), **`drain`** (not taking new jobs, usually maintenance), `down` |
| `sacct -j <jobid>` | what happened to a finished job (exit code, time, memory) |
| `tail -f logs/<name>-<id>.out` | watch the output live |

## Storage

- **Home** is small and backed up. Keep code, configs and envs there, not
  datasets or checkpoints.
- **Shared/project storage** holds bigger datasets and checkpoints.
- **`/scratch` on the compute node** is fast local disk. Copy data there at the
  start of a job and **copy results back before the job ends**, because
  scratch can be wiped.
- `scp` / `rsync` move files between your laptop and the cluster.

## Environments

- Install Miniconda in your home dir and make one env per project
  (`conda create -n myenv python=3.11`), or use `uv`/venv.
- **Match the PyTorch CUDA build to the node's driver.** Check with
  `nvidia-smi`; a mismatch is the classic "torch can't see the GPU" bug.
- Some software is available as modules: `module avail`, `module load cuda/…`.

## Etiquette and lessons

- Ask for what you need. Asking for 4 GPUs "just in case" leaves you stuck in
  the queue longer and blocks others.
- **Checkpoint regularly** and make training resumable, because jobs hit
  time limits. (I built exactly this into my
  [Kaggle training code](../02-moe-optimizers-decoding/): save before the
  session deadline, then resume.)
- Log to W&B or files so you can monitor runs without staying logged in.
- Keep an eye on quota (`du -sh ~/*`), since a full home dir breaks everything
  in weird ways.
