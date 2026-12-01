# SpatialMotion

## Fixed-start square RGB and LeRobot v2.1

Generate the fixed-start corpus with the same Panda `pd_ee_pose` controller.
Both scene cameras render native 256 by 256 RGB. The common start is
`[0.505, 0, 0.260]` metres in the Panda base frame. The plan removes
duplicate ordered paths, screens tracking at the common start, and fills
the per-action quotas from deterministic replacement candidates.

Run from the repository root with the ManiSkill interpreter. Supply the
interpreter from the pinned openpi/LeRobot v2.1 environment for the writer.

```bash
.venv/bin/python -m spatial_motion.generate_fixed_corpus --pilot \
  --export-python /path/to/openpi/.venv/bin/python --output results/fixed_pilot
.venv/bin/python -m spatial_motion.generate_fixed_corpus --num-envs 64 \
  --export-python /path/to/openpi/.venv/bin/python --output results/fixed_lerobot
```

The full plan allocates 5,069 training, 563 validation, and 1,364 test
episodes. Each output split has its own LeRobot v2.1 metadata, numeric
Parquet tables, two H.264 camera videos per episode, and trajectory plot.
The manifest maps episode indices to language and trajectory parameters.
Actions are the native 7D absolute targets in the Panda base frame.
The state is the pre-action TCP pose in the same frame. Joint positions,
joint velocities, tracking error, and flattened camera calibration are
stored separately. Episodes end after their own motion samples and the
20-step terminal hold. Temporary HDF5 shards are discarded after export.

## Original variable-start collection

Generate motion demonstrations for a Panda arm in ManiSkill 3.0.1. The
deterministic plan uses 11 reference planes and eight motion types, with
7,392 training, 1,188 validation, and 1,364 test demonstrations.

## Run the plan

Use Linux with a CUDA-enabled PyTorch installation, an NVIDIA Vulkan device,
and FFmpeg with `ffprobe`. Install `mani-skill==3.0.1`, `h5py`, `matplotlib`,
`imageio` and `imageio-ffmpeg` into the project environment.

Run from the repository root. Give each collection command a fresh output
directory on the data disk.

```bash
.venv/bin/python -m unittest spatial_motion.test_plan
.venv/bin/python -m spatial_motion.generate_corpus --plan-only --output results/plan
OMP_NUM_THREADS=1 .venv/bin/python -m spatial_motion.generate_corpus --pilot --output /root/rivermind-data/spatial_pilot
OMP_NUM_THREADS=1 .venv/bin/python -m spatial_motion.generate_corpus --output /root/rivermind-data/spatial_corpus
```

The pilot records 16 demonstrations. The full collector uses 64 parallel
environments by default. Set `--num-envs` to change the batch size and
`--video-envs` to change the number of preview videos per camera and shard.
Each demonstration keeps both complete RGB streams in HDF5.

## Inspect results

```bash
.venv/bin/python -m spatial_motion.verify /root/rivermind-data/spatial_corpus
.venv/bin/python -m spatial_motion.plot_corpus /root/rivermind-data/spatial_corpus
```

`manifest.json` maps each accepted episode and instruction to an HDF5 shard
and slot. Each split, motion family, and recording shard gets a trajectory
overview. Each family also gets a `by_plane.png` breakdown. See
[the collection notes](spatial_motion/NOTES.md) for geometry, the data layout,
and acceptance criteria.

## Reproduce the pi0.5-LIBERO rollouts

These are the scripts used on js02. They assume the SpatialMotion checkout
is at /root/maniskill_project with its ManiSkill .venv. The separate openpi
runtime uses upstream commit 215abfb217dbac7d5f1273282331b9b1866c0479.

The data directory /root/rivermind-data/spatial_rollout_openpi holds the
openpi checkout at openpi-src/, the official pi05_libero checkpoint from
gs://openpi-assets/checkpoints/pi05_libero at model/, the PaliGemma tokenizer
at checkpoints/big_vision/paligemma_tokenizer.model, and a warmup.npz with
image, wrist, and state arrays from a SpatialMotion reset. The runner expects
model/.download_complete after the complete checkpoint has been downloaded.
These runtime files live on the data disk.

~~~bash
cd /root/maniskill_project
base=/root/rivermind-data/spatial_rollout_openpi
cp spatial_motion/serve_rollout.py "$base/serve_rollout.py"
bash spatial_motion/run_suite.sh           # Six original trials
bash spatial_motion/run_extended_suite.sh  # Eight additional trials and expert controls
~~~

Run the suites sequentially. The server loads the checkpoint and runs one
warmup inference before listening on local WebSocket port 18000.
At each step the client sends both RGB frames, the robot state, and the
instruction, then executes the first action from the returned chunk.
Outputs are saved in the data directory under trials/.


## Evaluate unassisted VLA on PickCube

The task uses ManiSkill's Panda and PickCube scene, with a wrist camera and
a visible green goal in the RGB observations. The model receives two RGB
images, Panda proprioception, and a language prompt. The bridge converts
the model action into a ManiSkill command and applies its gripper command.
The client executes five model actions before taking a new prediction.

With the local openpi service listening on port 18000, run:

~~~bash
mkdir -p results
.venv/bin/python -m spatial_motion.eval_pickcube results/pickcube_vla
~~~

The six trials cover lifting the cube and moving it to the green target,
each at three fixed initial seeds. A lift requires ManiSkill to detect a
grasp and the cube to remain at least 5 cm above its starting height for
five consecutive steps. The placement trials also require the native
PickCube success condition. The runner saves model actions, applied
commands, measurements and video. Cube and goal poses are used for
logging and scoring.

## Run the four line tasks in native LIBERO

Use the same LIBERO and openpi runtime as the native LIBERO benchmark.
The client imports the official example helpers from openpi/examples/libero,
so that directory and the pinned LIBERO checkout must be on PYTHONPATH.
Run the client by file path with the LIBERO interpreter. It uses MuJoCo and
does not need ManiSkill's Python packages.

Start the local openpi service on port 18000, then run:

~~~bash
python spatial_motion/eval_libero_lines.py --output results/libero_lines/model
python spatial_motion/eval_libero_lines.py --expert --output results/libero_lines/expert
~~~

Each trial resets to the same LIBERO-Spatial bowl-and-plate scene and moves
the Panda to [0.505, 0, 0.260] m in its base frame. The model is scored
on four 10 cm straight motions along +X, -X, +Z, and -Z. The robot takes
the first five native LIBERO actions per inference and runs for 120 steps
at 20 Hz. The thresholds are 1 cm for length error, 10 degrees for heading
error, and 1 cm for maximum distance from the desired line segment.
Each output directory contains videos, per-step actions and TCP positions,
trajectory plots, and a summary.
