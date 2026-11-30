# SpatialMotion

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

## Run the RGB-D-assisted PickCube diagnostic

This diagnostic uses the ManiSkill Panda and PickCube scene with camera
extrinsics and a reset posture measured in LIBERO. It uses an RGB-D
measurement of the red cube and compensates for the 6.4 mm difference
between the LIBERO and ManiSkill Panda tool centers.

Start the same local openpi service on port 18000 in the openpi environment.
In the SpatialMotion environment, with the openpi client available, run

~~~bash
.venv/bin/python -m spatial_motion.eval_pickcube results/pickcube_assisted
~~~

The VLA proposes the grasp. Once it sends a close command, the RGB-D
executor aligns the arm, waits until the TCP is within 4 mm of the
estimated grasp point, closes the gripper, and lifts. A trial passes when
ManiSkill detects a grasp and the cube stays at least 5 cm above its reset
height for five consecutive steps. The script records the VLA handoff,
executor phase, cube motion, and video for each of three fixed seeds.
