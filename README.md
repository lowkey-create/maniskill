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
