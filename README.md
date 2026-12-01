# SpatialMotion in LIBERO

Panda free-space demonstrations with a fixed start, native LIBERO OSC_POSE at 20 Hz, and two 256×256 RGB cameras. The eight motion types and 6,996-episode quotas come from the fixed-start trajectory plan.

## Run

Use LIBERO at `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`, robosuite 1.4.1, MuJoCo 3.2.3, and the LeRobot v2.1 revision `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5` pinned by the target OpenPI revision. The tested I/O stack uses NumPy 1.26, PyAV 17.0, Datasets 3.6, PyArrow 19, PyTorch 2.7 and torchvision 0.22. FFmpeg must include libx264. For headless NVIDIA rendering use EGL and keep numerical libraries at one thread per worker.

```sh
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m spatial_motion.collect --pilot --workers 4 --output /data/libero-pilot
python -m spatial_motion.verify /data/libero-pilot/pilot --replays -1
python -m spatial_motion.collect --workers 8 --output /data/libero-full
python -m spatial_motion.verify /data/libero-full/train /data/libero-full/validation /data/libero-full/test
```

The path advances by 3.5 mm per target at 20 Hz. Composite waypoints settle for 8 steps at each junction and all motions hold for 20 steps after the final target. Geometric acceptance uses a 1 cm bidirectional path tolerance plus per-segment geometry checks. Target-to-measured distance at the same timestamp is recorded independently.

Use a new output directory for each run. Result and candidate counts are in `summary.json` and `candidates.jsonl`.

## Data

Each split is a LeRobot v2.1 dataset. One episode contains one instruction and one or more trajectory segments. Each frame stores pre-action world-frame robot state (XYZ, axis-angle, two finger positions), two RGB views, and the seven normalized commands actually sent to `env.step`. OpenPI reads `image`, `wrist_image`, `state`, `actions`, and the task prompt. For `pi05_base`, use the LIBERO field mapping with `extra_delta_transform=False` and compute normalization from the training split.

Per-episode evaluation files contain target and measured TCP in Panda base coordinates, including the initial and final points, plus tracking errors. The matching entry in `evaluation/episodes.jsonl` provides episode index, geometry, instruction and metrics. The verification command decodes LeRobot samples, replays their stored actions and writes a coverage figure for each split. To test the OpenPI training batch, point `HF_LEROBOT_HOME/spatialmotion/libero-<split>` at the split directory and run `python -m spatial_motion.verify_openpi <split-directory>` in the target OpenPI environment.
