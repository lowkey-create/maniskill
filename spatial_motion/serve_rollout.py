import logging
from pathlib import Path
import sys
import time

import numpy as np
from openpi_client import image_tools

import jax

from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config

logging.basicConfig(level=logging.INFO, force=True)
print("JAX devices:", jax.devices(), flush=True)
if not any(device.platform == "gpu" for device in jax.devices()):
    raise RuntimeError("No CUDA device available to openpi")
checkpoint = Path(sys.argv[1]) / "model"
policy = policy_config.create_trained_policy(config.get_config("pi05_libero"), checkpoint)
warm = np.load(checkpoint.parent / "warmup.npz")
begin = time.monotonic()
print("Compiling first inference using a recorded SpatialMotion camera frame", flush=True)
def prepare_image(key):
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(warm[key], 224, 224))
sample = policy.infer({
    "observation/image": prepare_image("image"),
    "observation/wrist_image": prepare_image("wrist"),
    "observation/state": warm["state"],
    "prompt": "Move your end effector in a straight line 10 cm along the positive X axis of the robot base. Then stop.",
})["actions"]
assert sample.ndim == 2 and sample.shape[1] == 7 and np.isfinite(sample).all()
print("First model response", sample.shape, f"in {time.monotonic() - begin:.2f}s", flush=True)
server = websocket_policy_server.WebsocketPolicyServer(
    policy=policy, host="127.0.0.1", port=18000, metadata=policy.metadata,
)
print("Model loaded from", checkpoint, flush=True)
server.serve_forever()
