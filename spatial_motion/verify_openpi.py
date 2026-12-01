"""Read one pi05_libero training batch from a locally registered dataset."""
import argparse
import dataclasses
import json
from pathlib import Path


def main():
    from openpi.training import config, data_loader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    training = config.get_config("pi05_libero")
    training = dataclasses.replace(
        training, name="pi05_spatialmotion_libero", batch_size=2, num_workers=0,
        data=dataclasses.replace(training.data, repo_id="spatialmotion/libero-" + args.root.name),
    )
    observation, actions = next(iter(data_loader.create_data_loader(
        training, num_batches=1, skip_norm_stats=True, framework="pytorch",
    )))
    result = dict(actions=list(actions.shape), state=list(observation.state.shape),
                  images={key: list(value.shape) for key, value in observation.images.items()},
                  prompt_tokens=list(observation.tokenized_prompt.shape))
    assert actions.shape[:2] == (2, 10)
    assert observation.tokenized_prompt.shape[0] == 2
    assert sum(mask.sum().item() for mask in observation.image_masks.values()) == 4
    (args.root / "openpi_verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
