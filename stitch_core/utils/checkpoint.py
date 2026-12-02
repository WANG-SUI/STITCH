"""Shared checkpoint IO, including the previous Matching pickle location."""
from copy import deepcopy
from pathlib import Path
import pickle
import torch


class _LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Historical names are handled only while reading existing model files.
        if module in ("stitch_core.api.structure_flow", "stitch_core.structure_flow") and name == "Matching":
            from stitch_core.structure_flow import SliceMatching
            return SliceMatching
        if module == "stitch_core.trainers.autoencoder":
            from stitch_core.configs.autoencoder import AutoencoderTrainingConfig, AutoencoderLossWeights
            if name == "AutoencoderTrainingConfig":
                return AutoencoderTrainingConfig
            if name == "AutoencoderLossWeights":
                return AutoencoderLossWeights
        if module in ("stitch_core.trainers.saga", "stitch_core.trainers.saga_types"):
            from stitch_core.configs.autoencoder import AutoencoderTrainingConfig, AutoencoderLossWeights
            if name == "SagaTrainConfig":
                return AutoencoderTrainingConfig
            if name == "SagaLossWeights":
                return AutoencoderLossWeights
        return super().find_class(module, name)


class _CheckpointPickle:
    """Torch pickle protocol for previously saved configuration objects."""
    __name__ = "pickle"
    Unpickler = _LegacyUnpickler
    load = staticmethod(pickle.load)


def load_checkpoint_state(path, device="cpu"):
    """Read weights/metadata, resolving historical pickle paths locally."""
    return torch.load(path, map_location=device, weights_only=False, pickle_module=_CheckpointPickle)


def write_checkpoint(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return path


def read_checkpoint(path, config=None, device=None):
    path = config.resolve(path) if config is not None else Path(path)
    location = device or (config.runtime.device if config is not None else "cpu")
    state = load_checkpoint_state(path, location)
    # Keep the existing metadata key so previous model files remain readable.
    if config is None and "api_config" not in state:
        raise ValueError("Supply config when loading a checkpoint without experiment metadata.")
    config = deepcopy(config if config is not None else state["api_config"])
    config.runtime.device = location
    return state, config
