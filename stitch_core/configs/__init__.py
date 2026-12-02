"""Shared lightweight experiment configuration."""
from .autoencoder import AutoencoderLossWeights, AutoencoderTrainingConfig
from .experiment import ExperimentConfig

__all__ = ["ExperimentConfig", "AutoencoderTrainingConfig", "AutoencoderLossWeights"]
