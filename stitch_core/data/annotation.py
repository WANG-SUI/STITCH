"""Reusable annotation transfer for single slices and streamed atlases."""
from copy import deepcopy
import numpy as np
import scipy.sparse as sp


class Annotator:
    """Fit random forests and transfer labels to generated slices."""

    def __init__(self, config):
        self.config = deepcopy(config)
        self.classifiers = {}

    def _features(self, adata):
        values = adata.obsm[self.config.data.latent_key] if self.config.annotation.representation == "latent" else adata.X
        return values.toarray() if sp.issparse(values) else np.asarray(values)

    def train(self, observed):
        if not self.config.annotation.enabled:
            return self
        settings = self.config.annotation
        if settings.classifier != "rf":
            raise ValueError("annotation.classifier must be rf.")
        from sklearn.ensemble import RandomForestClassifier

        features = self._features(observed)
        self.classifiers = {}
        for key in settings.labels or (self.config.data.label_key,):
            labels = observed.obs[key].astype(str)
            classifier = RandomForestClassifier(
                n_estimators=settings.n_estimators, class_weight=settings.class_weight,
                max_depth=settings.max_depth, min_samples_leaf=settings.min_samples_leaf,
                max_features=settings.max_features, n_jobs=settings.n_jobs,
                random_state=self.config.runtime.seed)
            classifier.fit(features, labels)
            self.classifiers[key] = classifier
        return self

    def infer(self, generated):
        if not self.config.annotation.enabled:
            return generated
        if not self.classifiers:
            raise RuntimeError("Train the annotator before label transfer.")
        for key, classifier in self.classifiers.items():
            for output in generated.values():
                if output.n_obs:
                    labels = classifier.predict(self._features(output))
                    output.obs[key] = labels
        return generated


def annotate_slices(generated, observed, config):
    """Fit and apply annotation models for a single reconstruction task."""
    return Annotator(config).train(observed).infer(generated)
