"""Validated experiment data with reproducible splits and tuning guards."""
from .loading import load_dataset
from .schema import (DatasetMetadata, DatasetPartition, DatasetRole, DatasetValidationError,
                     DataLeakageError, ExperimentDataset, ExperimentSample, Split, require_development,
                     validate_independent_datasets)
from .splitting import DatasetASplits, ExperimentData, prepare_experiment_data, split_dataset_a
from .tuning import DevelopmentOnlyTuner, WeightOptimizer, WeightSearchConfig, WeightSearchTrial, WeightOptimizationResult, fit_normalizer_on_development
from .research import ExperimentConfig, HyperparameterTuner, SelectedExperiment, ConfigurationTrial
