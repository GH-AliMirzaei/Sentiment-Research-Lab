# Sentiment Analysis Research Experiments

This repository contains independent experimental implementations of sentiment analysis methods, including aspect-based classification, multimodal fusion, multilingual graph models, and structured sentiment graph prediction.

## Repository organization
- `paper-reproductions/scripts` - experiment entry points and execution configuration
- `paper-reproductions/src/paperlab` - model and data processing implementations
- `paper-reproductions/tests` - automated correctness checks
- `paper-reproductions/results` - evaluation metrics and experiment reports

## Experimental reporting
Results are associated with specific data splits, training settings, checkpoint selection criteria and evaluation measures. Studies may use adapted architectures or datasets; such differences must be retained in the experiment records. Metrics from different tasks are not directly interchangeable.

Generated datasets, cached features and model checkpoints are kept outside the tracked source and metrics artifacts.
