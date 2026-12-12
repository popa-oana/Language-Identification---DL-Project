# Language Identification — Deep Learning Research Project

## Academic Information

| Field | Details |
|---|---|
| Author | Oana Maria Popa |
| University | University of Craiova |
| Master's Programme | Software Engineering |
| Course | Deep Learning |
| Assigned Topic | 5.6 — Language Identification |
| Academic Year | 2026–2027 |

## 1. Project Overview

This project investigates automatic written language
identification using lightweight Transformer architectures.

Language identification is a multiclass classification
problem in Natural Language Processing (NLP), in which
a model determines the language of a given text.

The research focuses on the relationship between
classification performance, architectural complexity,
input text length and computational efficiency.

The project is designed as a reproducible experimental
study, with emphasis on algorithmic understanding,
scientific evaluation and critical analysis rather than
graphical application development.

## 2. Research Objectives

The main objectives of this research are:

- Design and implement a lightweight character-level
  Transformer for automatic language identification.
- Train and evaluate the proposed architecture using
  the WiLI-2018 benchmark dataset.
- Compare the Transformer with a supervised FastText
  baseline in terms of classification performance,
  inference speed and model size.
- Investigate the impact of input text length on
  language identification performance.
- Apply model quantization and evaluate its impact
  on computational efficiency and classification quality.
- Investigate the feasibility of browser-based inference
  using the quantized model.
- Ensure experimental reproducibility through documented
  configurations, source code and computational notebooks.

## 3. Proposed Methodology

The proposed approach consists of a custom encoder-only
Transformer operating at character level.

The architecture is intended to include:

- Character-level tokenization;
- Trainable character embeddings;
- Positional encoding;
- Multi-head self-attention;
- Feed-forward neural networks;
- Residual connections and layer normalization;
- Masked pooling;
- Multiclass classification.

The final architecture and hyperparameters will be
established through preliminary experiments and
validation results.

## 4. Dataset

The proposed experimental dataset is WiLI-2018
(Wikipedia Language Identification), introduced
by Martin Thoma in 2018.

The benchmark contains 235,000 Wikipedia text
samples covering 235 languages.

Dataset source:

https://zenodo.org/records/841984

Associated research paper:

https://arxiv.org/abs/1801.07779

The dataset preparation, preprocessing decisions,
data partitions and experimental subsets will be
documented during the dataset analysis stage.

## 5. Experimental Directions

The planned experimental study includes:

| Experiment | Objective |
|---|---|
| Transformer evaluation | Assess the proposed architecture |
| FastText comparison | Evaluate accuracy, speed and model size |
| Text length analysis | Measure robustness to limited context |
| Model quantization | Evaluate compression and inference efficiency |
| Browser inference | Validate client-side model execution |

Additional experiments may investigate architectural
complexity and robustness to linguistic perturbations.

All reported results will be obtained through actual
experimental runs.

## 6. Technologies

### Development and Research

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pytest

### Planned Extensions

- FastText
- ONNX
- ONNX Runtime
- ONNX Runtime Web
- JavaScript

### Development Environments

- JetBrains PyCharm
- Google Colab
- Jupyter Notebooks
- Git and GitHub

## 7. Computational Environment

The project uses two complementary computational
environments.

### Local Development

- Operating system: Windows 10, 64-bit
- Processor: AMD Ryzen 7 5700U
- Installed RAM: 8 GB
- Graphics: Integrated AMD Radeon Graphics
- Python: 3.12.10
- PyTorch: 2.9.1+cpu
- Execution device: CPU

### Cloud-Based Training

The initial Google Colab environment was validated
using the following configuration:

- Operating system: Linux, x86_64
- Python: 3.13.18
- PyTorch: 2.14.1+cu130
- GPU: NVIDIA Tesla T4
- Reported GPU memory: 14.56 GiB
- Total RAM: 12.67 GiB
- CUDA version reported by PyTorch: 13.0

Cloud resources may vary between sessions.
The actual configuration used for each experiment
will be recorded separately.

## 8. Reproducibility

The project will provide:

- Versioned source code;
- Documented software dependencies;
- Dataset preparation instructions;
- Experimental configuration files;
- Computational notebooks;
- Raw experimental results;
- Evaluation and visualization scripts;
- Step-by-step execution instructions.

The initial Windows development environment is
recorded in `requirements-local-lock.txt`.

### Supporting Documentation

- [Research Plan](docs/research_plan.md)
- [Computational Environment and Setup Instructions](docs/computational_environment.md)
- [Local Environment Validation Results](results/environment/local_initial.json)

The project dependencies are defined in `requirements.txt`.

A reusable environment diagnostic script is available at
`scripts/check_environment.py`.

The diagnostic can be executed locally using:

```bash
python scripts/check_environment.py --device cpu
```

The script verifies the software dependencies, hardware
configuration, tensor operations, gradient computation
and basic neural network training functionality.

### Initial Environment Validation

The preliminary environment validation is available in:

[00 — Environment Setup and Validation](notebooks/00_environment_setup.ipynb)

This notebook verifies hardware availability,
software dependencies, tensor operations and
the basic neural network training pipeline.

It does not represent an evaluation of the
proposed language identification model.

## 9. Development Roadmap

- [x] Requirements analysis
- [x] Initial research direction
- [x] GitHub repository initialization
- [x] Local Python environment configuration
- [x] PyTorch CPU validation
- [x] Google Colab GPU validation
- [x] Preliminary training pipeline validation
- [x] Research methodology specification
- [x] Experimental protocol definition
- [x] Computational environment documentation
- [x] Dependency configuration
- [x] Reusable environment diagnostic implementation
- [ ] Dataset acquisition and analysis
- [ ] Text preprocessing and tokenization
- [ ] Transformer implementation
- [ ] Model training and evaluation
- [ ] FastText baseline
- [ ] Comparative experimental analysis
- [ ] Text length sensitivity analysis
- [ ] Model quantization
- [ ] Browser-based inference
- [ ] Additional robustness experiments
- [ ] Final technical report
- [ ] Scientific presentation

## 10. Preliminary References

1. Vaswani, A., et al. (2017).
   Attention Is All You Need.
   https://arxiv.org/abs/1706.03762

2. Thoma, M. (2018).
   The WiLI Benchmark Dataset for Written
   Language Identification.
   https://arxiv.org/abs/1801.07779

3. Joulin, A., et al. (2017).
   Bag of Tricks for Efficient Text Classification.
   https://aclanthology.org/E17-2068/

4. Bishop, C. M., & Bishop, H. (2024).
   Deep Learning: Foundations and Concepts.
   Springer.
   https://www.bishopbook.com/

5. Sharma, A. (2020).
   Language Identification using Transformers.
   https://medium.com/swlh/language-identification-using-transformers-8511743604b7

## Project Status

Under development — research methodology specification
and initial computational environment validation completed.

The next development stage focuses on dataset acquisition,
exploratory data analysis and preparation of the experimental
data partitions.

The implementation and experimental results will be
documented progressively throughout the development process.
