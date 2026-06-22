# Hotspot Mapper

Hotspot Mapper is a project for finding **small but meaningful groups of data
points** in complex, high-dimensional datasets. These groups, called hotspots,
may represent rare subpopulations, unusual behavior, or locally distinct
patterns that are difficult to identify from the original feature space.

The project first uses the Mapper algorithm from Topological Data Analysis to
turn a dataset into a graph. Each graph node represents a local cluster of
similar samples, while edges show that two clusters share samples. It then
searches for connected graph regions whose statistical characteristics differ
significantly from the rest of the graph.

## What This Project Does

Given a feature matrix and a target attribute, the project:

1. Reduces each sample to a one-dimensional lens value.
2. Divides the lens into overlapping regions.
3. Clusters samples locally and builds a Mapper graph.
4. Aggregates the target attribute for every graph node.
5. Finds connected candidate regions.
6. Uses the Mann-Whitney U test to determine whether a region is statistically
   different from the remainder of the graph.

The output consists of the Mapper graph, node-to-sample memberships, and a list
of detected hotspots with their nodes, samples, statistics, and p-values.

```text
High-dimensional data
        |
        v
  Lens projection
        |
        v
 Overlapping cover --> Local clustering --> Mapper graph
                                               |
                                               v
                                   Connected-region testing
                                               |
                                               v
                                      Detected hotspots
```

## Why Distribution-Guided Mapper?

Classical Mapper divides the lens range into uniformly sized intervals. This
can be sensitive to the interval count and overlap when samples are distributed
unevenly. Hotspot Mapper also provides a Gaussian-mixture cover whose intervals
adapt to dense and sparse areas of the lens distribution. The two cover types
can be used with the same graph construction and hotspot detection pipeline.

## Features

- Classical Mapper with configurable interval count and overlap
- Distribution-guided Mapper covers fitted to the lens distribution
- Support for scikit-learn clustering algorithms
- Connected-region hotspot detection using the Mann-Whitney U test
- Explicit node-to-sample memberships for downstream analysis
- Reproducible examples, automated tests, and GitHub Actions CI

## Installation

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[dev,notebooks]'
```

## Quick Start

```python
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

from hotspot_mapper import GaussianMixtureCover, build_mapper, detect_hotspots

lens = PCA(n_components=1, random_state=42).fit_transform(data).ravel()
result = build_mapper(
    data,
    lens,
    cover=GaussianMixtureCover(n_components=7, alpha=0.01),
    clusterer=DBSCAN(eps=0.15, min_samples=3),
)
hotspots = detect_hotspots(result, attributes=lens, alpha=0.05)
```

A complete executable example using the included Cat point cloud is available
at [`examples/cat_quickstart.py`](examples/cat_quickstart.py).

```bash
python3 examples/cat_quickstart.py
```

## Repository Layout

| Path | Purpose |
| --- | --- |
| `src/hotspot_mapper/` | Maintained implementation |
| `tests/` | Unit and integration tests |
| `examples/` | Small reproducible programs |
| `mapper-hotspot-scadj/` | Classical Mapper experiments and data |
| `D-Mapper_hotspot/` | Distribution-guided Mapper experiments |

The two experiment directories are retained as historical artifacts.
Their notebooks contain saved outputs and historical Windows paths, and are not
the supported API. New work should import `hotspot_mapper` from `src/`.

## Data and Reproducibility

The repository includes Cat, Horse, Human, Lion, and processed COVID-19 data.
Some historical notebooks reference external datasets that are not included.
See [`DATASETS.md`](DATASETS.md) for the available-file inventory. Randomized
operations in the maintained implementation default to seed `42`.

`detect_hotspots` returns unadjusted p-values. Analyses that test many candidate
regions should apply an appropriate multiple-testing correction.

## Development

```bash
python3 -m pytest
python3 -m ruff check .
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the contribution workflow.

## License

No software license has been declared. Copyright remains with the authors; no
permission to reuse, modify, or redistribute is implied. Add an explicit
license before inviting external reuse or contributions.
