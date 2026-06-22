# Dataset Inventory

This file records the data that is physically present in the repository. It is
intended to make the examples and historical notebooks easier to navigate.

| Repository file | Rows | Columns | Notes |
| --- | ---: | ---: | --- |
| `mapper-hotspot-scadj/cat/cat-reference.csv` | 7,207 | 3 | Headerless point cloud |
| `mapper-hotspot-scadj/Horse/horse-reference.csv` | 8,431 | 3 | Headerless point cloud |
| `mapper-hotspot-scadj/Human/human.csv` | 4,707 | 3 | Header row excluded |
| `mapper-hotspot-scadj/lion/lion-reference.csv` | 5,000 | 3 | Headerless point cloud |
| `mapper-hotspot-scadj/covid/dis_matrix.csv` | 357 | 357 | Processed distance matrix |
| `mapper-hotspot-scadj/covid/fixed_distance_matrix.csv` | 357 | 357 | Processed distance matrix |

## External Data

The following datasets referenced by historical notebooks are not included:

- Elephant and Flamingo OBJ point clouds
- Diabetes dataset used by the experiment notebook
- Original COVID-19 RNA sequences

Historical notebooks also contain absolute Windows paths. They are retained as
artifacts, while maintained examples resolve repository-relative paths.
