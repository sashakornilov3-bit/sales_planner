# Third-party notices

The project uses only free, open-source runtime libraries. It does not call paid
APIs, external model services, telemetry endpoints, or cloud storage at runtime.

| Package | License | Usage |
|---|---|---|
| pandas | BSD-3-Clause | Tabular processing |
| openpyxl | MIT | XLSX I/O |
| pyarrow | Apache-2.0 | Local Parquet I/O |
| PyYAML | MIT | Local YAML configuration |
| python-holidays | MIT | Local Russian holiday calendar |
| LightGBM | MIT | Local gradient boosting |
| statsmodels | BSD-3-Clause | Local ETS baseline |
| pytest | MIT | Test runner only |

The authoritative license text and copyright notices for each package are
distributed inside the corresponding installed package metadata. When producing
a redistributable build, include those notices and the applicable license files
with the build artifacts. This file is an engineering inventory, not legal
advice.
