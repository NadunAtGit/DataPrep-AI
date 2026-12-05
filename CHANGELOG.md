# Changelog

## 0.2.0

- New tool `fill_missing`: fill the empty cells of a column with a value you choose
  (for example 0 when "no reviews" means zero). Needs your approval and creates a
  new dataset version.
- New tool `export_dataset`: save any dataset version as CSV, Parquet or Excel into
  the exports folder (`DATAPREP_EXPORT_DIR`, default `<first allowed folder>/exports`).
  Never overwrites an existing file.
- Docker: reports and exports are written to the mounted `./data` folder.

## 0.1.0

- First release: analysis tools, resources, prompts, approvals, dashboard app,
  Streamable HTTP with token authentication, Docker image.