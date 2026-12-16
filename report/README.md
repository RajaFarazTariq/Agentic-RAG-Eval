# Technical report

`report.pdf` is a short technical report on this project: the data, the five systems, the evaluation, the results and
the failure analysis.

## How it is built

- `tables/*.tex` are written from the graded test-set runs in `results/test/` by:

  ```powershell
  python -m scripts.report_tables
  ```

  so the report's numbers come from the same functions as the README's tables. A test (`tests/test_report.py`) fails if
  they are out of date.
- `figures/` holds the diagram and the chart of the README (`assets/*.svg`), rendered to PNG at twice their size in a
  browser.
- The PDF is built with [Tectonic](https://tectonic-typesetting.github.io) 0.17.0, a self-contained LaTeX engine that
  fetches the packages it needs on the first run:

  ```powershell
  tectonic report/report.tex
  ```
