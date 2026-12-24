# bench/

Measurements live here, not impressions. `quality/` is the answer-quality suite; speed comparisons of engines go
next to it.

Rules that keep the logs honest:

- `raw/` (in `.gitignore`): raw engine logs and `nvidia-smi`/`iostat` output from the very minute of the measurement.
- `NNN-<date>-<families>.md`: the conclusion: conditions, numbers with every repeat, what did not match, what
  was not measured.
- One conclusion = one hypothesis. The warm/cold page-cache difference has exceeded the difference between engines
  (measured outside this repository), so without separate warm and cold series "engine X is faster" is not written
  here.
- Ports and paths from logs go in without API keys: keys live only in files under `~/.config/`.
