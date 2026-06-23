# CQS-Agent

Code release for **Calibrated Queue-Set Agent (CQS-Agent)**, a learning-to-optimize interface for fixed-capacity disruption review.

The repository contains a compact, data-free implementation of the core decision layer:

- calibrated queue-set scoring with `n_i * p_hat_i`;
- fixed-capacity top-fraction selection;
- event-capture and event-gain audit;
- bin-level calibration-gap audit;
- calibration-robust lower event-mass certificate;
- a synthetic-data smoke test.

## What is included

```text
src/cqs_agent/
  core.py        Core queue selection, capture, calibration, and robust certificate logic
scripts/
  smoke_test.py  End-to-end synthetic smoke test
data/
  README.md      Data access notes only; no data are included
results/
  README.md      Output folder placeholder; no result files are included
```

## What is not included

No manuscript files, submission files, generated figures, local experiment outputs, or raw data are stored in this repository. Public data must be downloaded from their original providers according to their terms of use.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

The smoke test creates a synthetic airport-hour panel, fits no model, and verifies the decision layer with pre-generated calibrated probabilities. It writes no large artifacts.

## Core idea

For an airport-hour `i`, let `p_hat_i` be the calibrated scheduled-arrival event probability and `n_i` be the scheduled-arrival exposure. A fixed-capacity review queue that consumes one unit of workload per airport-hour maximizes expected reviewed event count by ranking:

```text
score_i = n_i * p_hat_i
```

The implementation keeps `p_hat_i` available for calibration audit and uses `score_i` for fixed-capacity selection.

## Data

The study uses public operational data sources such as flight on-time records, surface weather observations, and traffic-management advisories. This repository does not redistribute those data.

See `data/README.md` for data-source notes.

## License

MIT License.
