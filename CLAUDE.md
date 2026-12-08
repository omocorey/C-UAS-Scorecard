# C-UAS Scorecard: context for Claude

## The project
USMA Systems Engineering capstone, AY2026-27, client PAE Fires. Acoustic detection of
Group 1 drones (counter-UAS). There are two paired teams:
- **Design team**: builds the acoustic node (microphone, windscreen, mount, CNN on mel spectrograms,
  detection logic) and reports a detection range vs false-alarm trade-off curve.
- **Test & Evaluation team (this repo, the user is team lead)**: defines "good enough",
  designs the field experiment, keeps training and test data apart, and delivers a reference
  dataset plus this **scoring software**, which must give the same scorecard for any system:
  ours, the design team's, or a vendor's. Also re-scores the AY26 models as the baseline.

Measures the client cares about: detection range at a stated false-alarm rate, warning time,
false alarms per hour, minimum detectable SNR, plus accuracy, precision, recall and F1.

## How the code works
- `python -m scorecard score --truth T --model adapter.py --out results/X` runs a model on the
  test audio through an adapter (`templates/model_adapter_template.py`). `--detections scores.csv` takes
  a CSV of precomputed scores instead.
- `scorecard/io.py` loads and validates the truth log and audio. `metrics.py` labels windows,
  builds alarms, computes metrics and sweeps thresholds. `criteria.py` judges the results against
  `criteria.yaml`. `report.py` writes the HTML. `pipeline.py` ties it together.
- `criteria.yaml` holds every pass/fail number. Change thresholds there, never in code. The numbers are
  PROPOSALS until agreed with PAE Fires.
- Judged at the "fa_matched" operating point: the threshold with the most recall while
  false alarms per hour stay at or under the target. That keeps comparisons between systems fair.
- `examples/make_demo.py` makes SYNTHETIC data. It is not field data.

## Rules
- Never commit field recordings, truth logs, results or model weights (`.gitignore` blocks them).
  The project material is marked CUI.
- Keep scoring deterministic: the same inputs must produce the same scorecard.
- Accuracy is reported but never used for pass/fail, because it rewards silence when drones are rare.
- After changing code, rerun the demo to check:
  `python examples/make_demo.py && python -m scorecard score --truth examples/demo_data/truth.csv --model examples/demo_harmonic_detector.py --out results/demo_harmonic`

## Next steps (as of Dec 2026)
- Map the real data-collection sheet's columns (`truth_column_map` in criteria.yaml).
- Wrap the AY26 model in an adapter and score it as the baseline.
- Agree the criteria numbers with the client.
