# Acoustic C-UAS Scorecard

You give it **our ground-truth log** and **any team's detector**, and it gives back one scorecard:
accuracy, precision, recall, F1, false alarms per hour, detection range at a stated
false-alarm rate, warning time, minimum detectable SNR, a breakdown by wind, and a
**GOOD ENOUGH / NOT GOOD ENOUGH** verdict against `criteria.yaml`.

The same inputs always produce the same scorecard, whether the system is ours, the design team's, or a vendor's.

## Setup (once)

```
pip install -r requirements.txt
pip install soundfile        # optional: needed only for float/24-bit/FLAC audio
```
Run every command from inside this folder (the one containing `scorecard/`).

**Never commit field recordings, truth logs, results or model weights to this repo.** `.gitignore` blocks the common file types.

## Try it on the demo data

The demo data is synthetic: simulated rotor tones, wind and confusers. It is not field data.

```
python examples/make_demo.py
python -m scorecard score --truth examples/demo_data/truth.csv --model examples/demo_harmonic_detector.py --out results/demo_harmonic
python -m scorecard score --truth examples/demo_data/truth.csv --model examples/demo_loudness_detector.py --out results/demo_loudness
python -m scorecard compare results/demo_loudness/scorecard.json results/demo_harmonic/scorecard.json --out results/comparison.html
```
Open `results/demo_harmonic/scorecard.html` in a browser.

## Scoring the design team's model

1. **Truth log.** Export the data-collection sheet as CSV (or .xlsx) with one row per
   time segment of a recording. See `templates/truth_template.csv`.

   | column | required | meaning |
   |---|---|---|
   | recording_id | yes | unique id per audio file |
   | t_start_s, t_end_s | yes | segment start/end, seconds from start of the file |
   | drone_present | yes | 1/0 (yes/no also works) |
   | audio_file | for --model | path to the .wav, relative to the truth file (default `<recording_id>.wav`) |
   | range_m | for range & warning time | drone range during the segment. Use short segments (2-10 s) on moving passes |
   | wind_mps | for wind breakdown | measured wind speed |
   | snr_db | for min detectable SNR | measured signal-to-noise |
   | pass_id | optional | groups segments into one pass; consecutive drone segments are grouped automatically |
   | drone_model, site, date, notes | optional | site+date are used by the leakage check |

   If our sheet uses other column names, map them in `criteria.yaml` under `truth_column_map`.
   Check a log before a test with `python -m scorecard validate --truth truth.csv`.

2. **The model.** Give the design team `templates/model_adapter_template.py`. They fill in
   `setup()` (load weights) and `predict(waveform, sample_rate)` (return a score per window),
   and list what they trained on. Then:
   ```
   python -m scorecard score --truth data/truth.csv --model their_adapter.py --out results/ay27_v1
   ```
   If they can only send scores rather than code (a vendor, for example), take a CSV with
   `recording_id,t_start_s,t_end_s,score` and run `--detections their_scores.csv` instead.
   Speed (H7) can't be checked that way.

3. **AY26 baseline.** Wrap the AY26 model in an adapter the same way, score it, and use
   `compare` to put it next to AY27.

## Outputs (in `--out`)

| file | what |
|---|---|
| `scorecard.html` | the report: verdict, criteria, trade-off curve, range/wind/SNR breakdown, passes |
| `scorecard.json` | every number, for comparing runs and keeping records |
| `tradeoff_curve.csv` | detection range and recall at every threshold (the range vs false-alarm curve) |
| `windows_scored.csv`, `passes.csv` | per-window and per-pass detail, for digging into misses |
| `detections.csv` | the model's raw scores (when run with `--model`) |

## How "good enough" is decided

See `criteria.yaml`; every number in it is a **proposal to agree with PAE Fires**.

* **Hard constraints** (all must pass): no train/test leakage, at most 1 false alarm per hour,
  detection range of at least 150 m at that false-alarm rate, recall and precision of at least 80%,
  at least 50 m range in high wind, and running in real time.
* **Competing measures** (0 to 100 score): range, warning time, F1, false-alarm rate,
  minimum detectable SNR, and how much range survives in wind.
* **Operating point:** each system is judged at the threshold that gives it the most
  recall while staying at or under the false-alarm target, so systems are compared fairly.
  The developer's own threshold is shown next to it.
* **Statistical honesty:** recall, precision and false-alarm rate carry 95% confidence
  intervals. A result that meets the line only on the point estimate shows **PASS\***
  (not yet demonstrated). The report also says how many hours of no-drone audio are needed
  to support the false-alarm claim: about 3 hours for a target of 1 per hour.
* **Accuracy is reported, not judged.** When drones are rare, a detector that never alarms
  still scores high accuracy.
