"""MODEL ADAPTER TEMPLATE: give this file to the design team (or a vendor).

They fill in setup() and predict() so the scorecard can run THEIR model on OUR
test audio. They never see the test labels. Copy this file next to their model
weights, fill in the TODOs, then run:

    python -m scorecard score --truth path/to/truth.csv --model path/to/this_file.py --out results/their_model

Rules for the developer:
  * predict() gets raw audio only. Do all preprocessing (resampling, mel spectrogram,
    normalisation) inside it, exactly as the fielded node would.
  * Return a score per window: higher means more likely a drone.
  * Declare every recording you trained or tuned on (TRAINING_RECORDINGS or
    TRAINING_MANIFEST). The scorecard fails H1 if any test recording appears there,
    and marks the run INCOMPLETE if you declare nothing.
"""
import numpy as np

NAME = "Design team CNN vX"         # TODO: shown at the top of the scorecard
DEFAULT_THRESHOLD = 0.5             # TODO: the threshold you would field
WINDOW_S = 1.0                      # TODO: seconds of audio per prediction
HOP_S = 0.5                         # TODO: seconds between window starts
MODEL_SAMPLE_RATE = 16000           # TODO: the rate your model was trained at

# TODO: one of these two
TRAINING_RECORDINGS: list[str] = []         # recording_ids used for training or validation
# TRAINING_MANIFEST = "training_set.csv"    # or a CSV with a recording_id column (site, date optional)

_model = None


def setup():
    """Called once before scoring. Load weights here."""
    global _model
    # --- Keras / TensorFlow example ---
    # import tensorflow as tf
    # _model = tf.keras.models.load_model("drone_cnn.keras")
    # --- PyTorch example ---
    # import torch
    # _model = torch.jit.load("drone_cnn.pt").eval()
    _model = None


def _resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    """Simple linear resampler. Use librosa.resample if your training pipeline did."""
    if sr == target:
        return x
    n = int(round(len(x) * target / sr))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def _features(clip: np.ndarray, sr: int) -> np.ndarray:
    """TODO: make this EXACTLY the training preprocessing, e.g.
        import librosa
        m = librosa.feature.melspectrogram(y=clip, sr=sr, n_fft=1024, hop_length=256, n_mels=64)
        return librosa.power_to_db(m, ref=np.max)
    """
    raise NotImplementedError("Fill in the feature extraction used in training")


def predict(waveform: np.ndarray, sample_rate: int):
    """waveform: mono float32 in [-1, 1]. Return one score per window (array), or (t_start, t_end, score) rows."""
    x = _resample(waveform, sample_rate, MODEL_SAMPLE_RATE)
    win, hop = int(WINDOW_S * MODEL_SAMPLE_RATE), int(HOP_S * MODEL_SAMPLE_RATE)
    feats = [_features(x[i:i + win], MODEL_SAMPLE_RATE) for i in range(0, len(x) - win + 1, hop)]
    if not feats:
        return np.zeros(0)
    batch = np.stack(feats)[..., None]          # (n, mels, frames, 1) for a 2-D CNN
    # --- Keras ---
    # probs = _model.predict(batch, verbose=0)
    # return probs[:, DRONE_CLASS_INDEX]
    # --- PyTorch ---
    # import torch
    # with torch.no_grad():
    #     logits = _model(torch.from_numpy(batch).permute(0, 3, 1, 2).float())
    #     return torch.softmax(logits, 1)[:, DRONE_CLASS_INDEX].numpy()
    raise NotImplementedError("Call your model here")
