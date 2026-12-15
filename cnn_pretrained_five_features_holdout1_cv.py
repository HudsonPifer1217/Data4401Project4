"""MobileNetV2 with five manual features and Holdout Set 1 in five-fold CV.

Run from the project root (with cnn.py and Data/ in that directory):
    python cnn_pretrained_five_features_holdout1_cv.py

Outputs are written to results/pretrained_five_features_holdout1_cv/.
Requires TensorFlow, NumPy, pandas, matplotlib, Pillow, and openpyxl.
"""

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers

from cnn import (
    CLASSES,
    DATA_DIR,
    HOLDOUT_DIRS,
    SEED,
    confusion_matrix,
    load_folder,
    plot_confusion,
    plot_history,
)

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
IMG_SIZE = 224               # MobileNetV2's native ImageNet resolution
BATCH_SIZE = 32
HEAD_EPOCHS = 60             # phase 1: frozen base (upper bound, early stopping)
FINE_TUNE_EPOCHS = 30        # phase 2: top of base unfrozen
FINE_TUNE_LAYERS = 40        # how many of the base's last layers to unfreeze
OUT_DIR = Path("results/pretrained_five_features_holdout1_cv")
HOLDOUT_LABELS_PATH = Path("Project04-TestSet01-TeamChernowitz.xlsx")
N_FOLDS = 5
SELECTED_FEATURES = ["street_or_road", "child_present", "snow_or_ice",
                     "night_or_day", "concert_present"]
FEATURES_PATH = Path("Data 4401 Project 4_ Feature Tracking and Labeling.xlsx")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_labeled_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs, ys, names = [], [], []
    for label, cls in enumerate(CLASSES):
        images, files = load_folder(DATA_DIR / cls, IMG_SIZE)
        xs.append(images)
        ys.append(np.full(len(images), label, dtype=np.int32))
        names.extend(f"{cls}/{f}" for f in files)
        print(f"  {cls}: {len(images)} images")
    return np.concatenate(xs), np.concatenate(ys), names


def stratified_kfold(y: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Return an array assigning each sample a fold id in [0, n_folds).

    Each class is shuffled and dealt round-robin into the folds, so every fold
    has (almost) the same Alex/Kelly ratio as the full dataset.
    """
    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    for label in np.unique(y):
        idx = rng.permutation(np.where(y == label)[0])
        fold_of[idx] = np.arange(len(idx)) % n_folds
    return fold_of


# ----------------------------------------------------------------------------
# Manual features
# ----------------------------------------------------------------------------
# Use the same fixed encoding for training and for both holdout sets. These
# categories are the project's annotation schema, not fitted from validation data.
BINARY_FEATURES = [
    "people_main_subject", "street_or_road", "sunset_sunrise", "leading_lines",
    "close_up", "candid", "historic_structure", "food_or_drink", "child_present",
    "arid_landscape", "indoor", "overhead_view", "board_game", "snow_or_ice",
    "sky_majority", "night_or_day", "nature_or_city", "concert_present",
    "rule_of_thirds",
]
PERSON_SCALE_CATEGORIES = ["no_person", "small", "medium", "large"]
N_MANUAL = len(BINARY_FEATURES) + len(PERSON_SCALE_CATEGORIES)


def load_manual_features(path: Path) -> pd.DataFrame:
    """Read labels keyed by image filename; stop on missing or invalid labels."""
    frame = pd.read_excel(path, sheet_name="Feature_Labels", engine="openpyxl")
    required = ["image_id", *BINARY_FEATURES, "person_scale"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing spreadsheet columns: {missing}")
    frame = frame.dropna(subset=["image_id"]).copy()
    frame["image_id"] = frame["image_id"].astype(str).str.strip()
    duplicates = frame.loc[frame["image_id"].duplicated(keep=False), "image_id"]
    if not duplicates.empty:
        raise ValueError(f"Duplicate image IDs: {duplicates.tolist()[:10]}")
    return frame.set_index("image_id")


def features_for_files(frame: pd.DataFrame, names: list[str]) -> np.ndarray:
    # The spreadsheet uses filenames; training names include the class directory.
    ids = [Path(name).name for name in names]
    missing = sorted(set(ids) - set(frame.index))
    if missing:
        raise ValueError(f"No spreadsheet rows for {len(missing)} images: {missing[:10]}")
    rows = frame.loc[ids]
    binary = rows[BINARY_FEATURES].apply(pd.to_numeric, errors="coerce")
    invalid = binary.isna() | ~binary.isin([0, 1])
    if invalid.to_numpy().any():
        i, j = np.argwhere(invalid.to_numpy())[0]
        raise ValueError(f"Missing/invalid binary label for {ids[i]}: {BINARY_FEATURES[j]}")
    scale = rows["person_scale"].fillna("").astype(str).str.strip().str.lower()
    bad = ~scale.isin(PERSON_SCALE_CATEGORIES)
    if bad.any():
        i = int(np.flatnonzero(bad.to_numpy())[0])
        raise ValueError(f"Invalid person_scale for {ids[i]}: {scale.iloc[i]!r}")
    one_hot = np.column_stack([(scale == category).to_numpy(dtype=np.float32)
                               for category in PERSON_SCALE_CATEGORIES])
    return np.concatenate([binary.to_numpy(dtype=np.float32), one_hot], axis=1)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def build_model(n_manual: int) -> tuple[keras.Model, keras.Model]:
    """Return (full_model, pretrained_base)."""
    augment = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.15),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomContrast(0.15),
        ],
        name="augmentation",
    )

    base = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = augment(inputs)
    # MobileNetV2 expects pixels scaled to [-1, 1].
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
    # training=False keeps the base's BatchNorm layers in inference mode, even
    # after unfreezing; otherwise small batches wreck the pretrained statistics.
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    manual_inputs = keras.Input(shape=(n_manual,), name="manual_features")
    x = layers.Concatenate(name="image_and_manual_features")([x, manual_inputs])
    outputs = layers.Dense(1, activation="sigmoid")(x)  # P(photo is Kelly's)

    return keras.Model([inputs, manual_inputs], outputs, name="alex_vs_kelly_mobilenetv2_manual"), base


def compile_model(model: keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )


def callbacks(patience: int) -> list:
    return [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-7
        ),
    ]


def merge_histories(*histories: keras.callbacks.History) -> keras.callbacks.History:
    """Concatenate per-epoch metrics from both phases for one training plot."""
    merged = keras.callbacks.History()
    merged.history = {}
    for h in histories:
        for key, values in h.history.items():
            merged.history.setdefault(key, []).extend(values)
    return merged


def train_one_fold(X_train, y_train, X_val, y_val, fold: int, subset_dir: Path):
    """Train on four folds and early-stop using the remaining validation fold."""
    keras.backend.clear_session()            # free the previous subset model
    keras.utils.set_random_seed(SEED + fold)
    model, base = build_model(X_train[1].shape[1])

    # ---- Phase 1: train only the new head ----
    compile_model(model, 1e-3)
    h1 = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=HEAD_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks(patience=10),
        verbose=2,
    )
    head_acc = model.evaluate(X_val, y_val, verbose=0)[1]
    print(f"  phase 1 (head only) val accuracy: {head_acc:.3f}")

    # ---- Phase 2: fine-tune the top of the base ----
    base.trainable = True
    for layer in base.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    for layer in base.layers:  # keep BatchNorm frozen; see note in build_model
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, 1e-5)
    h2 = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=FINE_TUNE_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks(patience=8),
        verbose=2,
    )
    plot_history(merge_histories(h1, h2), subset_dir / f"fold{fold + 1}_training_curves.png")
    return model, head_acc


# ----------------------------------------------------------------------------
# Random subsets and true holdout labels
# ----------------------------------------------------------------------------
def subset_columns(features):
    """Map selected feature names to the matching encoded feature columns."""
    indices = [BINARY_FEATURES.index(name) for name in features if name != "person_scale"]
    if "person_scale" in features:
        indices.extend(range(len(BINARY_FEATURES), N_MANUAL))
    return indices


def load_holdout1_truth(path, files):
    # This workbook has image filenames in column A and actual labels in E.
    raw = pd.read_excel(path, sheet_name=0, header=None, engine="openpyxl")
    records = raw.iloc[:, [0, 4]].copy()
    records.columns = ["file", "actual"]
    records = records.dropna(subset=["file"])
    records["file"] = records["file"].astype(str).str.strip()
    records = records[records["file"].str.lower().str.endswith(".png")].copy()
    records["actual"] = records["actual"].fillna("").astype(str).str.strip().str.lower()
    if records["file"].duplicated().any():
        raise ValueError("Duplicate image names in Holdout Set 1 label workbook")
    label_map = {name.lower(): i for i, name in enumerate(CLASSES)}
    bad = records[~records["actual"].isin(label_map)]
    if not bad.empty:
        raise ValueError(f"Missing/invalid true labels: {bad['file'].tolist()}")
    truth = records.set_index("file")["actual"]
    missing = sorted(set(files) - set(truth.index))
    extra = sorted(set(truth.index) - set(files))
    if missing or extra:
        raise ValueError(f"Holdout Set 1 label/image mismatch. Missing: {missing}; extra: {extra}")
    return truth.loc[files].map(label_map).to_numpy(dtype=np.int32)


def prediction_frame(folder, files, probabilities, actual=None):
    result = pd.DataFrame({"set": folder, "file": files,
                           "prob_kelly": np.round(probabilities, 4),
                           "predicted": [CLASSES[int(p >= 0.5)] for p in probabilities]})
    if actual is not None:
        result["actual"] = [CLASSES[i] for i in actual]
        result["correct"] = ((probabilities >= 0.5).astype(int) == actual)
    return result


def main():
    import json

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading Alex and Kelly training images...")
    X, y, names = load_labeled_data()
    frame = load_manual_features(FEATURES_PATH)
    manual = features_for_files(frame, names)

    print("Adding labeled Holdout Set 1 images to the training dataset...")
    h1_images, h1_files = load_folder(DATA_DIR / "HoldoutSet01", IMG_SIZE)
    h1_y = load_holdout1_truth(HOLDOUT_LABELS_PATH, h1_files)
    h1_manual = features_for_files(frame, h1_files)
    X = np.concatenate([X, h1_images])
    y = np.concatenate([y, h1_y])
    manual = np.concatenate([manual, h1_manual])
    names.extend(f"HoldoutSet01/{name}" for name in h1_files)

    print("Loading Holdout Set 2...")
    h2_images, h2_files = load_folder(DATA_DIR / "HoldoutSet02", IMG_SIZE)
    h2_manual = features_for_files(frame, h2_files)
    cols = subset_columns(SELECTED_FEATURES)
    (OUT_DIR / "selected_features.json").write_text(json.dumps(SELECTED_FEATURES, indent=2) + "\n")

    folds = stratified_kfold(y, N_FOLDS, SEED)
    oof_prob = np.zeros(len(y))
    h2_probabilities = []
    fold_rows = []
    for fold in range(N_FOLDS):
        val_mask = folds == fold
        print(f"\n===== Fold {fold + 1}/{N_FOLDS}: train {(~val_mask).sum()}, "
              f"validation {val_mask.sum()} =====")
        model, head_acc = train_one_fold(
            [X[~val_mask], manual[~val_mask][:, cols]], y[~val_mask],
            [X[val_mask], manual[val_mask][:, cols]], y[val_mask], fold, OUT_DIR)
        val_prob = model.predict([X[val_mask], manual[val_mask][:, cols]], verbose=0).ravel()
        oof_prob[val_mask] = val_prob
        val_acc = float(((val_prob >= 0.5).astype(int) == y[val_mask]).mean())
        fold_rows.append({"fold": fold + 1, "n_val": int(val_mask.sum()),
                          "head_only_acc": head_acc, "fine_tuned_acc": val_acc})
        h2_probabilities.append(model.predict([h2_images, h2_manual[:, cols]], verbose=0).ravel())
        print(f"  phase 2 validation accuracy: {val_acc:.3f}")

    summary = pd.DataFrame(fold_rows)
    summary.to_csv(OUT_DIR / "cv_summary.csv", index=False)
    pred = (oof_prob >= 0.5).astype(int)
    cm = confusion_matrix(y, pred)
    plot_confusion(cm, OUT_DIR / "confusion_matrix.png")
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
        OUT_DIR / "confusion_matrix.csv", index_label="actual")
    pd.DataFrame({"file": names, "actual": [CLASSES[t] for t in y],
                  "fold": folds + 1, "prob_kelly": np.round(oof_prob, 4),
                  "predicted": [CLASSES[p] for p in pred]}).to_csv(
                      OUT_DIR / "oof_predictions.csv", index=False)
    h2_probs = np.mean(h2_probabilities, axis=0)
    prediction_frame("HoldoutSet02", h2_files, h2_probs).to_csv(
        OUT_DIR / "holdout_predictions.csv", index=False)
    print("\n=== Five-fold cross-validation ===")
    print(summary.to_string(index=False))
    for col, label in [("head_only_acc", "Head only"), ("fine_tuned_acc", "Fine-tuned")]:
        print(f"{label} accuracy: {summary[col].mean():.3f} +/- {summary[col].std():.3f}")
    print(f"Pooled out-of-fold accuracy: {(pred == y).mean():.3f}")
    print(f"Majority baseline: {max(np.mean(y), 1 - np.mean(y)):.3f}")
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))
    for i, cls in enumerate(CLASSES):
        precision = cm[i, i] / max(cm[:, i].sum(), 1)
        recall = cm[i, i] / max(cm[i, :].sum(), 1)
        print(f"  {cls:<5} precision={precision:.3f} recall={recall:.3f}")
    print(f"Holdout Set 2 predictions and all results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
