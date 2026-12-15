"""Random manual-feature subsets with MobileNetV2 and Holdout Set 1 validation.

Run from the project root (with cnn.py and Data/ in that directory):
    python cnn_pretrained_random_manual_subsets.py

Outputs are written to results/pretrained_random_manual_subsets_holdout_validation/.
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
OUT_DIR = Path("results/pretrained_random_manual_subsets_holdout_validation")
HOLDOUT_LABELS_PATH = Path("Project04-TestSet01-TeamChernowitz.xlsx")
N_SUBSETS = 10              # One model per subset.
MIN_FEATURES = 4            # Counts original features, not one-hot columns.
MAX_FEATURES = 12
SUBSET_SEED = 42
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


def train_one_subset(X_train, y_train, X_val, y_val, subset_dir: Path):
    """Train on labeled photos; validate and early-stop on Holdout Set 1."""
    keras.backend.clear_session()            # free the previous subset model
    keras.utils.set_random_seed(SEED)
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
    plot_history(merge_histories(h1, h2), subset_dir / "training_curves.png")
    return model, head_acc


# ----------------------------------------------------------------------------
# Random subsets and true holdout labels
# ----------------------------------------------------------------------------
def random_subsets():
    """Select unique subsets of original features, keeping person_scale whole."""
    names = BINARY_FEATURES + ["person_scale"]
    if not (1 <= MIN_FEATURES <= MAX_FEATURES <= len(names)):
        raise ValueError("Check MIN_FEATURES and MAX_FEATURES against the feature count")
    import math
    possible = sum(math.comb(len(names), k) for k in range(MIN_FEATURES, MAX_FEATURES + 1))
    if not (1 <= N_SUBSETS <= possible):
        raise ValueError(f"N_SUBSETS must be between 1 and {possible}")
    rng = np.random.default_rng(SUBSET_SEED)
    chosen, seen = [], set()
    while len(chosen) < N_SUBSETS:
        size = int(rng.integers(MIN_FEATURES, MAX_FEATURES + 1))
        indices = tuple(sorted(rng.choice(len(names), size=size, replace=False).tolist()))
        if indices not in seen:
            seen.add(indices)
            chosen.append([names[i] for i in indices])
    return chosen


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
    import shutil

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y, names = load_labeled_data()
    frame = load_manual_features(FEATURES_PATH)
    manual = features_for_files(frame, names)
    holdout = {folder: load_folder(DATA_DIR / folder, IMG_SIZE) for folder in HOLDOUT_DIRS}
    for folder in ("HoldoutSet01", "HoldoutSet02"):
        if folder not in holdout:
            raise ValueError(f"Required holdout folder missing from HOLDOUT_DIRS: {folder}")
    holdout_manual = {folder: features_for_files(frame, files)
                      for folder, (_, files) in holdout.items()}
    h1_images, h1_files = holdout["HoldoutSet01"]
    h1_y = load_holdout1_truth(HOLDOUT_LABELS_PATH, h1_files)
    subsets = random_subsets()
    print(f"Training {len(subsets)} models on {len(y)} labeled photos; "
          f"validating on {len(h1_y)} Holdout Set 1 photos")
    rows = []

    for trial, features in enumerate(subsets, 1):
        subset_dir = OUT_DIR / f"subset_{trial:02d}"
        subset_dir.mkdir(parents=True, exist_ok=True)
        (subset_dir / "selected_features.json").write_text(json.dumps(features, indent=2) + "\n")
        cols = subset_columns(features)
        print(f"\n=== Subset {trial}/{len(subsets)}: {features} ===")
        model, head_acc = train_one_subset(
            [X, manual[:, cols]], y,
            [h1_images, holdout_manual["HoldoutSet01"][:, cols]], h1_y, subset_dir)

        predictions = []
        for folder, (images, files) in holdout.items():
            probs = model.predict([images, holdout_manual[folder][:, cols]], verbose=0).ravel()
            truth = h1_y if folder == "HoldoutSet01" else None
            predictions.append(prediction_frame(folder, files, probs, truth))
            if truth is not None:
                predicted = (probs >= 0.5).astype(int)
                cm = confusion_matrix(truth, predicted)
                plot_confusion(cm, subset_dir / "confusion_matrix.png")
                pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
                    subset_dir / "confusion_matrix.csv", index_label="actual")
                h1_acc = float((predicted == truth).mean())
                safe = np.clip(probs, 1e-7, 1 - 1e-7)
                h1_loss = float(-np.mean(truth * np.log(safe) + (1 - truth) * np.log(1 - safe)))
        pd.concat(predictions, ignore_index=True).to_csv(subset_dir / "holdout_predictions.csv", index=False)
        rows.append({"subset": f"subset_{trial:02d}", "num_features": len(features),
                     "features": ", ".join(features), "head_only_holdout1_accuracy": float(head_acc),
                     "holdout1_correct": int(round(h1_acc * len(h1_y))),
                     "holdout1_accuracy": h1_acc, "holdout1_log_loss": h1_loss})
        pd.DataFrame(rows).to_csv(OUT_DIR / "subset_summary.csv", index=False)
        print(f"Holdout Set 1 accuracy: {h1_acc:.3f}")

    summary = pd.DataFrame(rows).sort_values(
        ["holdout1_accuracy", "holdout1_log_loss", "subset"], ascending=[False, True, True])
    summary.to_csv(OUT_DIR / "subset_summary.csv", index=False)
    best = summary.iloc[0]["subset"]
    (OUT_DIR / "best_subset.txt").write_text(
        f"{best}\nSelected by Holdout Set 1 accuracy, ties broken by log loss.\n")
    shutil.copyfile(OUT_DIR / best / "holdout_predictions.csv", OUT_DIR / "holdout_predictions.csv")
    print(f"\nBest subset: {best} (Holdout Set 1 accuracy {summary.iloc[0]['holdout1_accuracy']:.3f})")
    print(f"Predictions for both holdout sets: {OUT_DIR / 'holdout_predictions.csv'}")
    print("Holdout Set 1 guides early stopping and selection; its score is not a final test.")


if __name__ == "__main__":
    main()
