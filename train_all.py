"""
============================================================================
 IntelliFish - Unified Training Script
============================================================================
 This script trains both Stage-1 (Healthy vs Diseased) and Stage-2
 (Disease Classification) models using Transfer Learning.

 It replaces the need to run the Jupyter notebooks manually.

 Usage:
     python train_all.py                  # Train both stages
     python train_all.py --stage 1        # Train only Stage-1
     python train_all.py --stage 2        # Train only Stage-2
     python train_all.py --epochs 30      # Custom epoch count
     python train_all.py --batch-size 16  # Custom batch size

 Output:
     models/stage1_best_model.h5          # Best Stage-1 model
     models/stage2_best_model.h5          # Best Stage-2 model
     models/model_metadata.json           # Model metadata & metrics
     results/stage1_confusion_matrix.png  # Stage-1 confusion matrix
     results/stage1_metrics_report.txt    # Stage-1 classification report
     results/stage2_confusion_matrix.png  # Stage-2 confusion matrix
     results/stage2_metrics_report.txt    # Stage-2 classification report
============================================================================
"""

import os
import sys
import json
import argparse
import warnings
import time
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, Input, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2, ResNet50, EfficientNetB0

from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, f1_score
)
from sklearn.utils.class_weight import compute_class_weight

# ============================================================================
# CONFIGURATION
# ============================================================================
# Resolve project root (directory where this script lives)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

IMG_SIZE = 224
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS_STAGE1 = 25
DEFAULT_EPOCHS_STAGE2 = 20  # per phase (Phase-1: warm-up, Phase-2: fine-tune)
LEARNING_RATE = 1e-4
EARLY_STOP_PATIENCE = 5

STAGE1_DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "stage1_dataset", "train")
STAGE2_DATA_DIR = os.path.join(PROJECT_ROOT, "dataset", "stage2_dataset", "train")
MODEL_SAVE_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

ARCHITECTURES = ['MobileNetV2', 'ResNet50', 'EfficientNetB0']

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)


# ============================================================================
# UTILITY HELPERS
# ============================================================================
def print_banner(text: str, char: str = "=", width: int = 70):
    """Print a formatted banner."""
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


def get_base_model(architecture_name: str, input_tensor=None):
    """Return a pretrained base model (no top) for the given architecture."""
    kwargs = dict(weights='imagenet', include_top=False)
    if input_tensor is not None:
        kwargs['input_tensor'] = input_tensor
    else:
        kwargs['input_shape'] = (IMG_SIZE, IMG_SIZE, 3)

    if architecture_name == 'MobileNetV2':
        return MobileNetV2(**kwargs)
    elif architecture_name == 'ResNet50':
        return ResNet50(**kwargs)
    elif architecture_name == 'EfficientNetB0':
        return EfficientNetB0(**kwargs)
    else:
        raise ValueError(f"Unknown architecture: {architecture_name}")


def elapsed(start: float) -> str:
    """Return a human-readable elapsed time string."""
    secs = int(time.time() - start)
    mins, secs = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs:
        return f"{hrs}h {mins}m {secs}s"
    return f"{mins}m {secs}s"


# ============================================================================
# STAGE-1: BINARY CLASSIFICATION (Healthy vs Diseased)
# ============================================================================
def build_stage1_model(architecture_name: str):
    """Build a Stage-1 model with frozen backbone."""
    base_model = get_base_model(architecture_name)
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=output,
                  name=f'Stage1_{architecture_name}')
    return model


def train_stage1(batch_size: int, epochs: int):
    """
    Train Stage-1 models across all architectures and pick the best one.

    Returns:
        tuple: (best_model, best_arch, best_metrics, class_indices)
    """
    print_banner("STAGE 1: BINARY CLASSIFICATION  (Healthy vs Diseased)")

    if not os.path.isdir(STAGE1_DATA_DIR):
        print(f"❌ ERROR: Stage-1 dataset not found at: {STAGE1_DATA_DIR}")
        print("   Please ensure your dataset is in dataset/stage1_dataset/train/")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Data generators
    # ------------------------------------------------------------------
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=20,
        zoom_range=0.2,
        horizontal_flip=True,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        fill_mode='nearest',
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        STAGE1_DATA_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode='binary',
        subset='training',
        shuffle=True,
    )

    val_gen = val_datagen.flow_from_directory(
        STAGE1_DATA_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode='binary',
        subset='validation',
        shuffle=False,
    )

    class_indices = train_gen.class_indices
    print(f"\n  Classes     : {list(class_indices.keys())}")
    print(f"  Train imgs  : {train_gen.samples}")
    print(f"  Val imgs    : {val_gen.samples}")

    # ------------------------------------------------------------------
    # Train each architecture and compare
    # ------------------------------------------------------------------
    results = {}

    for arch in ARCHITECTURES:
        print_banner(f"Training Stage-1 with {arch}", char="-")
        t0 = time.time()

        model = build_stage1_model(arch)
        model.compile(
            optimizer=Adam(learning_rate=LEARNING_RATE),
            loss='binary_crossentropy',
            metrics=['accuracy'],
        )

        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=EARLY_STOP_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=2,
                min_lr=1e-7,
                verbose=1,
            ),
        ]

        train_gen.reset()
        val_gen.reset()

        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1,
        )

        # Evaluate
        val_gen.reset()
        y_pred_prob = model.predict(val_gen, verbose=0)
        y_pred = (y_pred_prob > 0.5).astype(int).reshape(-1)
        y_true = val_gen.classes

        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average='weighted')

        results[arch] = {
            'model': model,
            'val_accuracy': val_acc,
            'f1_score': val_f1,
            'y_true': y_true,
            'y_pred': y_pred,
            'history': history.history,
        }

        print(f"\n  ✅ {arch} — Val Accuracy: {val_acc * 100:.2f}%  |  "
              f"F1: {val_f1:.4f}  |  Time: {elapsed(t0)}")

    # ------------------------------------------------------------------
    # Select best architecture
    # ------------------------------------------------------------------
    best_arch = max(results, key=lambda k: results[k]['val_accuracy'])
    best = results[best_arch]

    print_banner(f"🏆 STAGE-1 BEST MODEL: {best_arch}")
    print(f"   Validation Accuracy : {best['val_accuracy'] * 100:.2f}%")
    print(f"   Weighted F1-Score   : {best['f1_score']:.4f}")

    # ------------------------------------------------------------------
    # Save model
    # ------------------------------------------------------------------
    model_path = os.path.join(MODEL_SAVE_DIR, "stage1_best_model.h5")
    best['model'].save(model_path)
    print(f"\n  💾 Model saved → {model_path}")

    # ------------------------------------------------------------------
    # Evaluation artefacts
    # ------------------------------------------------------------------
    class_names = ["Diseased", "Healthy"]

    # Confusion matrix
    cm = confusion_matrix(best['y_true'], best['y_pred'])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={'size': 14}, ax=ax)
    ax.set_title(f'Stage-1 Confusion Matrix ({best_arch})\n'
                 f'Accuracy: {best["val_accuracy"] * 100:.2f}%',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    plt.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, "stage1_confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"  📊 Confusion matrix  → {cm_path}")

    # Classification report
    report = classification_report(best['y_true'], best['y_pred'],
                                   target_names=class_names)
    report_path = os.path.join(RESULTS_DIR, "stage1_metrics_report.txt")
    with open(report_path, 'w') as f:
        f.write(f"Stage-1 Classification Report ({best_arch})\n")
        f.write(f"{'=' * 50}\n\n")
        f.write(report)
    print(f"  📝 Metrics report    → {report_path}")
    print(f"\n{report}")

    return (best['model'], best_arch,
            {'val_accuracy': best['val_accuracy'],
             'f1_score': best['f1_score']},
            class_indices)


# ============================================================================
# STAGE-2: MULTI-CLASS DISEASE CLASSIFICATION
# ============================================================================
def build_stage2_model(architecture_name: str, num_classes: int,
                       freeze_base: bool = True):
    """Build an optimized Stage-2 model with an improved classification head."""
    input_tensor = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model = get_base_model(architecture_name, input_tensor=input_tensor)
    base_model.trainable = not freeze_base

    x = base_model.output
    x = GlobalAveragePooling2D(name='gap')(x)
    x = BatchNormalization(name='bn1')(x)
    x = Dense(256, activation='relu', name='fc1')(x)
    x = Dropout(0.4, name='dropout1')(x)
    x = Dense(128, activation='relu', name='fc2')(x)
    x = Dropout(0.3, name='dropout2')(x)
    output = Dense(num_classes, activation='softmax', name='output')(x)

    model = Model(inputs=base_model.input, outputs=output,
                  name=f'Stage2_{architecture_name}')
    return model, base_model


def train_stage2_two_phase(architecture_name: str, num_classes: int,
                           train_data, val_data, class_weight: dict,
                           phase1_epochs: int = 10, phase2_epochs: int = 15):
    """
    Two-phase training for Stage-2:
      Phase 1 (Warm-up)   — frozen backbone,  lr=1e-4
      Phase 2 (Fine-tune) — partially unfrozen, lr=1e-5
    """
    print_banner(f"TWO-PHASE TRAINING: {architecture_name}", char="-")

    # ── Phase 1: Warm-up ─────────────────────────────────────────────
    print("\n  ▸ Phase 1: Warm-up  (backbone FROZEN, lr=1e-4)")
    model, base_model = build_stage2_model(architecture_name, num_classes,
                                           freeze_base=True)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    phase1_cb = [
        EarlyStopping(monitor='val_loss', patience=5,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2,
                          min_lr=1e-7, verbose=1),
    ]

    train_data.reset()
    val_data.reset()
    h1 = model.fit(train_data, validation_data=val_data,
                   epochs=phase1_epochs, callbacks=phase1_cb,
                   class_weight=class_weight, verbose=1)

    p1_best_acc = max(h1.history['val_accuracy'])
    print(f"\n  ✅ Phase 1 best val accuracy: {p1_best_acc * 100:.2f}%")

    # ── Phase 2: Fine-tuning ─────────────────────────────────────────
    print("\n  ▸ Phase 2: Fine-tuning  (top layers UNFROZEN, lr=1e-5)")
    base_model.trainable = True
    total_layers = len(base_model.layers)

    if architecture_name == 'ResNet50':
        freeze_until = int(total_layers * 0.6)
    else:
        freeze_until = int(total_layers * 0.7)

    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False

    trainable = sum(1 for l in base_model.layers if l.trainable)
    print(f"    Unfrozen layers: {trainable}/{total_layers}")

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    phase2_cb = [
        EarlyStopping(monitor='val_loss', patience=5,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2,
                          min_lr=1e-8, verbose=1),
    ]

    train_data.reset()
    val_data.reset()
    h2 = model.fit(train_data, validation_data=val_data,
                   epochs=phase2_epochs, callbacks=phase2_cb,
                   class_weight=class_weight, verbose=1)

    p2_best_acc = max(h2.history['val_accuracy'])
    print(f"\n  ✅ Phase 2 best val accuracy: {p2_best_acc * 100:.2f}%")

    # Combine histories
    combined = {
        k: h1.history[k] + h2.history[k]
        for k in h1.history
    }

    return model, combined


def train_stage2(batch_size: int, epochs: int):
    """
    Train Stage-2 models across all architectures (two-phase) and pick best.

    Returns:
        tuple: (best_model, best_arch, best_metrics, class_indices)
    """
    print_banner("STAGE 2: MULTI-CLASS DISEASE CLASSIFICATION")

    if not os.path.isdir(STAGE2_DATA_DIR):
        print(f"❌ ERROR: Stage-2 dataset not found at: {STAGE2_DATA_DIR}")
        print("   Please ensure your dataset is in dataset/stage2_dataset/train/")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Data generators  (enhanced augmentation for disease patterns)
    # ------------------------------------------------------------------
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=40,
        zoom_range=0.25,
        horizontal_flip=True,
        vertical_flip=False,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        brightness_range=[0.8, 1.2],
        channel_shift_range=20,
        fill_mode='nearest',
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        STAGE2_DATA_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True,
    )

    val_gen = val_datagen.flow_from_directory(
        STAGE2_DATA_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
    )

    class_indices = train_gen.class_indices
    class_names = list(class_indices.keys())
    num_classes = len(class_names)

    print(f"\n  Classes     : {class_names}")
    print(f"  Train imgs  : {train_gen.samples}")
    print(f"  Val imgs    : {val_gen.samples}")

    # Compute class weights for imbalanced data
    train_labels = train_gen.classes
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_labels),
        y=train_labels,
    )
    class_weight_dict = dict(enumerate(class_weights))
    print(f"  Class weights: {class_weight_dict}")

    # ------------------------------------------------------------------
    # Train each architecture with two-phase strategy
    # ------------------------------------------------------------------
    phase1_ep = min(10, epochs)
    phase2_ep = min(15, epochs)

    results = {}

    for arch in ARCHITECTURES:
        t0 = time.time()

        model, history = train_stage2_two_phase(
            architecture_name=arch,
            num_classes=num_classes,
            train_data=train_gen,
            val_data=val_gen,
            class_weight=class_weight_dict,
            phase1_epochs=phase1_ep,
            phase2_epochs=phase2_ep,
        )

        # Evaluate
        val_gen.reset()
        y_pred_prob = model.predict(val_gen, verbose=0)
        y_pred = np.argmax(y_pred_prob, axis=1)
        y_true = val_gen.classes

        val_acc = accuracy_score(y_true, y_pred)
        val_f1 = f1_score(y_true, y_pred, average='weighted')

        results[arch] = {
            'model': model,
            'val_accuracy': val_acc,
            'f1_score': val_f1,
            'y_true': y_true,
            'y_pred': y_pred,
            'history': history,
        }

        print(f"\n  ✅ {arch} — Val Accuracy: {val_acc * 100:.2f}%  |  "
              f"F1: {val_f1:.4f}  |  Time: {elapsed(t0)}")

    # ------------------------------------------------------------------
    # Select best architecture
    # ------------------------------------------------------------------
    best_arch = max(results, key=lambda k: results[k]['val_accuracy'])
    best = results[best_arch]

    print_banner(f"🏆 STAGE-2 BEST MODEL: {best_arch}")
    print(f"   Validation Accuracy : {best['val_accuracy'] * 100:.2f}%")
    print(f"   Weighted F1-Score   : {best['f1_score']:.4f}")

    # ------------------------------------------------------------------
    # Save model
    # ------------------------------------------------------------------
    model_path = os.path.join(MODEL_SAVE_DIR, "stage2_best_model.h5")
    best['model'].save(model_path)
    print(f"\n  💾 Model saved → {model_path}")

    # ------------------------------------------------------------------
    # Evaluation artefacts
    # ------------------------------------------------------------------
    class_names_display = [c.capitalize() for c in class_names]

    # Confusion matrix
    cm = confusion_matrix(best['y_true'], best['y_pred'])
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names_display,
                yticklabels=class_names_display,
                annot_kws={'size': 14}, ax=ax)
    ax.set_title(f'Stage-2 Confusion Matrix ({best_arch})\n'
                 f'Accuracy: {best["val_accuracy"] * 100:.2f}%',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    plt.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, "stage2_confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"  📊 Confusion matrix  → {cm_path}")

    # Classification report
    report = classification_report(best['y_true'], best['y_pred'],
                                   target_names=class_names_display)
    report_path = os.path.join(RESULTS_DIR, "stage2_metrics_report.txt")
    with open(report_path, 'w') as f:
        f.write(f"Stage-2 Classification Report ({best_arch})\n")
        f.write(f"{'=' * 50}\n\n")
        f.write(report)
    print(f"  📝 Metrics report    → {report_path}")
    print(f"\n{report}")

    return (best['model'], best_arch,
            {'val_accuracy': best['val_accuracy'],
             'f1_score': best['f1_score']},
            class_indices)


# ============================================================================
# MODEL METADATA
# ============================================================================
def save_metadata(stage1_info: dict | None, stage2_info: dict | None):
    """Save combined model metadata to JSON."""
    metadata = {}

    if stage1_info:
        arch, metrics, class_indices = stage1_info
        metadata['stage1'] = {
            'best_architecture': arch,
            'model_path': 'stage1_best_model.h5',
            'classes': list(class_indices.keys()),
            'class_indices': class_indices,
            'input_size': IMG_SIZE,
            'validation_accuracy': metrics['val_accuracy'],
            'f1_score': metrics['f1_score'],
        }

    if stage2_info:
        arch, metrics, class_indices = stage2_info
        metadata['stage2'] = {
            'best_architecture': arch,
            'model_path': 'stage2_best_model.h5',
            'classes': list(class_indices.keys()),
            'class_indices': class_indices,
            'input_size': IMG_SIZE,
            'validation_accuracy': metrics['val_accuracy'],
            'f1_score': metrics['f1_score'],
        }

    metadata['trained_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    meta_path = os.path.join(MODEL_SAVE_DIR, "model_metadata.json")
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    print(f"\n  📄 Metadata saved → {meta_path}")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="IntelliFish — Train all models from the command line.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_all.py                  Train both stages
  python train_all.py --stage 1        Train only Stage-1
  python train_all.py --stage 2        Train only Stage-2
  python train_all.py --epochs 30      Custom max epochs per phase
  python train_all.py --batch-size 16  Smaller batch size (lower VRAM)
        """,
    )
    parser.add_argument('--stage', type=int, choices=[1, 2], default=None,
                        help='Train only the specified stage (1 or 2). '
                             'Default: train both.')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Max epochs per training phase '
                             f'(default: {DEFAULT_EPOCHS_STAGE1} for Stage-1, '
                             f'{DEFAULT_EPOCHS_STAGE2} for Stage-2).')
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE,
                        help=f'Batch size (default: {DEFAULT_BATCH_SIZE}).')

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Environment info
    # ------------------------------------------------------------------
    print_banner("🐟  INTELLIFISH — UNIFIED TRAINING PIPELINE  🐟")
    print(f"  TensorFlow : {tf.__version__}")
    gpus = tf.config.list_physical_devices('GPU')
    print(f"  GPU(s)     : {gpus if gpus else 'None (CPU training)'}")
    print(f"  Project    : {PROJECT_ROOT}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  Stage(s)   : {'Both' if args.stage is None else args.stage}")

    # Ensure output dirs exist
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_stage1_flag = args.stage is None or args.stage == 1
    train_stage2_flag = args.stage is None or args.stage == 2

    overall_start = time.time()
    stage1_info = None
    stage2_info = None

    # ── Stage 1 ──────────────────────────────────────────────────────
    if train_stage1_flag:
        s1_epochs = args.epochs if args.epochs else DEFAULT_EPOCHS_STAGE1
        _, s1_arch, s1_metrics, s1_classes = train_stage1(args.batch_size,
                                                          s1_epochs)
        stage1_info = (s1_arch, s1_metrics, s1_classes)

    # ── Stage 2 ──────────────────────────────────────────────────────
    if train_stage2_flag:
        s2_epochs = args.epochs if args.epochs else DEFAULT_EPOCHS_STAGE2
        _, s2_arch, s2_metrics, s2_classes = train_stage2(args.batch_size,
                                                          s2_epochs)
        stage2_info = (s2_arch, s2_metrics, s2_classes)

    # ── Save metadata ─────────────────────────────────────────────────
    save_metadata(stage1_info, stage2_info)

    # ── Final summary ─────────────────────────────────────────────────
    print_banner("🐟  TRAINING COMPLETE  🐟")
    if stage1_info:
        a, m, _ = stage1_info
        print(f"  Stage-1 : {a}  —  Accuracy {m['val_accuracy'] * 100:.2f}%"
              f"  |  F1 {m['f1_score']:.4f}")
    if stage2_info:
        a, m, _ = stage2_info
        print(f"  Stage-2 : {a}  —  Accuracy {m['val_accuracy'] * 100:.2f}%"
              f"  |  F1 {m['f1_score']:.4f}")
    print(f"\n  Total time: {elapsed(overall_start)}")
    print(f"\n  Models saved to  : {MODEL_SAVE_DIR}/")
    print(f"  Results saved to : {RESULTS_DIR}/")
    print()


if __name__ == '__main__':
    main()
