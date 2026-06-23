# ============================================================================
# OPTIMIZED STAGE-2 PIPELINE FOR INTELLIFISH
# ============================================================================
# This file contains the optimized Stage-2 code.
# Can be run standalone OR copied into the notebook cells.
# ============================================================================

# ============================================================================
# REQUIRED IMPORTS
# ============================================================================
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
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

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print(f"TensorFlow Version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")

# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4
EARLY_STOP_PATIENCE = 5

# Dataset Paths (relative to notebook location)
STAGE2_DATA_DIR = "../dataset/stage2_dataset/train"

# Model Save Directory
MODEL_SAVE_DIR = "../models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

print("Configuration loaded successfully!")


# =============================================================================
# CELL 1: ENHANCED IMPORTS (Add to existing imports cell)
# =============================================================================
"""
Add these imports to the existing imports cell:
"""
from tensorflow.keras.layers import BatchNormalization
from sklearn.utils.class_weight import compute_class_weight


# =============================================================================
# CELL 2: STAGE-2 ENHANCED DATA AUGMENTATION
# =============================================================================
"""
Replace the stage2_train_data creation with this enhanced version.
Place this AFTER the existing Stage-1 data loading cell (keep Stage-1 unchanged).
"""
# ============================================================================
# STAGE 2: ENHANCED DATA AUGMENTATION FOR DISEASE CLASSIFICATION
# ============================================================================
print("\n" + "="*70)
print("STAGE 2: ENHANCED DATA LOADING WITH DISEASE-FOCUSED AUGMENTATION")
print("="*70)

# Enhanced augmentation specifically for disease classification
# - Strong augmentation to improve generalization
# - Disease patterns need to be visible from various angles and conditions

stage2_train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    # Geometric transformations
    rotation_range=40,               # More aggressive rotation for disease patterns
    zoom_range=0.25,                 # Moderate zoom to capture disease details
    horizontal_flip=True,            # Horizontal flip is safe for fish
    vertical_flip=False,             # Avoid vertical flip (unnatural orientation)
    width_shift_range=0.15,          # Moderate horizontal shift
    height_shift_range=0.15,         # Moderate vertical shift
    shear_range=0.15,                # Shear transformation
    # Color/brightness transformations
    brightness_range=[0.8, 1.2],     # Brightness variation for different lighting
    channel_shift_range=20,          # Subtle color shifts
    fill_mode='nearest'              # Fill mode for augmented pixels
)

# Validation: only rescaling (no augmentation)
stage2_val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Load Stage 2 training data
stage2_train_data = stage2_train_datagen.flow_from_directory(
    STAGE2_DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

# Load Stage 2 validation data
stage2_val_data = stage2_val_datagen.flow_from_directory(
    STAGE2_DATA_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Get class information
stage2_classes = list(stage2_train_data.class_indices.keys())
NUM_DISEASE_CLASSES = len(stage2_classes)

print(f"\nStage 2 Classes: {stage2_classes}")
print(f"Class Mapping: {stage2_train_data.class_indices}")
print(f"Training Samples: {stage2_train_data.samples}")
print(f"Validation Samples: {stage2_val_data.samples}")

# ============================================================================
# COMPUTE CLASS WEIGHTS FOR IMBALANCED DATASET
# ============================================================================
print("\n" + "-"*50)
print("Computing class weights for imbalanced data handling...")

# Get training labels
stage2_train_labels = stage2_train_data.classes

# Compute class weights
stage2_class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(stage2_train_labels),
    y=stage2_train_labels
)

stage2_class_weight_dict = dict(enumerate(stage2_class_weights))

print(f"Class weights: {stage2_class_weight_dict}")
print("-"*50)


# =============================================================================
# CELL 3: STAGE-2 OPTIMIZED MODEL BUILDER
# =============================================================================
"""
This is a new cell for Stage-2 specific model building.
Add this after the generic model builder function.
"""
# ============================================================================
# SECTION: STAGE-2 OPTIMIZED MODEL BUILDER WITH IMPROVED CLASSIFICATION HEAD
# ============================================================================
def build_stage2_model(architecture_name='EfficientNetB0', num_classes=4, freeze_base=True):
    """
    Build an optimized Stage-2 model with improved classification head.
    
    Architecture:
    - Pretrained backbone (EfficientNetB0 by default)
    - GlobalAveragePooling2D
    - BatchNormalization
    - Dense(256, ReLU) → Dropout(0.4)
    - Dense(128, ReLU) → Dropout(0.3)
    - Softmax output
    
    Args:
        architecture_name: 'MobileNetV2', 'ResNet50', or 'EfficientNetB0'
        num_classes: Number of disease classes
        freeze_base: Whether to freeze the backbone layers
        
    Returns:
        Keras Model (NOT compiled - will be compiled in training phases)
    """
    # Input layer
    input_tensor = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    
    # Select pretrained base model
    if architecture_name == 'EfficientNetB0':
        base_model = EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_tensor=input_tensor
        )
    elif architecture_name == 'MobileNetV2':
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_tensor=input_tensor
        )
    elif architecture_name == 'ResNet50':
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_tensor=input_tensor
        )
    else:
        raise ValueError(f"Unknown architecture: {architecture_name}")
    
    # Control backbone freezing
    base_model.trainable = not freeze_base
    
    # Build improved classification head
    x = base_model.output
    x = GlobalAveragePooling2D(name='gap')(x)
    x = BatchNormalization(name='bn1')(x)
    x = Dense(256, activation='relu', name='fc1')(x)
    x = Dropout(0.4, name='dropout1')(x)
    x = Dense(128, activation='relu', name='fc2')(x)
    x = Dropout(0.3, name='dropout2')(x)
    output = Dense(num_classes, activation='softmax', name='output')(x)
    
    # Build model
    model = Model(inputs=base_model.input, outputs=output, name=f'Stage2_{architecture_name}')
    
    return model, base_model

print("Stage-2 optimized model builder defined!")


# =============================================================================
# CELL 4: STAGE-2 TWO-PHASE TRAINING FUNCTION
# =============================================================================
"""
New cell for the two-phase training strategy.
"""
# ============================================================================
# STAGE-2: TWO-PHASE TRAINING FUNCTION
# ============================================================================
def train_stage2_two_phase(architecture_name='EfficientNetB0', num_classes=4,
                           train_data=None, val_data=None, class_weight=None):
    """
    Train Stage-2 model using two-phase training strategy.
    
    Phase 1 (Warm-up):
        - Freeze backbone, train only classification head
        - Higher learning rate (1e-4)
        - 10 epochs max
    
    Phase 2 (Fine-tuning):
        - Unfreeze top layers of backbone
        - Very low learning rate (1e-5)
        - 15 epochs max
    
    Args:
        architecture_name: Backbone architecture
        num_classes: Number of classes
        train_data: Training data generator
        val_data: Validation data generator
        class_weight: Class weights dictionary
        
    Returns:
        tuple: (trained_model, combined_history, best_epoch_info)
    """
    print("\n" + "="*70)
    print(f"STAGE 2 TWO-PHASE TRAINING: {architecture_name}")
    print("="*70)
    
    # ========================================================================
    # PHASE 1: WARM-UP (Train only classification head)
    # ========================================================================
    print("\n" + "-"*50)
    print("PHASE 1: WARM-UP TRAINING")
    print("-"*50)
    print("  • Backbone: FROZEN")
    print("  • Training: Classification head only")
    print("  • Learning rate: 1e-4")
    print("-"*50)
    
    # Build model with frozen backbone
    model, base_model = build_stage2_model(
        architecture_name=architecture_name,
        num_classes=num_classes,
        freeze_base=True
    )
    
    # Compile for Phase 1
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )
    
    # Print model summary (first architecture only)
    if architecture_name == 'EfficientNetB0':
        print("\nModel Architecture Summary:")
        model.summary()
    
    # Phase 1 callbacks
    phase1_callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Reset generators
    train_data.reset()
    val_data.reset()
    
    # Phase 1 training
    print("\nStarting Phase 1 training...")
    phase1_history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=10,
        callbacks=phase1_callbacks,
        class_weight=class_weight,
        verbose=1
    )
    
    # Get Phase 1 best validation accuracy
    phase1_val_acc = phase1_history.history['val_accuracy']
    phase1_best_epoch = np.argmax(phase1_val_acc) + 1
    phase1_best_val_acc = max(phase1_val_acc)
    
    print(f"\n✅ Phase 1 Complete!")
    print(f"   Best Epoch: {phase1_best_epoch}")
    print(f"   Best Val Accuracy: {phase1_best_val_acc*100:.2f}%")
    
    # ========================================================================
    # PHASE 2: FINE-TUNING (Partially unfreeze backbone)
    # ========================================================================
    print("\n" + "-"*50)
    print("PHASE 2: FINE-TUNING")
    print("-"*50)
    print("  • Backbone: PARTIALLY UNFROZEN (top layers)")
    print("  • Training: Full model with low LR")
    print("  • Learning rate: 1e-5")
    print("-"*50)
    
    # Unfreeze the backbone
    base_model.trainable = True
    
    # Determine how many layers to unfreeze based on architecture
    total_layers = len(base_model.layers)
    
    if architecture_name == 'EfficientNetB0':
        # Unfreeze top 30% of layers
        freeze_until = int(total_layers * 0.7)
    elif architecture_name == 'ResNet50':
        # Unfreeze top 40% of layers
        freeze_until = int(total_layers * 0.6)
    else:  # MobileNetV2
        # Unfreeze top 30% of layers
        freeze_until = int(total_layers * 0.7)
    
    # Freeze layers up to freeze_until
    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False
    
    trainable_count = sum([1 for layer in base_model.layers if layer.trainable])
    print(f"   Unfrozen layers: {trainable_count}/{total_layers}")
    
    # Recompile with lower learning rate for fine-tuning
    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )
    
    # Phase 2 callbacks
    phase2_callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-8,
            verbose=1
        )
    ]
    
    # Reset generators
    train_data.reset()
    val_data.reset()
    
    # Phase 2 training
    print("\nStarting Phase 2 fine-tuning...")
    phase2_history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=15,
        callbacks=phase2_callbacks,
        class_weight=class_weight,
        verbose=1
    )
    
    # Get Phase 2 best validation accuracy
    phase2_val_acc = phase2_history.history['val_accuracy']
    phase2_best_epoch = np.argmax(phase2_val_acc) + 1
    phase2_best_val_acc = max(phase2_val_acc)
    
    print(f"\n✅ Phase 2 Complete!")
    print(f"   Best Epoch: {phase2_best_epoch}")
    print(f"   Best Val Accuracy: {phase2_best_val_acc*100:.2f}%")
    
    # ========================================================================
    # COMBINE HISTORIES AND DETERMINE BEST EPOCH
    # ========================================================================
    # Combine histories
    combined_history = {
        'accuracy': phase1_history.history['accuracy'] + phase2_history.history['accuracy'],
        'val_accuracy': phase1_history.history['val_accuracy'] + phase2_history.history['val_accuracy'],
        'loss': phase1_history.history['loss'] + phase2_history.history['loss'],
        'val_loss': phase1_history.history['val_loss'] + phase2_history.history['val_loss'],
        'precision': phase1_history.history['precision'] + phase2_history.history['precision'],
        'val_precision': phase1_history.history['val_precision'] + phase2_history.history['val_precision'],
        'recall': phase1_history.history['recall'] + phase2_history.history['recall'],
        'val_recall': phase1_history.history['val_recall'] + phase2_history.history['val_recall'],
    }
    
    # Determine overall best epoch
    all_val_acc = combined_history['val_accuracy']
    overall_best_epoch = np.argmax(all_val_acc) + 1
    overall_best_val_acc = max(all_val_acc)
    phase1_epochs = len(phase1_history.history['accuracy'])
    
    best_epoch_info = {
        'phase1_best_epoch': phase1_best_epoch,
        'phase1_best_val_acc': phase1_best_val_acc,
        'phase2_best_epoch': phase2_best_epoch,
        'phase2_best_val_acc': phase2_best_val_acc,
        'overall_best_epoch': overall_best_epoch,
        'overall_best_val_acc': overall_best_val_acc,
        'phase1_epochs': phase1_epochs,
        'total_epochs': len(all_val_acc)
    }
    
    # Print summary
    print("\n" + "="*50)
    print("📊 TRAINING SUMMARY")
    print("="*50)
    print(f"   Phase 1 epochs: {phase1_epochs}")
    print(f"   Phase 2 epochs: {len(phase2_history.history['accuracy'])}")
    print(f"   Total epochs: {best_epoch_info['total_epochs']}")
    print(f"\n   🏆 OVERALL BEST EPOCH: {overall_best_epoch}")
    print(f"   🏆 BEST VALIDATION ACCURACY: {overall_best_val_acc*100:.2f}%")
    print("="*50)
    
    return model, combined_history, best_epoch_info

print("Two-phase training function defined!")


# =============================================================================
# CELL 5: EXECUTE STAGE-2 TRAINING
# =============================================================================
"""
This cell executes the Stage-2 training.
Replace the existing Stage-2 training loop with this.
"""
# ============================================================================
# EXECUTE STAGE-2 TWO-PHASE TRAINING
# ============================================================================
print("\n" + "="*70)
print("STAGE 2: MULTI-CLASS DISEASE CLASSIFICATION")
print("="*70)
print("Using EfficientNetB0 with Two-Phase Training Strategy")
print("="*70)

# Train Stage-2 model with two-phase training
stage2_model, stage2_history, stage2_best_epoch_info = train_stage2_two_phase(
    architecture_name='EfficientNetB0',  # Preferred backbone for Stage-2
    num_classes=NUM_DISEASE_CLASSES,
    train_data=stage2_train_data,
    val_data=stage2_val_data,
    class_weight=stage2_class_weight_dict
)

# Store results for evaluation (compatible with existing code)
stage2_results = {}
stage2_models = {}

# Reset validation generator for evaluation
stage2_val_data.reset()

# Get predictions
stage2_predictions = stage2_model.predict(stage2_val_data, verbose=0)
stage2_true_labels = stage2_val_data.classes
stage2_pred_labels = np.argmax(stage2_predictions, axis=1)

# Calculate metrics
stage2_val_accuracy = accuracy_score(stage2_true_labels, stage2_pred_labels)
stage2_f1 = f1_score(stage2_true_labels, stage2_pred_labels, average='weighted')

# Store in results dict
stage2_results['EfficientNetB0'] = {
    'architecture': 'EfficientNetB0',
    'val_accuracy': stage2_val_accuracy,
    'f1_score': stage2_f1,
    'true_labels': stage2_true_labels,
    'pred_labels': stage2_pred_labels,
    'history': stage2_history,
    'best_epoch_info': stage2_best_epoch_info
}
stage2_models['EfficientNetB0'] = stage2_model

print("\n" + "="*70)
print("STAGE 2 TRAINING COMPLETE!")
print("="*70)


# =============================================================================
# CELL 6: STAGE-2 ENHANCED EVALUATION & VISUALIZATION
# =============================================================================
"""
New evaluation and visualization cell for Stage-2.
Replace the existing Stage-2 evaluation cell with this.
"""
# ============================================================================
# STAGE-2 COMPREHENSIVE EVALUATION & VISUALIZATION
# ============================================================================
print("\n" + "="*70)
print("STAGE 2 EVALUATION RESULTS")
print("="*70)

def plot_stage2_training_history(history, best_epoch_info, class_names):
    """
    Plot training history with best epoch highlighted.
    
    Args:
        history: Training history dictionary
        best_epoch_info: Dictionary with best epoch information
        class_names: List of class names
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    epochs = range(1, len(history['accuracy']) + 1)
    phase1_end = best_epoch_info['phase1_epochs']
    best_epoch = best_epoch_info['overall_best_epoch']
    
    # Plot 1: Accuracy
    ax1 = axes[0, 0]
    ax1.plot(epochs, history['accuracy'], 'b-', label='Train Accuracy', marker='o', markersize=4)
    ax1.plot(epochs, history['val_accuracy'], 'r-', label='Val Accuracy', marker='s', markersize=4)
    ax1.axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7, label=f'Phase 1→2 (Epoch {phase1_end})')
    ax1.axvline(x=best_epoch, color='green', linestyle=':', linewidth=2, label=f'Best Epoch ({best_epoch})')
    ax1.scatter([best_epoch], [history['val_accuracy'][best_epoch-1]], color='green', s=150, zorder=5, marker='★')
    ax1.set_title('Training & Validation Accuracy', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Loss
    ax2 = axes[0, 1]
    ax2.plot(epochs, history['loss'], 'b-', label='Train Loss', marker='o', markersize=4)
    ax2.plot(epochs, history['val_loss'], 'r-', label='Val Loss', marker='s', markersize=4)
    ax2.axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7, label=f'Phase 1→2')
    ax2.axvline(x=best_epoch, color='green', linestyle=':', linewidth=2, label=f'Best Epoch')
    ax2.set_title('Training & Validation Loss', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Precision
    ax3 = axes[1, 0]
    ax3.plot(epochs, history['precision'], 'b-', label='Train Precision', marker='o', markersize=4)
    ax3.plot(epochs, history['val_precision'], 'r-', label='Val Precision', marker='s', markersize=4)
    ax3.axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7)
    ax3.axvline(x=best_epoch, color='green', linestyle=':', linewidth=2)
    ax3.set_title('Training & Validation Precision', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Precision')
    ax3.legend(loc='lower right')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Recall
    ax4 = axes[1, 1]
    ax4.plot(epochs, history['recall'], 'b-', label='Train Recall', marker='o', markersize=4)
    ax4.plot(epochs, history['val_recall'], 'r-', label='Val Recall', marker='s', markersize=4)
    ax4.axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7)
    ax4.axvline(x=best_epoch, color='green', linestyle=':', linewidth=2)
    ax4.set_title('Training & Validation Recall', fontsize=12, fontweight='bold')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Recall')
    ax4.legend(loc='lower right')
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle('Stage 2 (EfficientNetB0) - Two-Phase Training History', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    # Print best epoch information
    print("\n" + "="*50)
    print("🏆 BEST EPOCH DETECTION RESULTS")
    print("="*50)
    print(f"   Phase 1 Best: Epoch {best_epoch_info['phase1_best_epoch']} "
          f"(Val Acc: {best_epoch_info['phase1_best_val_acc']*100:.2f}%)")
    print(f"   Phase 2 Best: Epoch {best_epoch_info['phase2_best_epoch'] + best_epoch_info['phase1_epochs']} "
          f"(Val Acc: {best_epoch_info['phase2_best_val_acc']*100:.2f}%)")
    print(f"\n   🎯 OVERALL BEST EPOCH: {best_epoch_info['overall_best_epoch']}")
    print(f"   🎯 BEST VALIDATION ACCURACY: {best_epoch_info['overall_best_val_acc']*100:.2f}%")
    print("="*50)


def plot_stage2_confusion_matrix(true_labels, pred_labels, class_names):
    """
    Plot detailed confusion matrix for Stage-2.
    """
    cm = confusion_matrix(true_labels, pred_labels)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'size': 14}
    )
    plt.title('Stage 2 - EfficientNetB0 Confusion Matrix\n'
              f'(Accuracy: {stage2_val_accuracy*100:.2f}%)', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.show()


def print_stage2_classification_report(true_labels, pred_labels, class_names, val_accuracy, f1):
    """
    Print comprehensive classification report for Stage-2.
    """
    print("\n" + "="*70)
    print("STAGE 2 - CLASSIFICATION REPORT")
    print("="*70)
    print(f"\nArchitecture: EfficientNetB0 (Two-Phase Training)")
    print(f"Overall Accuracy: {val_accuracy*100:.2f}%")
    print(f"Weighted F1-Score: {f1:.4f}")
    print("\n" + "-"*70)
    print(classification_report(true_labels, pred_labels, target_names=class_names))
    print("-"*70)


# Execute evaluation
# Plot training history with best epoch highlighted
plot_stage2_training_history(
    stage2_history, 
    stage2_best_epoch_info, 
    stage2_classes
)

# Plot confusion matrix
plot_stage2_confusion_matrix(
    stage2_true_labels, 
    stage2_pred_labels, 
    stage2_classes
)

# Print classification report
print_stage2_classification_report(
    stage2_true_labels, 
    stage2_pred_labels, 
    stage2_classes,
    stage2_val_accuracy,
    stage2_f1
)


# =============================================================================
# CELL 7: STAGE-2 BEST MODEL SELECTION (Updated)
# =============================================================================
"""
Update the best model selection to use the new Stage-2 results.
"""
# ============================================================================
# UPDATE BEST MODEL SELECTION FOR STAGE-2
# ============================================================================
# For Stage-2, we're using EfficientNetB0 with two-phase training
best_stage2_arch = 'EfficientNetB0'
best_stage2_metrics = stage2_results['EfficientNetB0']

print("\n" + "="*70)
print("🏆 STAGE-2 BEST MODEL RESULTS 🏆")
print("="*70)
print(f"\n✅ Best Stage-2 Model: {best_stage2_arch}")
print(f"   Training Strategy: Two-Phase (Warm-up + Fine-tuning)")
print(f"   Validation Accuracy: {best_stage2_metrics['val_accuracy']*100:.2f}%")
print(f"   Weighted F1-Score: {best_stage2_metrics['f1_score']:.4f}")
print(f"   Best Epoch: {best_stage2_metrics['best_epoch_info']['overall_best_epoch']}")
print("="*70)


# =============================================================================
# CELL 8: SAVE STAGE-2 MODEL (Updated)
# =============================================================================
"""
Update the model saving for Stage-2.
"""
# ============================================================================
# SAVE OPTIMIZED STAGE-2 MODEL
# ============================================================================
# Define save path
stage2_model_path = os.path.join(MODEL_SAVE_DIR, "stage2_best_model.h5")

# Save Stage 2 best model
print(f"\nSaving optimized Stage 2 model ({best_stage2_arch})...")
stage2_models[best_stage2_arch].save(stage2_model_path)
print(f"✅ Saved to: {stage2_model_path}")

# Update model metadata with new Stage-2 info
print("\n" + "="*70)
print("STAGE-2 MODEL SAVING COMPLETE!")
print("="*70)


# =============================================================================
# CELL 9: FINAL SUMMARY (Updated)
# =============================================================================
"""
Update the final summary to include Stage-2 two-phase training details.
"""
# ============================================================================
# FINAL SUMMARY (STAGE-2 OPTIMIZED)
# ============================================================================
print("\n" + "="*80)
print(" " * 15 + "🐟 INTELLIFISH - STAGE-2 TRAINING SUMMARY 🐟")
print("="*80)

print("\n📊 DATASET STATISTICS:")
print(f"   Stage 2 (Multi-class): {stage2_train_data.samples + stage2_val_data.samples} images")
print(f"   Stage 2 Classes: {stage2_classes}")

print("\n🏗️ STAGE-2 OPTIMIZATION FEATURES:")
print("   • Two-Phase Training (Warm-up + Fine-tuning)")
print("   • Improved Classification Head (BN + Dense(256) + Dense(128))")
print("   • EfficientNetB0 Backbone")
print("   • Class Weight Balancing")
print("   • Enhanced Data Augmentation")
print("   • Early Stopping with Best Weights Restoration")
print("   • ReduceLROnPlateau Scheduler")

print("\n🏆 MODEL PERFORMANCE:")
print(f"   Stage 2: {best_stage2_arch} (Accuracy: {best_stage2_metrics['val_accuracy']*100:.2f}%)")
print(f"   Stage 2 Best Epoch: {stage2_best_epoch_info['overall_best_epoch']}")

print("\n💾 SAVED FILES:")
print(f"   • models/stage2_best_model.h5")

print("\n✅ STAGE-2 TRAINING COMPLETE!")
print("   Model is ready for Flask deployment.")
print("="*80)
