import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = 224
BATCH_SIZE = 32

# Load trained Stage-1 model
model = tf.keras.models.load_model("models/stage1_healthy_vs_diseased.h5")

# Data generator for validation/testing
datagen = ImageDataGenerator(rescale=1./255)

data = datagen.flow_from_directory(
    "dataset/stage1_dataset/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# True labels
y_true = data.classes

# Predicted probabilities
y_pred_prob = model.predict(data)

# Convert probabilities to class labels
y_pred = (y_pred_prob > 0.5).astype(int).reshape(-1)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(5,4))
plt.imshow(cm, cmap="Blues")
plt.title("Stage-1 Confusion Matrix (Healthy vs Diseased)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0,1], ["Diseased", "Healthy"])
plt.yticks([0,1], ["Diseased", "Healthy"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.show()

# Classification Report
print("\nStage-1 Classification Report\n")
print(classification_report(
    y_true,
    y_pred,
    target_names=["Diseased", "Healthy"]
))

# Save metrics to text file
#report = classification_report(
#    y_true,
#    y_pred,
#    target_names=["Diseased", "Healthy"]
#)
#
#with open("results/stage1_metrics_report.txt", "w") as f:
#    f.write("Stage-1 Classification Report (Healthy vs Diseased)\n\n")
#    f.write(report)
#
#print("Stage-1 metrics report saved as stage1_metrics_report.txt")
