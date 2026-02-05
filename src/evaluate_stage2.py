import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = 224
BATCH_SIZE = 32

# Load trained Stage-2 model
model = tf.keras.models.load_model("models/stage2_disease_classifier.h5")

class_names = ["Bacterial", "Fungal", "Parasitic", "Viral"]

datagen = ImageDataGenerator(rescale=1./255)

data = datagen.flow_from_directory(
    "dataset/stage2_dataset/train",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# True labels
y_true = data.classes

# Predicted probabilities
y_pred_prob = model.predict(data)

# Convert probabilities to class labels
y_pred = np.argmax(y_pred_prob, axis=1)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
plt.imshow(cm, cmap="Blues")
plt.title("Stage-2 Confusion Matrix (Disease Classification)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(range(4), class_names, rotation=45)
plt.yticks(range(4), class_names)

for i in range(4):
    for j in range(4):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.show()

# Classification Report
print("\nStage-2 Classification Report\n")
print(classification_report(
    y_true,
    y_pred,
    target_names=class_names
))

# Save metrics to text file
#report = classification_report(
#    y_true,
#    y_pred,
#    target_names=["Bacterial", "Fungal", "Parasitic", "Viral"]
#)
#
#with open("results/stage2_metrics_report.txt", "w") as f:
#    f.write("Stage-2 Classification Report (Disease Types)\n\n")
#    f.write(report)
#
#print("Stage-2 metrics report saved as stage2_metrics_report.txt")
