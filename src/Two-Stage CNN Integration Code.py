import tensorflow as tf
import numpy as np
from preprocess import preprocess_image

IMG_SIZE = 224

stage1_model = tf.keras.models.load_model("models/stage1_healthy_vs_diseased.h5")
stage2_model = tf.keras.models.load_model("models/stage2_disease_classifier.h5")

disease_classes = ['bacterial', 'fungal', 'parasitic', 'viral']

CONFIDENCE_THRESHOLD = 0.6

def predict_fish_disease(img_path):
    img = preprocess_image(img_path)

    stage1_pred = stage1_model.predict(img)[0][0]

    if stage1_pred < CONFIDENCE_THRESHOLD:
        return {
            "status": "Healthy",
            "confidence": float(1 - stage1_pred)
        }

    stage2_pred = stage2_model.predict(img)[0]
    class_idx = np.argmax(stage2_pred)

    return {
        "status": "Diseased",
        "disease": disease_classes[class_idx],
        "confidence": float(stage2_pred[class_idx])
    }

# Example usage
if __name__ == "__main__":
    result = predict_fish_disease(r"G:\Projects\Minor Project 2\Freshwater Fish Disease Aquaculture in south asia\Test\Viral diseases White tail disease\Viral diseases White tail disease (1).jpeg")
    print(result)
