import os
import tensorflow as tf
import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing import image
from sklearn.metrics import classification_report, accuracy_score
from ultralytics import YOLO

# --- CONFIGURATION ---
TEST_IMAGE_DIR = "test_images"
YOLO_MODEL_PATH = "Parkinsonmodel.pt"
MOBILENET_MODEL_PATH = "final_model.keras"
IMG_SIZE = (224, 224)
class_names = ['np', 'p']  # 0 = np (Healthy), 1 = p (Parkinson)

# --- Load Models ---
print("📦 Loading models...")
mobilenet_model = tf.keras.models.load_model(MOBILENET_MODEL_PATH)
yolo_model = YOLO(YOLO_MODEL_PATH)
print("✅ Models loaded.\n")

# --- Prediction Functions ---
def mobilenet_predict(img_path):
    try:
        img = image.load_img(img_path, target_size=IMG_SIZE)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        pred = mobilenet_model.predict(img_array, verbose=0)[0][0]
        return int(pred > 0.5)
    except Exception as e:
        print(f"❌ MobileNet Error on {img_path}: {e}")
        return -1

def yolo_predict(img_path):
    try:
        results = yolo_model(img_path, verbose=False)
        if hasattr(results[0], 'probs') and results[0].probs is not None:
            return int(results[0].probs.top1)
        else:
            print(f"⚠️ YOLO returned no classification result for {img_path}")
            return -1
    except Exception as e:
        print(f"❌ YOLO Error on {img_path}: {e}")
        return -1

# --- Iterate Test Images and Predict ---
records = []

print("🔎 Running predictions on test images...\n")
for class_folder in class_names:
    folder_path = os.path.join(TEST_IMAGE_DIR, class_folder)
    label = class_names.index(class_folder)  # 0 or 1

    if not os.path.isdir(folder_path):
        print(f"⚠️ Folder not found: {folder_path}")
        continue

    for file in os.listdir(folder_path):
        if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        img_path = os.path.join(folder_path, file)

        yolo_pred = yolo_predict(img_path)
        mobile_pred = mobilenet_predict(img_path)

        if yolo_pred == -1 or mobile_pred == -1:
            print(f"⚠️ Skipping {file} due to error")
            continue

        records.append({
            "image": f"{class_folder}/{file}",
            "ground_truth": label,
            "yolo_pred": yolo_pred,
            "mobilenet_pred": mobile_pred
        })

# --- Evaluation ---
if not records:
    print("❌ No predictions were successful. Check your models and paths.")
else:
    df = pd.DataFrame(records)
    df.to_csv("model_comparison.csv", index=False)

    y_true = df["ground_truth"]
    y_yolo = df["yolo_pred"]
    y_mobile = df["mobilenet_pred"]

    acc_yolo = accuracy_score(y_true, y_yolo)
    acc_mobile = accuracy_score(y_true, y_mobile)

    print("\n📊 YOLOv8 Classification Report:")
    print(classification_report(y_true, y_yolo, target_names=class_names))
    print(f"✅ YOLOv8 Accuracy: {acc_yolo * 100:.2f}%")

    print("\n📊 MobileNetV2 Classification Report:")
    print(classification_report(y_true, y_mobile, target_names=class_names))
    print(f"✅ MobileNetV2 Accuracy: {acc_mobile * 100:.2f}%")

    print("\n✅ Results saved to model_comparison.csv")
