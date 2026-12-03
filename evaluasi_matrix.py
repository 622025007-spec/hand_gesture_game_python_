import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tf_keras as keras
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# Muat Model & Label
model = keras.models.load_model("keras_model.h5", compile=False)
with open("labels.txt", "r") as f:
    class_names = [line.strip().split(" ", 1)[1].lower() for line in f.readlines()]

cap = cv2.VideoCapture(0)
y_true = []
y_pred = []
samples_per_class = 25

print("=== PENGUJIAN REAL-TIME CONFUSION MATRIX ===")
for idx, label in enumerate(class_names):
    while True:
        ret, frame = cap.read()
        display = frame.copy()
        cv2.putText(display, f"Posisikan botol: {label.upper()}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(display, "Tekan SPASI untuk mulai merekam uji", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Evaluasi Model", display)
        if cv2.waitKey(1) & 0xFF == ord(' '):
            break

    for i in range(samples_per_class):
        ret, frame = cap.read()
        img = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_AREA)
        img_array = np.asarray(img, dtype=np.float32).reshape(1, 224, 224, 3)
        normalized_img = (img_array / 127.5) - 1

        pred = model.predict(normalized_img, verbose=0)
        pred_idx = np.argmax(pred)

        y_true.append(idx)
        y_pred.append(pred_idx)

        display = frame.copy()
        cv2.putText(display, f"Menguji {label.upper()}: {i+1}/{samples_per_class}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("Evaluasi Model", display)
        cv2.waitKey(30)

cap.release()
cv2.destroyAllWindows()

# Hitung Akurasi & Confusion Matrix
acc = accuracy_score(y_true, y_pred)
print(f"\nAkurasi Pengujian Real-Time: {acc * 100:.2f}%\n")
print(classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.title(f"Confusion Matrix Pengujian Real-Time (Akurasi: {acc*100:.2f}%)")
plt.xlabel("Prediksi Model")
plt.ylabel("Kelas Sebenarnya")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.show()