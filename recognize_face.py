"""
Real-time face recognition using the trained CNN.
Press 'q' to quit.
"""

import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model

IMG_SIZE = 100

model = load_model("face_recognition_model.keras")
with open("label_map.pkl", "rb") as f:
    label_map = pickle.load(f)
reverse_label_map = {v: k for k, v in label_map.items()}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = gray[y:y + h, x:x + w]
        face_img = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
        face_img = face_img.reshape(1, IMG_SIZE, IMG_SIZE, 1) / 255.0

        prediction = model.predict(face_img, verbose=0)
        label_idx = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        name = reverse_label_map[label_idx]

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"{name} ({confidence:.1f}%)", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()