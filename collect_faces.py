"""
Capture face images for training.
Run once per person, changing PERSON_NAME each time.
Press 'q' to stop early.
"""

import cv2
import os

PERSON_NAME = "kopal"   # change this for each person you want to recognize
NUM_IMAGES = 150
SAVE_DIR = f"dataset/{PERSON_NAME}"

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

os.makedirs(SAVE_DIR, exist_ok=True)
cap = cv2.VideoCapture(0)
count = 0

while count < NUM_IMAGES:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = gray[y:y + h, x:x + w]
        face_img = cv2.resize(face_img, (100, 100))
        cv2.imwrite(f"{SAVE_DIR}/{count}.jpg", face_img)
        count += 1
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"{count}/{NUM_IMAGES}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Collecting Faces", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Saved {count} images to {SAVE_DIR}")