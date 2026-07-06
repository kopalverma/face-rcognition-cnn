"""
Train a CNN on the face images collected in dataset/<person_name>/
"""

import os
import numpy as np
import cv2
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import pickle

DATASET_DIR = "dataset"
IMG_SIZE = 100

def load_data():
    X, y = [], []
    labels = sorted(os.listdir(DATASET_DIR))
    label_map = {name: idx for idx, name in enumerate(labels)}

    for person in labels:
        person_dir = os.path.join(DATASET_DIR, person)
        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            X.append(img)
            y.append(label_map[person])

    X = np.array(X).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
    y = np.array(y)
    return X, y, label_map


def build_model(num_classes):
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(optimizer="adam",
                    loss="sparse_categorical_crossentropy",
                    metrics=["accuracy"])
    return model


def main():
    X, y, label_map = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model(num_classes=len(label_map))
    model.summary()

    model.fit(X_train, y_train, epochs=20, batch_size=16,
                validation_data=(X_test, y_test))

    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"Test accuracy: {test_acc:.4f}")

    model.save("face_recognition_model.keras")
    with open("label_map.pkl", "wb") as f:
        pickle.dump(label_map, f)
    print("Model and label map saved.")


if __name__ == "__main__":
    main()