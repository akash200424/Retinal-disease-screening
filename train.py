import os
import cv2
import numpy as np
from model import build_model
from preprocessing import quality_pipeline
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

IMG_SIZE = 224


def load_dataset(base_path):
    images = []
    labels = []
    rejected = 0
    class_names = sorted(os.listdir(base_path))
    print(f"Classes found in '{base_path}': {class_names}")

    for label_index, class_name in enumerate(class_names):
        class_folder = os.path.join(base_path, class_name)
        if not os.path.isdir(class_folder):
            continue
        files = os.listdir(class_folder)
        print(f"  Loading {len(files)} images from class '{class_name}'...")
        for file in files:
            image_path = os.path.join(class_folder, file)
            processed = quality_pipeline(image_path)
            if processed is None:
                rejected += 1
                continue
            processed = cv2.resize(processed, (IMG_SIZE, IMG_SIZE))
            images.append(processed)
            labels.append(label_index)

    print(f"Rejected images (poor quality): {rejected}")
    images = np.array(images) / 255.0
    labels = np.array(labels)
    return images, labels, class_names


# Load data
X_train, y_train, class_names = load_dataset("dataset/train")
X_test, y_test, _ = load_dataset("dataset/test")

print(f"\nTraining samples: {len(X_train)}, Test samples: {len(X_test)}")

# Build and train model
model = build_model()

history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=16,
    validation_data=(X_test, y_test)
)

# Evaluate
loss, acc = model.evaluate(X_test, y_test)
print(f"\nTest Accuracy: {acc:.4f}")

# Confusion Matrix
y_pred = np.argmax(model.predict(X_test), axis=1)
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# Training Accuracy & Loss
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history.history['accuracy'], label='Train')
ax1.plot(history.history['val_accuracy'], label='Validation')
ax1.set_title("Accuracy")
ax1.set_xlabel("Epoch")
ax1.legend()

ax2.plot(history.history['loss'], label='Train')
ax2.plot(history.history['val_loss'], label='Validation')
ax2.set_title("Loss")
ax2.set_xlabel("Epoch")
ax2.legend()

plt.tight_layout()
plt.savefig("training_curves.png")
plt.show()

# Save model
model.save("retinal_model.keras")
print("Model saved as retinal_model.keras")
