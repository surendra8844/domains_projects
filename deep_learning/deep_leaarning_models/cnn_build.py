print("Step 1: Importing the libraries")

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# Function to load and preprocess images
print("Step 2: Defining image loading function")


def load_images_from_folder(folder_path, label, img_size=(160, 160)):
    images = []
    labels = []

    img_folder = os.path.join(folder_path, 'images')
    if not os.path.exists(img_folder):
        print(f"⚠️ Warning: Folder not found: {img_folder}")
        return [], []

    for filename in os.listdir(img_folder):
        if filename.endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(img_folder, filename)
            try:
                img = Image.open(img_path).convert('RGB')
                img = img.resize(img_size)
                img_array = np.array(img)
                images.append(img_array)
                labels.append(label)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")

    return images, labels


# Define base paths
print("Step 3: Setting dataset paths")

base_path = r"C:\Users\HP\Desktop\projects_own_all_domains\deep_learning\data\full_scale_data\COVID-19_Radiography_Dataset"
base_path1 = os.path.join(base_path, 'COVID')
base_path2 = os.path.join(base_path, 'Lung_Opacity')
base_path3 = os.path.join(base_path, 'Normal')
base_path4 = os.path.join(base_path, 'Viral Pneumonia')

# Load images
print("Step 4: Loading all category images")

covid_imgs, covid_labels = load_images_from_folder(base_path1, label=1)  # COVID = 1
normal_imgs, normal_labels = load_images_from_folder(base_path3, label=0)
lung_imgs, lung_labels = load_images_from_folder(base_path2, label=0)
viral_imgs, viral_labels = load_images_from_folder(base_path4, label=0)

# Combine data
print("Step 5: Preparing dataset arrays")

X = np.array(covid_imgs + normal_imgs + lung_imgs + viral_imgs, dtype=np.float32)
y = np.array(covid_labels + normal_labels + lung_labels + viral_labels)

# Normalize images
X = X / 255.0

# Train-test split
print("Step 6: Splitting the dataset")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# CNN model
print("Step 7: Building CNN model")

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(160, 160, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')  # Binary classification
])

# Compile model
print("Step 8: Compiling the model")

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
print("Step 9: Training the model")

model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1
)

# Evaluate the model
print("Step 10: Evaluating the model")

loss, accuracy = model.evaluate(X_test, y_test)
print(f"✅ Test Accuracy: {accuracy:.4f}")

