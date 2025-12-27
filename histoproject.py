# -*- coding: utf-8 -*-
import random
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import warnings
from numpy import flipud, fliplr
from skimage.transform import rotate
from skimage.exposure import adjust_gamma
from tensorflow.keras import Sequential, Input, Model
from tensorflow.keras.layers import Dense, Conv2D, MaxPooling2D, Flatten, Dropout
from tensorflow.keras.applications import ResNet50
from tensorflow.image import resize_with_pad

warnings.filterwarnings('ignore')
np.random.seed(1)

# Check GPU availability
print("GPU Available:", tf.test.is_gpu_available())
if tf.test.gpu_device_name():
    print(f"GPU Device: {tf.test.gpu_device_name()}")
else:
    print("No GPU found. Training will use CPU (slower).")

# ============================================================================
# DATA LOADING
# ============================================================================
# Note: Update these paths to point to your data files
# Expected files: images.npy and labels.npy
DATA_DIR = '.'  # Update this to your data directory

images_path = os.path.join(DATA_DIR, 'images.npy')
labels_path = os.path.join(DATA_DIR, 'labels.npy')

if os.path.exists(images_path) and os.path.exists(labels_path):
    print("Loading data from local files...")
    images = np.load(images_path)
    labels = np.load(labels_path)
    print(f"Loaded {len(images)} images with shape {images[0].shape}")
else:
    print(f"Error: Data files not found at {images_path} and {labels_path}")
    print("Please ensure images.npy and labels.npy are in the current directory.")
    raise FileNotFoundError("Data files not found")

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def plot_metric(history, metric="accuracy", best_is_max=True, start_epoch=0, random_model_metric=None):
    """Plot training and validation metrics over epochs."""
    training_metric = history.history[metric][start_epoch:]
    validation_metric = history.history['val_' + metric][start_epoch:]

    # Find best epoch
    if best_is_max:
        best_epoch = validation_metric.index(max(validation_metric))
    else:
        best_epoch = validation_metric.index(min(validation_metric))

    plt.title(metric.capitalize() + ' as Model Trains')
    plt.xlabel('Epoch #')
    plt.ylabel(metric.capitalize())

    plt.plot(training_metric, label='Train')
    plt.plot(validation_metric, label='Validation')
    plt.axvline(x=best_epoch, linestyle='--', color='green', label='Best Epoch')

    if random_model_metric is not None:
        plt.axhline(random_model_metric, linestyle='--', color='red', label='Chance')

    plt.legend()
    plt.show()


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    """
    Generates a class activation heatmap using Grad-CAM.

    Args:
        img_array: The input image array, preprocessed for the model
        model: The trained model
        last_conv_layer_name: The name of the last convolutional layer
        pred_index: The index of the class to generate the heatmap for (None = top prediction)

    Returns:
        numpy.array: The generated heatmap
    """
    grad_model = Model(
        model.inputs, [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + tf.keras.backend.epsilon())
    return heatmap.numpy()


def display_gradcam(img, heatmap, alpha=0.6):
    """Overlays the heatmap on the original image."""
    heatmap = np.uint8(255 * heatmap)
    jet = plt.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]
    jet_heatmap = tf.keras.utils.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = tf.keras.utils.img_to_array(jet_heatmap)
    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = tf.keras.utils.array_to_img(superimposed_img)
    return superimposed_img


def plot_single_gradcam(image_index, model, last_conv_layer, class_names_list, X_data, y_data):
    """Helper function to generate and plot a single Grad-CAM visualization."""
    test_image = X_data[image_index]
    img_array = np.expand_dims(test_image, axis=0)

    true_label_index = np.argmax(y_data[image_index])
    true_label_name = class_names_list[true_label_index]

    preds = model.predict(img_array, verbose=0)
    predicted_label_index = np.argmax(preds[0])
    predicted_label_name = class_names_list[predicted_label_index]

    heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer)
    superimposed_img = display_gradcam(test_image.astype(float), heatmap)

    plt.figure(figsize=(8, 4))
    plt.suptitle(f"Image Index #{image_index} - True: {true_label_name} | Predicted: {predicted_label_name}", fontsize=14)
    plt.subplot(1, 2, 1)
    plt.imshow(test_image)
    plt.title("Original Image")
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.imshow(superimposed_img)
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def probability_vector_to_predictions(prob_vector, one_hot_encoding_to_label_dict):
    """Convert probability vector to class name and confidence."""
    class_num = np.argmax(prob_vector)
    class_name = one_hot_encoding_to_label_dict[class_num]
    return class_name, max(prob_vector)


def create_random_augmented_image(original_image):
    """Randomly applies one of several augmentations to an image."""
    choice = random.randint(0, 3)

    if choice == 0:
        new_image = flipud(original_image)
    elif choice == 1:
        new_image = fliplr(original_image)
    elif choice == 2:
        new_image = rotate(original_image, angle=90, resize=False)
    else:
        new_image = adjust_gamma(original_image, gamma=0.7)

    return new_image


def ResizeImages(images, height, width):
    """Resize images and convert from greyscale to 3 RGB color channels."""
    return np.array([resize_with_pad(image, height, width, antialias=True) for image in images]).astype(int)


def construct_model(input_shape, num_classes):
    """Construct a baseline CNN model."""
    cnn = Sequential()

    cnn.add(Input(shape=input_shape))

    cnn.add(Conv2D(8, (3, 3), activation='relu', padding="same"))
    cnn.add(MaxPooling2D((2, 2)))

    cnn.add(Conv2D(16, (3, 3), activation='relu', padding="same"))
    cnn.add(MaxPooling2D((2, 2)))

    cnn.add(Conv2D(32, (3, 3), activation='relu', padding="same"))
    cnn.add(MaxPooling2D((2, 2)))

    cnn.add(Conv2D(64, (3, 3), activation='relu', padding="same"))
    cnn.add(MaxPooling2D((2, 2)))

    cnn.add(Flatten())
    cnn.add(Dense(32, activation='relu'))
    cnn.add(Dropout(0.15))
    cnn.add(Dense(num_classes, activation='softmax'))

    cnn.compile(
        loss='categorical_crossentropy',
        optimizer='rmsprop',
        metrics=['categorical_crossentropy', 'accuracy']
    )
    return cnn


# ============================================================================
# DATA PREPROCESSING
# ============================================================================

print("\n" + "="*70)
print("DATA PREPROCESSING")
print("="*70)

# One-hot encode labels
labels_ohe = np.array(pd.get_dummies(labels))
y = labels_ohe
X = images / 255.0

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)

print(f"Training images shape: {X_train.shape}")
print(f"Training labels shape: {y_train.shape}")
print(f"Testing images shape: {X_test.shape}")
print(f"Testing labels shape: {y_test.shape}")

# Create label dictionary
one_hot_encoding_to_label_dict = {np.argmax(ohe): label for ohe, label in zip(labels_ohe, labels)}
class_names = sorted(pd.get_dummies(labels).columns)
num_classes = len(class_names)

print(f"Number of classes: {num_classes}")
print(f"Class names: {class_names}")

# ============================================================================
# MILESTONE 1: BASELINE MODEL
# ============================================================================

print("\n" + "="*70)
print("MILESTONE 1: BASELINE MODEL")
print("="*70)

cnn = construct_model(X_train.shape[1:], num_classes)
print("\nBaseline Model Architecture:")
cnn.summary()

# Test untrained model
print("\n--- Testing Untrained Model ---")
sample_image = X_test[8]
sample_image_expanded = np.expand_dims(sample_image, axis=0)
prediction = cnn.predict(sample_image_expanded, verbose=0)

print(f"Model's raw output (untrained): {prediction[0]}")
print(f"Sum of probabilities: {np.sum(prediction[0]):.2f}")

predicted_index = np.argmax(prediction)
true_label_index = np.argmax(y_test[8])
true_label_name = class_names[true_label_index]
predicted_label_name = class_names[predicted_index]

print(f"True label: {true_label_name}")
print(f"Predicted label (untrained): {predicted_label_name}")
print(f"Confidence: {np.max(prediction):.2%}")

# Train baseline model
print("\n--- Training Baseline Model ---")
history_baseline = cnn.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=64,
    verbose=1
)

print("\n--- Baseline Model Accuracy ---")
plot_metric(history_baseline, metric="accuracy")

print("\n--- Baseline Model Loss ---")
plot_metric(history_baseline, metric="loss", best_is_max=False)

# Test trained model
print("\n--- Testing Trained Model ---")
prediction_vector = cnn.predict(sample_image_expanded, verbose=0)
predicted_index = np.argmax(prediction_vector)
predicted_label_name = class_names[predicted_index]
predicted_confidence = np.max(prediction_vector)

print(f"True label: {true_label_name}")
print(f"Predicted label: {predicted_label_name}")
print(f"Confidence: {predicted_confidence:.2%}")

plt.figure(figsize=(6, 6))
plt.imshow(sample_image)
plt.title(f"True Label: {true_label_name} | Trained Prediction: {predicted_label_name}", fontsize=12)
plt.axis("off")
plt.show()

# ============================================================================
# MILESTONE 2: DATA AUGMENTATION
# ============================================================================

print("\n" + "="*70)
print("MILESTONE 2: DATA AUGMENTATION")
print("="*70)

# Demonstrate augmentation techniques
print("\n--- Demonstrating Augmentation Techniques ---")
original_image = X_train[np.random.randint(len(X_train))]

plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(original_image)
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(flipud(original_image))
plt.title('Vertical Flip')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(fliplr(original_image))
plt.title('Horizontal Flip')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(rotate(original_image, angle=90, resize=False))
plt.title('Rotated 90°')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(adjust_gamma(original_image, gamma=0.7))
plt.title('Brighter (Gamma 0.7)')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(adjust_gamma(original_image, gamma=1.3))
plt.title('Darker (Gamma 1.3)')
plt.axis('off')

plt.tight_layout()
plt.show()

# Create augmented dataset
print("\n--- Creating Augmented Dataset ---")
X_train_augment_list = []
y_train_augment_list = []

for i in range(len(X_train)):
    original_image = X_train[i]
    original_label = y_train[i]
    new_augmented_image = create_random_augmented_image(original_image)
    X_train_augment_list.append(new_augmented_image)
    y_train_augment_list.append(original_label)

X_train_augment = np.array(X_train_augment_list)
y_train_augment = np.array(y_train_augment_list)

X_train_combined = np.concatenate((X_train, X_train_augment), axis=0)
y_train_combined = np.concatenate((y_train, y_train_augment), axis=0)

print(f"Original training set size: {X_train.shape[0]}")
print(f"Augmented training set size: {X_train_augment.shape[0]}")
print(f"Combined training set size: {X_train_combined.shape[0]}")

# Train model with augmented data
print("\n--- Training Model with Augmented Data ---")
cnn_augmented = construct_model(X_train.shape[1:], num_classes)
history_augmented = cnn_augmented.fit(
    X_train_combined, y_train_combined,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=64,
    verbose=1
)

print("\n--- Augmented Model Accuracy ---")
plot_metric(history_augmented, metric="accuracy")

print("\n--- Augmented Model Loss ---")
plot_metric(history_augmented, metric="loss", best_is_max=False)

# ============================================================================
# MILESTONE 3: TRANSFER LEARNING
# ============================================================================

print("\n" + "="*70)
print("MILESTONE 3: TRANSFER LEARNING")
print("="*70)

# Initialize ResNet50
print("\n--- Initializing ResNet50 ---")
res_net = ResNet50(include_top=True)
print("ResNet50 Summary:")
res_net.summary()

# Build transfer learning model
print("\n--- Building Transfer Learning Model ---")
output_from_resnet = res_net.layers[-2].output
x = Dense(128, activation='relu')(output_from_resnet)
x = Dropout(0.50)(x)
new_output_layer = Dense(num_classes, activation='softmax')(x)

input_layer = res_net.input
transfer_cnn = Model(input_layer, new_output_layer)

# Freeze layers
print("\n--- Freezing Layers ---")
for layer in transfer_cnn.layers:
    layer.trainable = False

# Unfreeze last 3 layers
for layer in transfer_cnn.layers[-3:]:
    layer.trainable = True

transfer_cnn.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy', 'categorical_crossentropy']
)

print("\nTransfer Learning Model Summary:")
transfer_cnn.summary()

# Resize images for ResNet50 (expects 224x224x3)
print("\n--- Resizing Images for ResNet50 ---")
X_train_unnormed = X_train * 255.0
X_test_unnormed = X_test * 255.0
X_train_resized = ResizeImages(X_train_unnormed, 224, 224)
X_test_resized = ResizeImages(X_test_unnormed, 224, 224)

print(f"Resized training images shape: {X_train_resized.shape}")
print(f"Resized testing images shape: {X_test_resized.shape}")

# Train transfer learning model
print("\n--- Training Transfer Learning Model ---")
history_transfer = transfer_cnn.fit(
    X_train_resized, y_train,
    validation_data=(X_test_resized, y_test),
    epochs=20,
    batch_size=64,
    verbose=1
)

print("\n--- Transfer Learning Model Accuracy ---")
plot_metric(history_transfer, metric="accuracy")

print("\n--- Transfer Learning Model Loss ---")
plot_metric(history_transfer, metric="loss", best_is_max=False)

# Evaluate model
print("\n--- Model Evaluation ---")
logits = transfer_cnn.predict(X_test_resized, verbose=0)
vals = np.argmax(logits, axis=1)
y_pred = np.array([one_hot_encoding_to_label_dict[val] for val in vals])
y_true = np.array([one_hot_encoding_to_label_dict[y_val] for y_val in np.argmax(y_test, axis=1)])

print("\nClassification Report:")
print(classification_report(y_true, y_pred))

plt.figure(figsize=(10, 8))
sns.heatmap(pd.crosstab(y_true, y_pred), annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted labels')
plt.ylabel('True labels')
plt.title('Confusion Matrix')
plt.xticks(rotation=45)
plt.yticks(rotation=45)
plt.tight_layout()
plt.show()

# ============================================================================
# MILESTONE 4: GRAD-CAM VISUALIZATION
# ============================================================================

print("\n" + "="*70)
print("MILESTONE 4: GRAD-CAM VISUALIZATION")
print("="*70)

# Find last convolutional layer
last_conv_layer_name = None
for layer in reversed(transfer_cnn.layers):
    if 'conv' in layer.name.lower():
        last_conv_layer_name = layer.name
        break

if last_conv_layer_name is None:
    print("Warning: Could not find a Conv2D layer in the model.")
else:
    print(f"Using layer '{last_conv_layer_name}' for Grad-CAM")

    # Get predictions
    all_preds = transfer_cnn.predict(X_test_resized, verbose=0)
    predicted_indices = np.argmax(all_preds, axis=1)
    true_indices = np.argmax(y_test, axis=1)

    # Visualize a few examples
    print("\n--- Grad-CAM Visualizations ---")
    num_examples = 5
    for i in range(min(num_examples, len(X_test))):
        plot_single_gradcam(i, transfer_cnn, last_conv_layer_name, class_names, X_test_resized, y_test)

    # Find and visualize misclassifications
    print("\n--- Analyzing Misclassifications ---")
    misclassifications = np.where(predicted_indices != true_indices)[0]
    if len(misclassifications) > 0:
        print(f"Found {len(misclassifications)} misclassifications out of {len(X_test)} test samples")
        print("Visualizing first few misclassifications:")
        for i in misclassifications[:3]:
            plot_single_gradcam(i, transfer_cnn, last_conv_layer_name, class_names, X_test_resized, y_test)
    else:
        print("No misclassifications found!")

print("\n" + "="*70)
print("PROGRAM COMPLETE")
print("="*70)
print("\nSummary:")
print(f"- Baseline model trained for 20 epochs")
print(f"- Augmented model trained for 30 epochs")
print(f"- Transfer learning model trained for 20 epochs")
print(f"- Final test accuracy: {np.sum(predicted_indices == true_indices) / len(true_indices):.2%}")
