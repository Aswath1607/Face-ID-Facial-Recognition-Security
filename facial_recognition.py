"""
Face ID: Facial Recognition Security System
Replicates the complete MTCNN + EfficientNet-Lite0 + Linear SVM facial recognition pipeline
using the Labeled Faces in the Wild (LFW) dataset.
"""

import os
import random
import pickle
import tarfile
import requests
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_hub as hub
from mtcnn import MTCNN
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report


def download_and_extract_lfw(extract_path="./data"):
    """Downloads and extracts the Labeled Faces in the Wild (LFW) dataset."""
    os.makedirs(extract_path, exist_ok=True)
    lfw_dir = os.path.join(extract_path, "lfw")
    if os.path.exists(lfw_dir) and len(os.listdir(lfw_dir)) > 0:
        print(f"LFW dataset already exists at {lfw_dir}")
        return lfw_dir

    print("Downloading LFW dataset...")
    url = "http://vis-www.cs.umass.edu/lfw/lfw.tgz"
    fallback_url = "https://ndownloader.figshare.com/files/5976018"
    tgz_path = os.path.join(extract_path, "lfw.tgz")

    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
    except Exception:
        response = requests.get(fallback_url, stream=True, timeout=60)
        response.raise_for_status()

    with open(tgz_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

    print("Extracting LFW dataset...")
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=extract_path)

    if os.path.exists(tgz_path):
        os.remove(tgz_path)

    print(f"LFW dataset extracted successfully to {lfw_dir}")
    return lfw_dir


class FaceRecognitionSystem:
    """Handles face detection, feature embedding extraction, and SVM classifier training."""

    def __init__(self):
        self.detector = MTCNN()
        # Load EfficientNet-Lite0 feature vector model from TensorFlow Hub
        self.facenet_model_layer = hub.KerasLayer(
            "https://tfhub.dev/tensorflow/efficientnet/lite0/feature-vector/2"
        )
        self.required_size = (160, 160)
        self.embeddings = []
        self.labels = []
        self.le = LabelEncoder()
        self.classifier = SVC(kernel="linear", C=0.1, probability=True)

    def _extract_face(self, image):
        faces = self.detector.detect_faces(image)
        if not faces:
            return None

        x1, y1, width, height = faces[0]["box"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = x1 + width, y1 + height

        face = image[y1:y2, x1:x2]
        if face.size == 0:
            return None
        face = cv2.resize(face, self.required_size)
        return face

    def _get_embedding(self, face):
        # Preprocess and normalize pixel values to [-1, 1]
        face = face.astype("float32") / 255.0
        face = (face - 0.5) * 2.0

        # Add batch dimension and compute 1280-D feature vector
        face_tensor = tf.convert_to_tensor([face])
        embedding = self.facenet_model_layer(face_tensor)
        return embedding.numpy()[0]

    def process_dataset(self, dataset_path, max_samples_per_person=20):
        person_samples = {}

        # Filter subjects with at least 5 images
        for person_name in os.listdir(dataset_path):
            person_dir = os.path.join(dataset_path, person_name)
            if os.path.isdir(person_dir):
                images = [
                    f for f in os.listdir(person_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ][:max_samples_per_person]
                if len(images) >= 5:
                    person_samples[person_name] = images

        print(f"Found {len(person_samples)} people with sufficient samples")

        for person_name, images in tqdm(person_samples.items(), desc="Processing people"):
            successful_embeddings = 0
            for image_name in images:
                try:
                    image_path = os.path.join(dataset_path, person_name, image_name)
                    image = cv2.imread(image_path)
                    if image is None:
                        continue

                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    face = self._extract_face(image)

                    if face is not None:
                        embedding = self._get_embedding(face)
                        self.embeddings.append(embedding)
                        self.labels.append(person_name)
                        successful_embeddings += 1
                except Exception as e:
                    print(f"Error processing {image_path}: {str(e)}")

            if successful_embeddings > 0:
                print(f"Processed {successful_embeddings} images for {person_name}")

    def train_classifier(self):
        if len(self.embeddings) == 0:
            print("No embeddings to train on!")
            return None

        X = np.array(self.embeddings)
        encoded_labels = self.le.fit_transform(self.labels)

        X_train, X_test, y_train, y_test = train_test_split(
            X, encoded_labels, test_size=0.2, random_state=42
        )

        self.classifier.fit(X_train, y_train)

        y_pred = self.classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        return {
            "accuracy": accuracy,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "y_pred": y_pred,
        }


def plot_results(results, save_fig_path="training_results.png"):
    if results is None:
        print("No results to plot!")
        return

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 2, 1)
    plt.title("Training Data Distribution")
    unique, counts = np.unique(results["y_train"], return_counts=True)
    plt.bar(unique[:10], counts[:10])
    plt.xlabel("Person ID (first 10)")
    plt.ylabel("Number of samples")

    plt.subplot(1, 2, 2)
    plt.title(f"Model Accuracy: {results['accuracy']:.2%}")
    cm = tf.math.confusion_matrix(results["y_test"], results["y_pred"])
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar()
    plt.xlabel("Predicted label")
    plt.ylabel("True label")

    plt.tight_layout()
    plt.savefig(save_fig_path)
    plt.show()


class FaceRecognitionDemo:
    """Loads a trained model artifact and runs inference on unseen face images."""

    def __init__(self, model_path):
        with open(model_path, "rb") as f:
            model_data = pickle.load(f)

        self.classifier = model_data["classifier"]
        self.le = model_data["label_encoder"]
        self.detector = MTCNN()
        self.facenet_model_layer = hub.KerasLayer(
            "https://tfhub.dev/tensorflow/efficientnet/lite0/feature-vector/2"
        )
        self.required_size = (160, 160)

    def process_image(self, image):
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        faces = self.detector.detect_faces(rgb_image)

        if not faces:
            return None, None

        x1, y1, width, height = faces[0]["box"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = x1 + width, y1 + height

        face = rgb_image[y1:y2, x1:x2]
        if face.size == 0:
            return None, None
        face_resized = cv2.resize(face, self.required_size)

        face_array = face_resized.astype("float32") / 255.0
        face_normalized = (face_array - 0.5) * 2.0

        face_tensor = tf.convert_to_tensor([face_normalized])
        embedding = self.facenet_model_layer(face_tensor).numpy()[0]

        return embedding, (x1, y1, x2, y2)

    def predict(self, image):
        embedding, face_box = self.process_image(image)
        if embedding is None:
            return None, None, None

        pred_proba = self.classifier.predict_proba([embedding])[0]
        pred_class = np.argmax(pred_proba)
        confidence = pred_proba[pred_class]
        predicted_name = self.le.inverse_transform([pred_class])[0]

        return predicted_name, confidence, face_box


def get_random_test_images(lfw_path, num_images=5):
    all_people = [d for d in os.listdir(lfw_path) if os.path.isdir(os.path.join(lfw_path, d))]
    selected_people = random.sample(all_people, min(num_images, len(all_people)))

    test_images = []
    for person in selected_people:
        person_dir = os.path.join(lfw_path, person)
        images = os.listdir(person_dir)
        selected_image = random.choice(images)
        image_path = os.path.join(person_dir, selected_image)
        image = cv2.imread(image_path)
        test_images.append((person, image))

    return test_images


def display_results(test_images, predictions, save_fig_path="demo_predictions.png"):
    plt.figure(figsize=(20, 4))
    for i, ((true_name, image), (pred_name, confidence, face_box)) in enumerate(zip(test_images, predictions)):
        plt.subplot(1, len(test_images), i + 1)

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if face_box:
            x1, y1, x2, y2 = face_box
            cv2.rectangle(image_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

        plt.imshow(image_rgb)
        if pred_name is None:
            result_text = f"True: {true_name}\nNo face detected"
        else:
            result_text = f"True: {true_name}\nPred: {pred_name}\nConf: {confidence:.2%}"
        plt.title(result_text, fontsize=10)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_fig_path)
    plt.show()


if __name__ == "__main__":
    dataset_path = download_and_extract_lfw("./data")
    model_path = "face_recognition_model.pkl"

    print("Initializing Face Recognition System...")
    face_system = FaceRecognitionSystem()
    face_system.process_dataset(dataset_path, max_samples_per_person=20)

    print(f"Training classifier on {len(face_system.embeddings)} samples...")
    results = face_system.train_classifier()

    if results is not None:
        plot_results(results)
        y_true = face_system.le.inverse_transform(results["y_test"])
        y_pred = face_system.le.inverse_transform(results["y_pred"])
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, zero_division=0))

        with open(model_path, "wb") as f:
            pickle.dump(
                {"classifier": face_system.classifier, "label_encoder": face_system.le},
                f,
            )
        print(f"Model saved to: {model_path}")

        demo_system = FaceRecognitionDemo(model_path)
        test_images = get_random_test_images(dataset_path, num_images=5)
        predictions = [demo_system.predict(img) for _, img in test_images]
        display_results(test_images, predictions)

        for (true_name, _), (pred_name, confidence, _) in zip(test_images, predictions):
            if pred_name is None:
                print(f"✗ True: {true_name:<20} Predicted: No face detected")
            else:
                status = "✓" if true_name == pred_name else "✗"
                print(f"{status} True: {true_name:<20} Predicted: {pred_name:<20} Confidence: {confidence:.2%}")
