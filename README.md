# Face ID: Facial Recognition Security System
https://colab.research.google.com/drive/1C-AKKfohBaWIE_yaHbiKp7B8R1xblsWk?usp=sharing
## 1. Project Overview
This project implements an end-to-end **Facial Recognition Security System** capable of detecting human faces in unconstrained environments, extracting high-dimensional facial feature embeddings, and classifying identities with probability confidence scores.

The repository includes:
- **`Facial_Recognition_System_Facial_Recognition_GUVI.ipynb`**: Complete Google Colab notebook replicating the module workflow, including automatic LFW dataset download, Google Drive integration, model serialization, and visual inference demos.
- **`facial_recognition.py`**: Standalone modular Python script for running training and evaluation in local or server environments.
- **`requirements.txt`**: Python dependencies required to execute the pipeline.

---

## 2. Dataset & Preprocessing
### Dataset: Labeled Faces in the Wild (LFW)
- **Source**: Labeled Faces in the Wild (LFW) benchmark dataset (`vis-www.cs.umass.edu/lfw`), containing over 13,000 face photographs of public figures collected from the web.
- **Class Filtering**: To prevent severe class imbalance and ensure meaningful train/test splits, only subjects with **at least 5 images** are retained (`423` eligible subjects in the full LFW dataset), capped at `max_samples_per_person = 20` images per identity.

### Preprocessing Pipeline
1. **Color Space Conversion**: Images read via OpenCV (`BGR`) are converted to `RGB` prior to detection.
2. **Face Detection & Cropping**: Bounding boxes `[x1, y1, width, height]` are extracted using **MTCNN** and cropped tightly around the primary detected face.
3. **Resizing**: Cropped face regions are resized to **`160 × 160`** pixels to match the input tensor specification of the feature extractor.
4. **Pixel Normalization**: Pixel intensities (`0–255`) are cast to `float32`, scaled to `[0, 1]`, and normalized to **`[-1, 1]`** via `(pixel / 255.0 - 0.5) * 2.0`.

---

## 3. Facial Recognition Architecture
The system uses a three-stage deep learning and classical machine learning hybrid pipeline:
1. **Face Detection (`MTCNN`)**: Multi-task Cascaded Convolutional Networks locate facial bounding boxes and filter out frames without valid faces.
2. **Feature Extraction (`EfficientNet-Lite0` via TensorFlow Hub)**: Uses `https://tfhub.dev/tensorflow/efficientnet/lite0/feature-vector/2` to map each aligned `160 × 160 × 3` face image into a compact, discriminative **1,280-dimensional feature embedding vector**.
3. **Identity Classification (`Linear SVM`)**: A Support Vector Classifier (`SVC(kernel="linear", C=0.1, probability=True)`) trained on an **80% / 20% train-test split** (`random_state=42`) predicts person identities along with calibrated probability confidence scores.
4. **Model Persistence (`Pickle`)**: Serializes both the trained `SVC` classifier and `LabelEncoder` into `face_recognition_model.pkl` for fast inference without retraining.

---

## 4. Steps to Run the Project

### Option A: Google Colab (Recommended)
1. Upload `Facial_Recognition_System_Facial_Recognition_GUVI.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Run **Cell 1** to mount Google Drive and install required packages (`tensorflow`, `mtcnn`, `scikit-learn`, `tensorflow_hub`).
3. Run **Cell 2 & Cell 3** to import libraries and automatically download/extract the LFW dataset into `/content/lfw`.
4. Run **Cells 4–6** to extract face embeddings, train the SVM classifier, visualize the confusion matrix and training distribution, and save `face_recognition_model.pkl` to Google Drive.
5. Run **Cells 7–9** (`FaceRecognitionDemo`) to sample random unseen test images, draw bounding boxes, and print prediction confidence scores.

### Option B: Local Environment
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the end-to-end script:
   ```bash
   python facial_recognition.py
   ```

---

## 5. Results & Insights
### Visual & Quantitative Evaluation
- **Training Distribution & Confusion Matrix (`plot_results`)**: Generates side-by-side plots displaying sample counts across the first 10 classes and a multi-class confusion matrix annotated with overall validation accuracy.
- **Classification Report**: Outputs per-class `precision`, `recall`, and `f1-score` across all evaluated identities.
- **Inference Demo (`display_results`)**: Draws green bounding boxes (`cv2.rectangle`) around detected faces and annotates each image with Ground Truth (`True`), Predicted Identity (`Pred`), and Softmax/Platt Confidence (`Conf %`).

### Challenges & Possible Improvements
- **Closed-Set Assumption**: A standard multi-class SVM assigns every detected face to one of the known training identities. Adding a **confidence threshold** (e.g., rejecting predictions below `50%` confidence as `"Unknown"`) or switching to **cosine similarity / triplet loss** (e.g., FaceNet / ArcFace embeddings) improves open-set security.
- **Pose, Lighting & Occlusion Sensitivity**: Extreme side profiles or heavy occlusions in LFW can cause `MTCNN` detection misses (`No face detected`) or lower embedding similarity; applying **facial landmark alignment** (eye-level affine transformation) prior to embedding extraction improves recognition accuracy.
- **Class Imbalance**: Subjects with 5 samples have fewer training examples than subjects capped at 20 samples; **data augmentation** (horizontal flips, slight brightness/rotation jitter) balances minority classes.
