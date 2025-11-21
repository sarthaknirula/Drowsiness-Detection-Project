# **Drowsiness Detection System – README**

A complete end‑to‑end **eye‑state based drowsiness detection system** using:

* MobileNetV2 (Transfer Learning)
* Haar Cascade face & eye detection (OpenCV)
* Real‑time webcam processing
* Blink + closed‑frame counting
* Person tracking using centroid/ID matching

This README summarizes **all detailed steps**, project workflow, folder structure, training steps, and real‑time detection logic.

---

# ## **📁 Project Structure**

```
project/
│
├── data/
│   ├── train/
│   │   ├── open/
│   │   └── closed/
│   └── test/
│       ├── open/
│       └── closed/
│
├── models/
│   └── eye_state_mobilenetv2_finetuned.h5
│
├── assets/
│   └── alarm.wav   
│
├── main.py
├── notebook_training.ipynb
└── README.md
```

---

# ## **🧠 Step 1 — Dataset Setup (Day 1)**

### **1.1 Download Dataset (CEW / MRL)**

* Download dataset from Kaggle or Google Drive.
* The dataset contains separate **open** and **closed** eye images.

### **1.2 Organise Dataset**

Create folders:

```
data/train/open
data/train/closed
data/test/open
data/test/closed
```

Split ~80% images into `train/` and 20% into `test/`.

### **1.3 Verify Data Load**

* Count images
* Print sample images
* Ensure both classes exist

---

# ## **🧠 Step 2 — Model Training (Day 2)**

Training is done in a Jupyter Notebook.

### **2.1 Load & Preprocess Data**

Use `tf.keras.utils.image_dataset_from_directory()`:

* `image_size=(224,224)`
* `label_mode='binary'`
* Apply `preprocess_input()` (MobileNetV2 normalization −1 to 1)

### **2.2 Build tf.data Pipeline**

Apply:

* `.shuffle()`
* `.batch()`
* `.prefetch()`

### **2.3 Load MobileNetV2 Backbone**

```python
base_model = MobileNetV2(include_top=False, weights='imagenet', input_shape=(224,224,3))
base_model.trainable = False
```

### **2.4 Add Custom Classification Layers**

```
GlobalAveragePooling2D → Dropout → Dense(128, ReLU) → Dropout → Dense(1, sigmoid)
```

This converts MobileNet features into open/closed eye predictions.

### **2.5 Train the Model**

```python
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(train_ds, validation_data=val_ds, epochs=5)
model.save("models/eye_state_mobilenetv2_finetuned.h5")
```

---

# ## **🧠 Step 3 — Model Evaluation (Day 2 / 3)**

* Test accuracy on test set
* Plot confusion matrix
* Visualize predictions
* Check failures (glasses, poor lighting)

---

# ## **🧠 Step 4 — Real-Time Drowsiness Detection (Day 3/4)**

This is done in **main.py**.

### **4.1 Start Webcam & Detect Faces**

* Use Haar cascade frontalface
* Resize frame to improve FPS

### **4.2 Track Persons using Centroid Matching**

Each person has:

```
{
 'bbox': ...,
 'centroid': ...,
 'closed_frames': ...,
 'blink_count': ...,
 'last_state': 'open'/'closed',
 'last_seen': time
}
```

The `match_faces()` function:

* Computes centroid of each detected face
* Matches with existing people using a threshold distance
* Ensures one person cannot be matched twice
* Fix applied: returning correct best_id

### **4.3 Eye Detection inside Face**

* Haar cascade eye detection
* Crop eye region
* Resize & preprocess
* Predict using the trained MobileNetV2 model

### **4.4 Blink & Drowsiness Logic**

```
If closed → closed_frames += 1
If open and closed_frames > 1 → blink_count += 1
If closed_frames > threshold → DROWSY alert
```

Recommended threshold: **25 frames** (adjust based on FPS).

### **4.5 Alarm Trigger**

If eyes closed too long:

* Display "DROWSY!"
* Play alarm sound 

---

# ## **🧠 Step 5 — Cleanup & User Controls (Day 4)**

* Remove people not seen for 2 seconds
* Show FPS
* Quit on **q** or **ESC**


---


# ## **🚀 How to Run**

### **1. Train your model (only once)**

Run the training notebook.

### **2. Make sure your directory looks like:**

```
models/eye_state_mobilenetv2_finetuned.h5
assets/alarm.wav
```

### **3. Run real-time script**

```
python main.py
```

Press:

* **q** → to quit
* **ESC** → alternate exit key

---

# ## **🎯 Final Output**

Real-time window showing:

* Face bounding box
* Open/Closed state
* Blink count
* Drowsy warning
* Alarm sound
* Stable PID-based multi-person tracking



