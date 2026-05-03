# DL-ANN-Optimization-Loss-Breast-Cancer
Deep Learning Optimization
<br>
Author-Dr. Soumya R Mishra
<br>
# 🧠 Breast Cancer Classification using Neural Networks

This project builds a **binary classification model** using a neural network to predict whether a tumor is **malignant or benign** based on medical features.

---
<br>
## 📌 Dataset

* Source: `sklearn.datasets.load_breast_cancer`
* Features: 30 numerical attributes
* Target:

  * `0` → Malignant
  * `1` → Benign

---
<br>
## ⚙️ Tech Stack

* Python
* NumPy
* Matplotlib
* Scikit-learn
* TensorFlow / Keras

---
<br>
## 🚀 Model Overview

* Input Layer: 30 features
* Hidden Layers:

  * Dense (32 neurons, ReLU)
  * Dropout (0.3)
  * Dense (16 neurons, ReLU)
* Output Layer:

  * Dense (1 neuron, Sigmoid)

---
<br>
## 🧪 Training Details

* Optimizer: Adam
* Loss Function: Binary Crossentropy
* Batch Size: 16
* Epochs: Up to 50 (Early Stopping applied)
* Validation Split: 20%

---
<br>
## 📊 Visualizations

### 1. Training Accuracy Curve

![alt text](image.png)

**Insight:**

* If training and validation curves rise together → good learning
* If they diverge → overfitting

---
<br>
### 2. Training Loss Curve

![alt text](image-1.png)

**Insight:**

* Decreasing loss = learning
* Increasing validation loss = overfitting

---
<br>
### 3. Confusion Matrix

![alt text](image-2.png)

Breakdown of predictions:

|                  | Predicted Benign | Predicted Malignant |
| ---------------- | ---------------- | ------------------- |
| Actual Benign    | True Positive    | False Negative      |
| Actual Malignant | False Positive   | True Negative       |

**Insight:**

* Helps identify types of errors
* Critical for medical decision-making

---
<br>
### 4. ROC Curve (Receiver Operating Characteristic)

![alt text](image-3.png)

* Plots:

  * True Positive Rate (TPR)
  * False Positive Rate (FPR)

**AUC (Area Under Curve):**

* 1.0 → Perfect model
* 0.5 → Random guessing

**Insight:**

* Higher AUC = better classification performance

---
<br>
## 📈 Example Output

```
Test Accuracy: ~0.97
AUC Score: ~0.99
```

---
<br>
## ▶️ How to Run

### 1. Install dependencies

```bash
pip install numpy matplotlib scikit-learn tensorflow
```

### 2. Run the script

```bash
python your_script_name.py
```

---
<br>
## 📁 Project Structure

```
├── model.py
├── README.md
```

---
<br>
## 💡 Key Learnings

* Proper scaling prevents training instability
* EarlyStopping avoids overfitting
* Visualization is essential for model evaluation
* ROC & confusion matrix give deeper insights than accuracy

---
<br>
## 🔥 Future Improvements

* Add Precision, Recall, F1-score
* Use Cross-validation
* Compare with Logistic Regression
* Hyperparameter tuning
* Deploy model with a web interface

---
<br>
## 🤝 Contributing

Pull requests are welcome. For major changes, open an issue first.

---
<br>
## 📜 License

This project is open-source and available under the MIT License.
