# 🛡️ Sentinel-AI: Real-Time Fraud Mitigation Engine

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![AWS](https://img.shields.io/badge/Cloud-AWS%20EC2-yellow.svg)](https://aws.amazon.com/ec2/)

### 📈 Business Impact
In the financial sector, undetected fraud leads to billions in annual losses. **Sentinel-AI** implements a **Cost-Sensitive Logistic Regression** model specifically engineered to maximize **"Fraud Recall"** (catching the thief) while ensuring a frictionless experience for legitimate customers.

---

### 🛠️ Key Engineering Features

* **Imbalanced Data Handling:** Leveraged `class_weight` balancing to address a high-skew **98:2** class distribution, ensuring the model prioritizes the minority (fraud) class.
* **Threshold Optimization:** Optimized the decision boundary from the default **0.5** to a precision-tuned **0.22**, resulting in a **35% increase** in fraud detection sensitivity.
* **Hyperparameter Pipeline:** Implemented an automated search using `RandomizedSearchCV` paired with `StratifiedKFold` cross-validation to guarantee model stability across diverse datasets.

---

### 🚀 Technical Stack
* **Language:** Python
* **Data Science:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (Logistic Regression)
* **Deployment:** AWS EC2 (Ubuntu), Docker
* **Serialization:** Joblib

---

### 📊 Model Performance Analysis
To balance security and user experience, we analyzed the **ROC Curve** to select a threshold that maximizes detection.



**Final Metrics:**
* **Accuracy:** 99%+ (Overall)
* **Recall (Fraud):** ~90% 
* **AUC Score:** 0.98



---

### ☁️ Deployment Architecture
The engine is serialized and hosted on an **AWS EC2** instance, providing an endpoint for real-time transaction scoring.



1.  **Training:** Developed in Jupyter/VS Code using Scikit-Learn pipelines.
2.  **Serialization:** Model compressed into `.pkl` format for lightweight cloud storage.
3.  **Production:** Deployed via SSH to an Ubuntu-based cloud server.