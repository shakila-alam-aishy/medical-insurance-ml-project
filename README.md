# 🏥 Medical Insurance Cost Prediction

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Gradio](https://img.shields.io/badge/Gradio-Deployment-yellow)
![Status](https://img.shields.io/badge/Status-Deployed-brightgreen)

An end-to-end Machine Learning project that predicts medical insurance charges based on demographic and health-related attributes.

This project covers:
- Data preprocessing  
- Feature engineering  
- Model training & hyperparameter tuning  
- Cross-validation  
- Model evaluation  
- Deployment using Gradio on Hugging Face Spaces  

---

## 🚀 Live Demo

🔗 **Hugging Face App:**  
https://huggingface.co/spaces/shakilaalam100/medical-insurance-cost-predictor  

🔗 **GitHub Repository:**  
https://github.com/shakila-alam-aishy/medical-insurance-ml-project  

---

## 🖥️ Application Preview

![Medical Insurance App](app_preview.png)

---

## 📌 Problem Statement

The objective of this project is to build a regression model that accurately predicts individual medical insurance costs using features such as:

- Age  
- Sex  
- BMI  
- Number of Children  
- Smoker Status  
- Region  

**Target Variable:**  
- Charges (Medical Insurance Cost)

---

## 📊 Dataset Information

- Total Records: **1338**
- Total Features: **7**
- Type: Structured tabular dataset
- Task Type: Regression

---

## ⚙️ Feature Engineering

To improve model performance, a new interaction feature was created:

```
age_bmi_interaction = age × bmi
```

This feature captures the combined health risk effect of age and BMI.

---

## 🔄 Machine Learning Pipeline

A complete Scikit-learn Pipeline was implemented.

### 1️⃣ Data Splitting
- Train-Test Split (80-20)
- Random State = 42

### 2️⃣ Preprocessing (ColumnTransformer)
- StandardScaler → Numerical features  
- OneHotEncoder (drop="first") → Categorical features  

### 3️⃣ Model
- Ridge Regression

### 4️⃣ Cross Validation
- 5-Fold Cross Validation  
- Evaluation Metric: R² Score  

### 5️⃣ Hyperparameter Tuning
- GridSearchCV  
- Alpha values tested: [0.01, 0.1, 1, 10, 100]

---

## 🧠 Why Ridge Regression?

Ridge Regression was selected because:

- It reduces overfitting using L2 regularization  
- It handles multicollinearity effectively  
- It improves generalization performance  
- It performs well on structured regression datasets  

---

## 📈 Cross Validation Results

R² Scores from 5-Fold Cross Validation:

```
[0.7158, 0.8014, 0.7221, 0.6587, 0.7658]
```

- **Mean R²:** 0.7328  
- **Standard Deviation:** 0.0483  

These results indicate stable and consistent model performance across folds.

---

## 📊 Model Evaluation (Test Data)

Final tuned Ridge Regression model achieved:

- **MAE:** 4198.39  
- **MSE:** 33,757,197.94  
- **RMSE:** 5810.09  
- **R² Score:** 0.7826  

The model explains approximately **78% of the variance** in insurance charges, demonstrating strong generalization capability.

---

## 📌 Key Influencing Factors

Based on model behavior:

- Smoking status has the strongest impact on insurance cost  
- Age significantly influences charges  
- BMI contributes notably to cost variation  
- Interaction feature (age × bmi) improves prediction quality  

---

## 📂 Project Structure

```
medical-insurance-ml-project/
│
├── .gitignore
├── app.py
├── app_preview.png
├── insurance.csv
├── insurance_model.pkl
├── requirements.txt
├── train.py
└── README.md
```

---

## ▶️ How to Run Locally

### 1️⃣ Clone the repository

```
git clone https://github.com/shakila-alam-aishy/medical-insurance-ml-project.git
cd medical-insurance-ml-project
```

### 2️⃣ Create virtual environment

```
python -m venv venv
```

Activate:

**Windows**
```
venv\Scripts\activate
```

**Mac/Linux**
```
source venv/bin/activate
```

### 3️⃣ Install dependencies

```
pip install -r requirements.txt
```

### 4️⃣ Train the model

```
python train.py
```

### 5️⃣ Run the application

```
python app.py
```

---

## 🚀 Deployment

The trained model was deployed using:

- Gradio  
- Hugging Face Spaces  

The web application allows users to input personal information and instantly receive predicted medical insurance charges.

---

## 🛠 Tech Stack

- Python  
- Pandas  
- NumPy  
- Scikit-learn  
- Gradio  
- Hugging Face Spaces  

---

## 💡 Key Highlights

✔ End-to-End ML Pipeline  
✔ Feature Engineering  
✔ Cross Validation  
✔ Hyperparameter Tuning  
✔ Deployment-Ready Web Application  
✔ Real-World Healthcare Use Case  

---

## 📌 Future Improvements

- Compare multiple regression models (Linear, Random Forest, XGBoost)  
- Add feature importance visualization  
- Docker containerization  
- CI/CD integration  
- Model monitoring  

---

## 👩‍💻 Author

**Shakila Alam Aishy**  
CSE Undergraduate | AI & Machine Learning Enthusiast  

---

⭐ If you found this project helpful, consider giving it a star!
