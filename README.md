# 🚗 SUV Car Purchasing Prediction

## 📌 Project Overview

This project builds a **Logistic Regression classification model** to
predict whether a customer will purchase an SUV car based on:

-   Age
-   Salary

The model is deployed using **Streamlit**, allowing real-time
interactive predictions through a clean web interface.

------------------------------------------------------------------------

## 🧠 Machine Learning Workflow

1.  Data Loading (`suv_data.csv`)
2.  Feature Selection (Age, Salary)
3.  Train-Test Split (75% train, 25% test)
4.  Feature Scaling using `StandardScaler`
5.  Model Training using `LogisticRegression`
6.  Model Evaluation (Accuracy)
7.  Deployment using Streamlit

------------------------------------------------------------------------

## 📊 Features Used

-   `Age` -- Customer's age
-   `Salary` -- Annual salary
-   `Purchased` -- Target variable (0 = No, 1 = Yes)

------------------------------------------------------------------------

## 🚀 Tech Stack

-   Python
-   Pandas
-   NumPy
-   Scikit-learn
-   Streamlit

------------------------------------------------------------------------

## 📈 Model Details

-   Algorithm: Logistic Regression\
-   Preprocessing: StandardScaler\
-   Evaluation Metric: Accuracy Score\
-   Output:
    -   Class Prediction (Purchase / Not Purchase)\
    -   Purchase Probability

------------------------------------------------------------------------

## ▶️ How to Run the Project

### 1️⃣ Install Dependencies

``` bash
pip install streamlit pandas numpy scikit-learn
```

### 2️⃣ Run the App

``` bash
streamlit run app.py
```

------------------------------------------------------------------------

## 📁 Project Structure

    SUV-Car-Purchasing-Prediction/
    │
    ├── app.py
    ├── suv_data.csv
    ├── suv_car.jpeg
    └── README.md

------------------------------------------------------------------------

## 🔮 Future Improvements

-   Add Decision Boundary Visualization\
-   Add Confusion Matrix\
-   Add ROC Curve\
-   Save model using Pickle\
-   Dockerize the application\
-   Deploy using FastAPI backend

------------------------------------------------------------------------

## 👨‍💻 Author

Hardik Gupta\
B.Tech Electronics Engineering (VLSI Design & Technology)\
Machine Learning & MLOps Enthusiast

------------------------------------------------------------------------

If you found this project helpful, consider giving it a ⭐ on GitHub.
