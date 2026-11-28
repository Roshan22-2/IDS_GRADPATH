# IDS_GRADPATH
Prediction of getting a university seat based on the dataset values
# 🎓 GradPath – Graduate Admission Intelligence System

**GradPath** is a Machine Learning-based Graduate Admission Intelligence System designed to estimate a student's chances of admission to a university based on their academic profile.

The project uses historical graduate admission data to explore applicant characteristics, identify applicant groups, predict admission chances, and analyze how changes in individual academic attributes can influence predicted outcomes.

The system combines Machine Learning, data analysis, statistical evaluation, and interactive visualization through a Streamlit web application.

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Objectives](#-objectives)
3. [Key Features](#-key-features)
4. [Dataset Description](#-dataset-description)
5. [Project Workflow](#-project-workflow)
6. [Machine Learning Methodology](#-machine-learning-methodology)
7. [Model Evaluation](#-model-evaluation)
8. [Decision Intelligence](#-decision-intelligence)
9. [Technologies Used](#-technologies-used)
10. [Project Structure](#-project-structure)
11. [Installation and Setup](#-installation-and-setup)
12. [Running the Application](#-running-the-application)
13. [Limitations](#-limitations)
14. [Future Enhancements](#-future-enhancements)

---

## 🎯 Project Overview

Graduate admission decisions depend on several academic and research-related factors. Understanding how these factors influence admission outcomes can help applicants make more informed academic decisions.

GradPath addresses this problem by developing a predictive system that analyzes historical admission records and estimates the admission probability for a given applicant profile.

Instead of providing only a prediction, GradPath also allows users to explore the dataset, understand applicant clusters, evaluate model performance, and experiment with different academic profiles.

The application is organized into five stages, providing a structured journey from data exploration to decision-making.

## 🎯 Objectives

- Analyze historical graduate admission data.
- Understand the relationship between academic attributes and admission chances.
- Identify groups of applicants with similar academic characteristics.
- Develop a Machine Learning model for admission prediction.
- Evaluate prediction performance using appropriate regression metrics.
- Provide an interactive interface for applicant assessment.
- Analyze how individual and combined changes in academic attributes affect predicted admission chances.

## 🚀 Key Features

### 1. Dataset Explorer
- Explore the cleaned admission dataset.
- View dataset dimensions and data types.
- Identify duplicate records and missing values.
- Generate descriptive statistics.
- Examine potential outliers using the Interquartile Range (IQR) method.
- Visualize relationships and distributions within the dataset.

### 2. Applicant Clustering
- Group applicants based on academic characteristics.
- Use K-Means clustering to identify similar applicant profiles.
- Apply feature scaling before clustering.
- Explore differences between applicant groups.

### 3. Applicant Assessment
- Enter academic details through an interactive interface.
- Provide GRE score, TOEFL score, CGPA, and research experience.
- Generate an estimated admission prediction.
- Examine the model's evaluation metrics.

### 4. Decision Intelligence
- Compare original and modified applicant profiles.
- Examine the individual effect of changing each attribute.
- Perform combined what-if analysis.
- Visualize prediction differences.
- Conduct sensitivity analysis to understand how predictions change when an individual feature varies.

### 5. Interactive Visualization
- Present data and model insights through an interactive dashboard.
- Display charts, tables, and prediction comparisons.
- Provide a structured five-stage user experience.

## 📊 Dataset Description

GradPath uses the Graduate Admissions dataset.

The repository contains both the original dataset and the cleaned dataset.

**Dataset files:**
- `Admission_Predict_Ver1.1.csv` – Original dataset.
- `GradPath_Cleaned.csv` – Preprocessed dataset used by the application.

### Important Attributes

| Attribute | Description |
|---|---|
| GRE Score | Graduate Record Examination score |
| TOEFL Score | Test of English as a Foreign Language score |
| CGPA | Undergraduate academic performance |
| Research | Indicates whether the applicant has research experience |
| Chance of Admit | Historical admission probability |

### Model Input Features

The prediction model uses the following four features:

1. `gre_score`
2. `toefl_score`
3. `cgpa`
4. `research`

**Target Variable:** `chance_of_admit`

## 🔄 Project Workflow

The project follows a structured Machine Learning pipeline.

```text
          Original Dataset
                 |
                 v
         Data Preprocessing
                 |
                 v
          Cleaned Dataset
                 |
          +------+------+
          |             |
          v             v
     Model Training   Clustering
          |             |
          v             v
     Model Evaluation  K-Means
          |             |
          +------+------+
                 |
                 v
        Saved Model Artifacts
                 |
                 v
        Streamlit Application
                 |
          +------+------+
          |             |
          v             v
    Applicant       Decision
    Assessment     Intelligence
          |             |
          v             v
    Admission      What-if Analysis
    Prediction     and Sensitivity
```

## 🧠 Machine Learning Methodology

### Data Preprocessing

The original dataset is processed before being used for model development.

The preprocessing workflow is documented in `preprocess.ipynb`.

The cleaned dataset is stored as `GradPath_Cleaned.csv`.

### Model Development

The model development process is documented in `model.ipynb`.

The project uses the following input features:

- GRE Score
- TOEFL Score
- CGPA
- Research Experience

The target variable is `chance_of_admit`.

The trained prediction model and supporting components are saved as serialized artifacts for reuse by the application.

### Applicant Clustering

GradPath also uses K-Means clustering to identify groups of applicants with similar academic profiles.

The clustering workflow uses:
- Feature scaling.
- K-Means clustering.
- Cluster prediction for applicant records.

This provides an additional perspective on applicant similarities beyond individual admission predictions.

### Model Artifacts

The application loads its saved components from `gradpath_artifacts.joblib`, including:

- Trained prediction model.
- K-Means clustering model.
- Feature scaler.
- Model evaluation metrics.

## 📈 Model Evaluation

The prediction model is evaluated using four regression metrics.

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error measures the average absolute prediction error. |
| MSE | Mean Squared Error calculates the average squared prediction error. |
| RMSE | Root Mean Squared Error represents prediction error in the target variable's original scale. |
| R² Score | Measures how well the model explains the variation in the target variable. |

The evaluation results are displayed in the Applicant Assessment stage of the application.

The metrics are loaded from the saved model artifacts rather than being manually entered into the dashboard.

## 💡 Decision Intelligence

One of the important components of GradPath is its what-if analysis capability.

It allows applicants to understand how modifying their academic profile can influence the model's prediction.

### Individual Attribute Analysis

The system modifies one attribute at a time while keeping the remaining attributes unchanged.

For example:
- Increasing GRE score.
- Modifying TOEFL score.
- Improving CGPA.
- Changing research experience.

The system compares the original prediction with the modified prediction.

### Combined Profile Analysis

Multiple attributes can be modified simultaneously to examine their combined effect on the predicted admission chance.

### Sensitivity Analysis

Sensitivity analysis examines how the prediction changes when one selected attribute varies across a range of values while other attributes remain fixed.

This helps users understand the model's response to different applicant profiles.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine Learning and clustering |
| Matplotlib | Data visualization |
| Joblib | Model serialization and loading |
| Streamlit | Interactive web application |
| Jupyter Notebook | Data preprocessing and model development |

## 📁 Project Structure

```text
IDS_GRADPATH/
│
├── Admission_Predict_Ver1.1.csv
│
├── GradPath_Cleaned.csv
│
├── preprocess.ipynb
│
├── model.ipynb
│
├── app.py
│
├── gradpath_artifacts.joblib
│
├── gradpath_model.pkl
│
├── README.md
│
└── gradpath_env/
```

### File Descriptions

| File | Description |
|---|---|
| `Admission_Predict_Ver1.1.csv` | Original admission dataset |
| `GradPath_Cleaned.csv` | Cleaned dataset used by the application |
| `preprocess.ipynb` | Data preprocessing workflow |
| `model.ipynb` | Model development and evaluation workflow |
| `app.py` | Main Streamlit application |
| `gradpath_artifacts.joblib` | Saved model, scaler, clustering model, and evaluation metrics |
| `gradpath_model.pkl` | Additional serialized model artifact |
| `README.md` | Project documentation |
| `gradpath_env/` | Local Python virtual environment |

## ⚙️ Installation and Setup

### Prerequisites

Make sure the following are installed:

- Python 3.10 or later
- Git
- Visual Studio Code (recommended)

### Step 1: Clone the Repository

```bash
git clone https://github.com/Roshan22-2/IDS_GRADPATH.git
```

### Step 2: Navigate to the Project Directory

```bash
cd IDS_GRADPATH
```

### Step 3: Create a Virtual Environment

```bash
python -m venv gradpath_env
```

### Step 4: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\gradpath_env\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
gradpath_env\Scripts\activate.bat
```

### Step 5: Install Dependencies

```bash
python -m pip install streamlit pandas numpy matplotlib scikit-learn joblib
```

## ▶️ Running the Application

After installing the required dependencies, execute:

```bash
streamlit run app.py
```

Streamlit will start a local development server and provide a URL, usually:

```text
http://localhost:8501
```

Open the URL in your browser to access the GradPath application.

**Important:** Ensure that `GradPath_Cleaned.csv` and `gradpath_artifacts.joblib` are available in the project root directory before running the application.

## ⚠️ Limitations

- Predictions are based on historical admission data.
- The dataset contains a limited number of applicant attributes.
- Actual university admission decisions depend on additional factors that may not be represented in the dataset.
- Predictions outside the observed training-data range may be less reliable.
- A predicted admission chance is an estimate, not a guarantee of admission.

## 🔮 Future Enhancements

- Incorporate additional academic and extracurricular attributes.
- Explore advanced Machine Learning algorithms.
- Improve model generalization using larger and more diverse datasets.
- Introduce explainable AI techniques to provide deeper insights into prediction behavior.
- Support comparisons across different universities and admission requirements.
- Develop more comprehensive applicant recommendation capabilities.

---

## 👨‍💻 Contributors

**Project:** GradPath – Graduate Admission Intelligence System

**Repository:** [IDS_GRADPATH](https://github.com/Roshan22-2/IDS_GRADPATH)

**Developed as part of:** Introduction to Data Science (IDS) Project

---

## 📜 Disclaimer

GradPath is an academic Machine Learning project developed for educational and analytical purposes. Its predictions are based on historical data and should not be treated as official university admission decisions.

**GradPath – Turning Academic Data into Admission Insights.**