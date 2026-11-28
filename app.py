
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

# Page configuration
st.set_page_config(
    page_title="GradPath",
    page_icon="🎓",
    layout="wide"
)

# File paths
DATA_PATH = "GradPath_Cleaned.csv"
MODEL_PATH = "gradpath_artifacts.joblib"

FEATURES = ['gre_score', 'toefl_score', 'cgpa', 'research']
TARGET = 'chance_of_admit'

# Valid input limits
INPUT_LIMITS = {
    'gre_score': (260, 340),
    'toefl_score': (0, 120),
    'cgpa': (0.0, 10.0),
    'research': (0, 1)
}

# Load dataset and trained models
@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

try:
    df = load_data()
    artifacts = load_artifacts()

    model = artifacts['model']
    kmeans = artifacts['kmeans']
    scaler = artifacts['scaler']
    metrics = artifacts['metrics']

    if not all(col in df.columns for col in FEATURES + [TARGET]):
        st.error("Required columns are missing from the dataset.")
        st.stop()

except FileNotFoundError:
    st.error("Dataset or model artifact not found. Check your project folder.")
    st.stop()

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()

# Validate required data
if df[FEATURES + [TARGET]].isnull().any().any():
    st.error("Missing values found in required columns. Check the cleaned dataset.")
    st.stop()

# Predict applicant clusters
X = df[FEATURES]
df['Cluster'] = kmeans.predict(scaler.transform(X))

# Session state
if 'stage' not in st.session_state:
    st.session_state.stage = 0

if 'applicant' not in st.session_state:
    st.session_state.applicant = None

# Helper functions
def predict(values):
    row = pd.DataFrame([values], columns=FEATURES)
    return float(model.predict(row)[0])


def is_outside_training_range(values):
    outside = []

    for feature in FEATURES:
        value = values[feature]

        if value < df[feature].min() or value > df[feature].max():
            outside.append(feature)

    return outside


def display_prediction(value):
    if df[TARGET].min() >= 0 and df[TARGET].max() <= 1:
        return f"{value * 100:.2f}%"

    return f"{value:.4f}"


# Application heading
st.title("🎓 GradPath")
st.write("Graduate Admission Intelligence System")
st.caption(
    "Explore data, understand applicant groups, "
    "and estimate admission chances."
)

st.progress((st.session_state.stage + 1) / 5)

st.write(f"**Stage {st.session_state.stage + 1} of 5**")

st.divider()


# STAGE 1: DATASET EXPLORER
if st.session_state.stage == 0:

    st.header("1. Dataset Explorer")

    original_df = df.drop(columns=['Cluster'])

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", df.shape[0])
    col2.metric("Total Columns", original_df.shape[1])
    col3.metric("Duplicate Records", int(original_df.duplicated().sum()))

    st.subheader("Dataset Preview")
    st.dataframe(original_df, use_container_width=True)

    st.subheader("Data Types")

    st.dataframe(
        original_df.dtypes.astype(str).rename("Data Type"),
        use_container_width=True
    )

    st.subheader("Missing Values")

    st.dataframe(
        original_df.isnull().sum().rename("Missing Values"),
        use_container_width=True
    )

    st.subheader("Descriptive Statistics")
    st.dataframe(original_df.describe(), use_container_width=True)

    st.subheader("Outlier Review")

    outlier_counts = {}

    for col in FEATURES:

        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outlier_counts[col] = int(
            ((df[col] < lower) | (df[col] > upper)).sum()
        )

    st.dataframe(
        pd.Series(outlier_counts, name="Potential Outliers"),
        use_container_width=True
    )

    st.info(
        "Outlier flags are for review only. "
        "No records are automatically removed."
    )


# STAGE 2: ANALYTICAL INTELLIGENCE
elif st.session_state.stage == 1:

    st.header("2. Analytical Intelligence")

    st.subheader("Feature Distributions")

    # First row of graphs
    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots(figsize=(6, 3.5))

        ax.hist(df['gre_score'], bins=15, edgecolor='black')
        ax.set_title("GRE Score Distribution")
        ax.set_xlabel("GRE Score")
        ax.set_ylabel("Frequency")

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col2:

        fig, ax = plt.subplots(figsize=(6, 3.5))

        ax.hist(df['toefl_score'], bins=15, edgecolor='black')
        ax.set_title("TOEFL Score Distribution")
        ax.set_xlabel("TOEFL Score")
        ax.set_ylabel("Frequency")

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Second row of graphs
    col3, col4 = st.columns(2)

    with col3:

        fig, ax = plt.subplots(figsize=(6, 3.5))

        ax.hist(df['cgpa'], bins=15, edgecolor='black')
        ax.set_title("CGPA Distribution")
        ax.set_xlabel("CGPA")
        ax.set_ylabel("Frequency")

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col4:

        research_avg = df.groupby('research')[TARGET].mean()

        fig, ax = plt.subplots(figsize=(6, 3.5))

        ax.bar(
            ['No Research', 'Research'],
            research_avg.reindex([0, 1]).values,
            edgecolor='black'
        )

        ax.set_title("Research vs Average Chance of Admit")
        ax.set_xlabel("Research Experience")
        ax.set_ylabel("Average Chance of Admit")

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


# STAGE 3: APPLICANT INTELLIGENCE
elif st.session_state.stage == 2:

    st.header("3. Applicant Intelligence")

    st.write(
        "K-Means groups applicants using the four approved input features."
    )

    cluster_sizes = df['Cluster'].value_counts().sort_index()

    st.subheader("Applicant Group Sizes")

    # Static Matplotlib chart
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        cluster_sizes.index.astype(str),
        cluster_sizes.values,
        edgecolor='black'
    )

    ax.set_xlabel("Applicant Cluster")
    ax.set_ylabel("Number of Applicants")
    ax.set_title("Distribution of Applicants Across Clusters")

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.subheader("Cluster Profiles")

    cluster_profiles = df.groupby('Cluster')[FEATURES].mean()

    st.dataframe(cluster_profiles, use_container_width=True)

    st.caption(
        "Cluster numbers are group identifiers, not rankings. "
        "Interpret each group using its actual average profile."
    )


# STAGE 4: APPLICANT ASSESSMENT
elif st.session_state.stage == 3:

    st.header("4. Applicant Assessment")

    st.write("Enter the applicant's academic details.")

    st.info(
        "You can enter values within the valid scoring limits. "
        "Values outside the training dataset's observed range "
        "will receive an extrapolation warning."
    )

    with st.form("applicant_form"):

        gre = st.number_input(
            "GRE Score",
            min_value=260,
            max_value=340,
            value=320,
            step=1
        )

        toefl = st.number_input(
            "TOEFL Score",
            min_value=0,
            max_value=120,
            value=110,
            step=1
        )

        cgpa = st.number_input(
            "CGPA",
            min_value=0.0,
            max_value=10.0,
            value=8.0,
            step=0.01
        )

        research = st.selectbox(
            "Research Experience",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        submitted = st.form_submit_button(
            "Predict Chance of Admit"
        )

    if submitted:

        applicant = {
            'gre_score': gre,
            'toefl_score': toefl,
            'cgpa': cgpa,
            'research': research
        }

        prediction = predict(applicant)

        st.session_state.applicant = applicant
        st.session_state.prediction = prediction

    if st.session_state.applicant is not None:

        st.subheader("Prediction Result")

        prediction = st.session_state.prediction

        st.metric(
            "Model-estimated Chance of Admit",
            display_prediction(prediction)
        )

        st.write("Applicant Details")

        st.dataframe(
            pd.DataFrame([st.session_state.applicant]),
            use_container_width=True
        )

        outside = is_outside_training_range(
            st.session_state.applicant
        )

        if outside:

            st.warning(
                "The following inputs are outside the training "
                "dataset's observed range: "
                + ", ".join(outside)
                + ". This prediction involves extrapolation "
                "and may be less reliable."
            )

        st.warning(
            "This is an estimate from historical data, "
            "not a guarantee of admission."
        )

    st.subheader("Model Evaluation")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("MAE", f"{metrics['MAE']:.4f}")
    c2.metric("MSE", f"{metrics['MSE']:.4f}")
    c3.metric("RMSE", f"{metrics['RMSE']:.4f}")
    c4.metric("R² Score", f"{metrics['R2']:.4f}")


# STAGE 5: DECISION INTELLIGENCE
elif st.session_state.stage == 4:

    st.header("5. Decision Intelligence")

    if st.session_state.applicant is None:

        st.info(
            "Complete Applicant Assessment first "
            "to use Decision Intelligence."
        )

    else:

        # Always use the latest submitted Stage 4 profile
        original = st.session_state.applicant.copy()

        original_prediction = st.session_state.prediction

        # Helper function
        def format_change(value):

            if df[TARGET].min() >= 0 and df[TARGET].max() <= 1:
                return f"{value * 100:+.2f} percentage points"

            return f"{value:+.4f}"

        def format_value(feature, value):

            if feature == 'research':
                return "Yes" if value == 1 else "No"

            return value

        # ORIGINAL PROFILE
        st.subheader("1. Current Applicant Profile")

        profile_col1, profile_col2, profile_col3, profile_col4 = st.columns(4)

        profile_col1.metric("GRE", original['gre_score'])
        profile_col2.metric("TOEFL", original['toefl_score'])
        profile_col3.metric("CGPA", original['cgpa'])
        profile_col4.metric(
            "Research",
            "Yes" if original['research'] == 1 else "No"
        )

        st.metric(
            "Current Predicted Chance of Admit",
            display_prediction(original_prediction)
        )

        st.divider()

        # INDIVIDUAL WHAT-IF ANALYSIS
        st.subheader("2. Individual What-if Analysis")

        st.write(
            "Change one attribute at a time. "
            "The remaining three attributes will stay at their "
            "latest Stage 4 values."
        )

        col1, col2 = st.columns(2)

        with col1:

            gre_new = st.number_input(
                "Modified GRE Score",
                min_value=260,
                max_value=340,
                value=int(original['gre_score']),
                step=1,
                key="stage5_gre"
            )

            toefl_new = st.number_input(
                "Modified TOEFL Score",
                min_value=0,
                max_value=120,
                value=int(original['toefl_score']),
                step=1,
                key="stage5_toefl"
            )

        with col2:

            cgpa_new = st.number_input(
                "Modified CGPA",
                min_value=0.0,
                max_value=10.0,
                value=float(original['cgpa']),
                step=0.01,
                key="stage5_cgpa"
            )

            research_new = st.selectbox(
                "Modified Research Experience",
                options=[0, 1],
                index=int(original['research']),
                format_func=lambda x: "Yes" if x == 1 else "No",
                key="stage5_research"
            )

        modified_values = {
            'gre_score': gre_new,
            'toefl_score': toefl_new,
            'cgpa': cgpa_new,
            'research': research_new
        }

        # Predict each attribute independently
        comparison_rows = []
        graph_labels = []
        graph_changes = []

        for feature in FEATURES:

            test_profile = original.copy()

            test_profile[feature] = modified_values[feature]

            new_prediction = predict(test_profile)

            difference = new_prediction - original_prediction

            comparison_rows.append({
                "Attribute": feature.replace('_', ' ').title(),
                "Original Value": format_value(
                    feature, original[feature]
                ),
                "Modified Value": format_value(
                    feature, modified_values[feature]
                ),
                "Original Prediction": display_prediction(
                    original_prediction
                ),
                "Modified Prediction": display_prediction(
                    new_prediction
                ),
                "Prediction Change": format_change(difference)
            })

            graph_labels.append(
                feature.replace('_', ' ').title()
            )

            graph_changes.append(
                difference * 100
                if df[TARGET].min() >= 0 and df[TARGET].max() <= 1
                else difference
            )

        st.subheader("Individual Attribute Comparisons")

        comparison_df = pd.DataFrame(comparison_rows)

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        # COMPACT GRAPH
        st.subheader("3. Individual Prediction Changes")

        fig, ax = plt.subplots(figsize=(5, 2.5))

        ax.barh(graph_labels, graph_changes)

        ax.axvline(0, linestyle='--', linewidth=1)

        ax.set_xlabel(
            "Change in Percentage Points"
            if df[TARGET].min() >= 0 and df[TARGET].max() <= 1
            else "Change in Prediction"
        )

        ax.set_title("Effect of Individual Input Changes")

        fig.tight_layout()

        st.pyplot(fig, use_container_width=False)

        plt.close(fig)

        # COMBINED WHAT-IF ANALYSIS
        st.divider()

        st.subheader("4. Combined Profile Comparison")

        combined_prediction = predict(modified_values)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Original Prediction",
            display_prediction(original_prediction)
        )

        col2.metric(
            "Modified Prediction",
            display_prediction(combined_prediction)
        )

        combined_difference = (
            combined_prediction - original_prediction
        )

        col3.metric(
            "Overall Change",
            format_change(combined_difference)
        )

        combined_comparison = pd.DataFrame({
            "Attribute": [
                "GRE Score",
                "TOEFL Score",
                "CGPA",
                "Research"
            ],
            "Original": [
                format_value(f, original[f])
                for f in FEATURES
            ],
            "Modified": [
                format_value(f, modified_values[f])
                for f in FEATURES
            ]
        })

        st.dataframe(
            combined_comparison,
            use_container_width=True,
            hide_index=True
        )

        # Combined comparison graph
        fig, ax = plt.subplots(figsize=(5, 2.5))

        ax.bar(
            ["Original Profile", "Modified Profile"],
            [original_prediction, combined_prediction],
            edgecolor='black'
        )

        ax.set_ylabel("Predicted Chance of Admit")

        ax.set_title("Overall Before-and-After Comparison")

        fig.tight_layout()

        st.pyplot(fig, use_container_width=False)

        plt.close(fig)

        st.caption(
            "The combined prediction changes all four inputs together. "
            "It is calculated separately from the individual experiments."
        )

        # SENSITIVITY ANALYSIS
        st.divider()

        st.subheader("5. Sensitivity Analysis")

        st.write(
            "Observe how the prediction changes when one attribute "
            "varies while the other three remain at their latest "
            "Stage 4 values."
        )

        feature = st.selectbox(
            "Choose an attribute",
            FEATURES,
            format_func=lambda x: x.replace('_', ' ').title(),
            key="stage5_sensitivity"
        )

        if feature == 'research':

            values = [0, 1]

        else:

            low = float(df[feature].min())
            high = float(df[feature].max())

            values = np.linspace(low, high, 30)

        sensitivity_predictions = []

        for value in values:

            test_profile = original.copy()

            test_profile[feature] = value

            sensitivity_predictions.append(
                predict(test_profile)
            )

        fig, ax = plt.subplots(figsize=(5, 2.5))

        ax.plot(
            values,
            sensitivity_predictions,
            marker='o' if feature == 'research' else None
        )

        ax.axvline(
            original[feature],
            linestyle='--',
            label='Current Applicant Value'
        )

        ax.set_xlabel(feature.replace('_', ' ').title())

        ax.set_ylabel("Predicted Chance of Admit")

        ax.set_title(
            f"Sensitivity of Prediction to {feature.replace('_', ' ').title()}"
        )

        ax.legend()

        fig.tight_layout()

        st.pyplot(fig, use_container_width=False)

        plt.close(fig)

        # EXTRAPOLATION WARNINGS
        outside = is_outside_training_range(modified_values)

        if outside:

            st.warning(
                "These modified inputs are outside the observed "
                "training-data range: "
                + ", ".join(outside)
                + ". Predictions may be less reliable."
            )

        st.warning(
            "All results are model-based estimates. They show how "
            "the trained regression model responds to changed inputs. "
            "They do not establish causation or guarantee admission."
        )

# NAVIGATION
st.divider()

col1, col2, col3 = st.columns([1, 2, 1])

with col1:

    if st.session_state.stage > 0:

        if st.button("← Previous"):

            st.session_state.stage -= 1
            st.rerun()

with col3:

    if st.session_state.stage < 4:

        if st.button("Next →"):

            st.session_state.stage += 1
            st.rerun()
