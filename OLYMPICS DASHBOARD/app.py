import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Olympics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🏅 Olympics Data Dashboard")
st.markdown("""
Explore historical Olympic data (1896–2016):  
- Medal tally by country  
- Athlete statistics  
- Trends over time  
""")

@st.cache_data
def load_data():
    athletes_df = pd.read_csv("athlete_events.csv")
    noc_df = pd.read_csv("noc_regions.csv")
    olympics_df = athletes_df.merge(noc_df, how="left", on="NOC")
    return olympics_df

olympics_df = load_data()
st.success("✅ Data loaded successfully!")

st.sidebar.header("Filters & Options")

years = sorted(olympics_df['Year'].unique())
countries = sorted(olympics_df['region'].dropna().unique())
sports = sorted(olympics_df['Sport'].unique())
medal_options = ['All', 'Gold', 'Silver', 'Bronze']

selected_years = st.sidebar.multiselect("Select Year(s)", years, default=[max(years), max(years)-4])
selected_countries = st.sidebar.multiselect("Select Country/Countries", countries, default=countries[:5])
selected_sports = st.sidebar.multiselect("Select Sport(s)", sports, default=sports[:5])
selected_medal = st.sidebar.radio("Select Medal Type", medal_options)

show_overall = st.sidebar.checkbox("🌍 Show Overall Analysis (Ignore Filters)")

filtered_df = olympics_df.copy()
if not show_overall:
    filtered_df = filtered_df[
        (filtered_df['Year'].isin(selected_years)) &
        (filtered_df['region'].isin(selected_countries)) &
        (filtered_df['Sport'].isin(selected_sports))
    ]
    if selected_medal != 'All':
        filtered_df = filtered_df[filtered_df['Medal'] == selected_medal]

if show_overall:
    st.header("🌍 Overall Olympic Analysis")

    medals_df = olympics_df[olympics_df['Medal'].notna()]
    overall_tally = medals_df.groupby('region')['Medal'].value_counts().unstack(fill_value=0)
    overall_tally['Total'] = overall_tally.sum(axis=1)
    overall_tally = overall_tally.sort_values('Total', ascending=False).reset_index()

    st.subheader("🏆 Overall Medal Tally (Top 20 Countries)")
    st.dataframe(overall_tally.head(20))

    csv_overall = overall_tally.to_csv(index=False)
    st.download_button(
        label="📥 Download Overall Medal Tally as CSV",
        data=csv_overall,
        file_name='overall_medal_tally.csv',
        mime='text/csv'
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Athletes", olympics_df['ID'].nunique())
    col2.metric("Total Events", olympics_df['Event'].nunique())
    col3.metric("Total Medals", olympics_df['Medal'].notna().sum())

else:
    st.header("📊 Filtered Olympic Analysis")

    st.subheader("Filtered Data Preview")
    st.dataframe(filtered_df.head(50))

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Athletes", filtered_df['ID'].nunique())
    col2.metric("Total Events", filtered_df['Event'].nunique())
    col3.metric("Total Medals", filtered_df['Medal'].notna().sum())

st.subheader("🏅 Top Athletes by Country")
athlete_country = st.selectbox("Select Country for Athletes", ["Overall"] + countries, index=0)
athletes_df = olympics_df if athlete_country == "Overall" else olympics_df[olympics_df['region'] == athlete_country]
top_athletes = athletes_df[athletes_df['Medal'].notna()] \
    .groupby('Name')['Medal'].count().sort_values(ascending=False).head(10).reset_index()
top_athletes.rename(columns={'Medal': 'Total Medals'}, inplace=True)
st.table(top_athletes)

st.subheader("🥇 Top Sports by Country")
sports_country = st.selectbox("Select Country for Sports", ["Overall"] + countries, index=0)
sports_df = olympics_df if sports_country == "Overall" else olympics_df[olympics_df['region'] == sports_country]
top_sports = sports_df[sports_df['Medal'].notna()] \
    .groupby('Sport')['Medal'].count().sort_values(ascending=False).head(10).reset_index()
top_sports.rename(columns={'Medal': 'Total Medals'}, inplace=True)
fig_sports = px.bar(
    top_sports,
    x='Total Medals',
    y='Sport',
    orientation='h',
    text='Total Medals',
    title=f"Top Sports - {sports_country}"
)
fig_sports.update_traces(textposition='outside')
st.plotly_chart(fig_sports, use_container_width=True)

st.subheader("📈 Medals Over Time by Country")
country_time = st.selectbox("Select Country for Medal Trend", countries, index=0)
country_medals = olympics_df[(olympics_df['region'] == country_time) & (olympics_df['Medal'].notna())]
medals_over_time = country_medals.groupby('Year')['Medal'].count().reset_index()
fig_time = px.line(
    medals_over_time,
    x='Year',
    y='Medal',
    markers=True,
    title=f"{country_time} Medal Count Over the Years"
)
st.plotly_chart(fig_time, use_container_width=True)

st.subheader("🚻 Gender Participation Over Years")
gender_trend = olympics_df.groupby(['Year', 'Sex'])['ID'].count().unstack()
fig_gender = px.line(
    gender_trend,
    x=gender_trend.index,
    y=['F', 'M'],
    labels={'value': 'Number of Athletes', 'variable': 'Gender'},
    title='Olympic Athletes Participation by Gender'
)
st.plotly_chart(fig_gender, use_container_width=True)

st.subheader("🔥 Sport Specialization Heatmap by Country")
heat_country = st.selectbox("Select Country for Heatmap", countries, index=0, key="heatmap_country")
country_sports = olympics_df[(olympics_df['region'] == heat_country) & (olympics_df['Medal'].notna())]
sports_heatmap = country_sports.groupby(['Sport', 'Medal'])['ID'].count().unstack(fill_value=0)

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(sports_heatmap, annot=True, fmt='d', cmap='YlGnBu', ax=ax)
plt.title(f'{heat_country} - Medal Distribution Across Sports')
st.pyplot(fig)

st.subheader("⚖️ Medal Ratio by Gender")
gender_country = st.selectbox("Select Country for Gender Ratio", countries, index=0, key="gender_country")
gender_medals = olympics_df[(olympics_df['region'] == gender_country) & (olympics_df['Medal'].notna())]
gender_count = gender_medals['Sex'].value_counts().reset_index()
gender_count.columns = ['Gender', 'Medals']

fig_gender_ratio =
# --------------------------
st.subheader("🚻 Gender Participation Over Years")
gender_trend = olympics_df.groupby(['Year', 'Sex'])['ID'].count().unstack()
fig_gender = px.line(
    gender_trend,
    x=gender_trend.index,
    y=['F', 'M'],
    labels={'value': 'Number of Athletes', 'variable': 'Gender'},
    title='Olympic Athletes Participation by Gender'
)
st.plotly_chart(fig_gender, use_container_width=True)

# --------------------------
# Sport Specialization Heatmap by Country
# --------------------------
st.subheader("🔥 Sport Specialization Heatmap by Country")
heat_country = st.selectbox("Select Country for Heatmap", countries, index=0, key="heatmap_country")
country_sports = olympics_df[(olympics_df['region'] == heat_country) & (olympics_df['Medal'].notna())]
sports_heatmap = country_sports.groupby(['Sport', 'Medal'])['ID'].count().unstack(fill_value=0)

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(sports_heatmap, annot=True, fmt='d', cmap='YlGnBu', ax=ax)
plt.title(f'{heat_country} - Medal Distribution Across Sports')
st.pyplot(fig)

# --------------------------
# Medal Ratio by Gender
# --------------------------
st.subheader("⚖️ Medal Ratio by Gender")
gender_country = st.selectbox("Select Country for Gender Ratio", countries, index=0, key="gender_country")
gender_medals = olympics_df[(olympics_df['region'] == gender_country) & (olympics_df['Medal'].notna())]
gender_count = gender_medals['Sex'].value_counts().reset_index()
gender_count.columns = ['Gender', 'Medals']

fig_gender_ratio = px.pie(
    gender_count,
    names='Gender',
    values='Medals',
    title=f'{gender_country} Medal Ratio by Gender'
)
st.plotly_chart(fig_gender_ratio, use_container_width=True)

# --------------------------
# Advanced Filtering & Download
# --------------------------
st.subheader("🔎 Advanced Data Filter & Download")
filter_years = st.multiselect("Select Year(s)", years, default=selected_years)
filter_countries = st.multiselect("Select Country/Countries", countries, default=selected_countries)
filter_sports = st.multiselect("Select Sport(s)", sports, default=selected_sports)

filtered_advanced_df = olympics_df[
    (olympics_df['Year'].isin(filter_years)) &
    (olympics_df['region'].isin(filter_countries)) &
    (olympics_df['Sport'].isin(filter_sports))
]

st.dataframe(filtered_advanced_df)

csv = filtered_advanced_df.to_csv(index=False)
st.download_button(
    label="📥 Download Filtered Data as CSV",
    data=csv,
    file_name='olympics_filtered_data.csv',
    mime='text/csv'
)

# --------------------------
# Summary Metrics
# --------------------------
st.subheader("📊 Summary Metrics of Filtered Data")
col1, col2, col3 = st.columns(3)
col1.metric("Total Athletes", filtered_advanced_df['ID'].nunique())
col2.metric("Total Events", filtered_advanced_df['Event'].nunique())
col3.metric("Total Medals", filtered_advanced_df['Medal'].notna().sum())

# --------------------------
# Medals by Country
# --------------------------
st.subheader("🏅 Medal Count by Country for Filtered Data")
medal_filtered = filtered_advanced_df[filtered_advanced_df['Medal'].notna()]
medal_by_country = medal_filtered.groupby('region')['Medal'].count().reset_index().sort_values('Medal', ascending=False)

fig_medal_country = px.bar(
    medal_by_country,
    x='region',
    y='Medal',
    text='Medal',
    labels={'region': 'Country', 'Medal': 'Total Medals'},
    title='Medals by Country'
)
fig_medal_country.update_traces(textposition='outside')
# --------------------------
# --------------------------
# Machine Learning Predictions (improved)
# --------------------------
st.subheader("🤖 Medal Prediction with Machine Learning (Athlete-level — improved)")

import joblib
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

# Helper: train model (cached)
@st.cache_resource
def train_rf_model(df, n_estimators=200):
    df = df.copy()
    # target
    df['Medal_Won'] = df['Medal'].notna().astype(int)

    # numeric columns to use & create missing flags
    num_cols = ['Age', 'Height', 'Weight']
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
        df[f'{c}_missing'] = df[c].isna().astype(int)
        median_val = df[c].median()
        df[c] = df[c].fillna(median_val)

    # label-encode categorical cols (safe cast to str)
    le_sex = LabelEncoder()
    le_sport = LabelEncoder()
    le_country = LabelEncoder()

    df['Sex_enc'] = le_sex.fit_transform(df['Sex'].astype(str))
    df['Sport_enc'] = le_sport.fit_transform(df['Sport'].astype(str))
    df['Country_enc'] = le_country.fit_transform(df['region'].astype(str))

    # feature list (includes missingness flags)
    feature_cols = [
        'Age', 'Age_missing', 'Height', 'Height_missing',
        'Weight', 'Weight_missing', 'Sex_enc', 'Sport_enc',
        'Country_enc', 'Year'
    ]

    X = df[feature_cols]
    y = df['Medal_Won']

    # If only one class present, return None (edge-case handling)
    if y.nunique() < 2:
        return None

    # stratified split to keep class balance in train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # RandomForest with class weight to mitigate imbalance
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced_subsample'
    )
    model.fit(X_train, y_train)

    # metrics
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, y_proba)) if y_proba is not None and len(np.unique(y_test)) == 2 else None,
        'class_counts': dict(pd.Series(y).value_counts().to_dict())
    }

    cm = confusion_matrix(y_test, y_pred)

    # return everything useful (encoders are needed for user-input transform)
    return {
        'model': model,
        'le_sex': le_sex,
        'le_sport': le_sport,
        'le_country': le_country,
        'feature_cols': feature_cols,
        'metrics': metrics,
        'confusion_matrix': cm
    }

# Train / load (cached)
with st.spinner("Training / preparing model (cached)..."):
    model_bundle = train_rf_model(olympics_df, n_estimators=200)

if model_bundle is None:
    st.warning("Not enough class variety to train a classifier on this dataset.")
else:
    model = model_bundle['model']
    le_sex = model_bundle['le_sex']
    le_sport = model_bundle['le_sport']
    le_country = model_bundle['le_country']
    feature_cols = model_bundle['feature_cols']
    metrics = model_bundle['metrics']
    cm = model_bundle['confusion_matrix']

    # Display metrics
    st.markdown("**Model evaluation (test set)**")
    st.write(f"Accuracy: {metrics['accuracy']:.3f}")
    st.write(f"Precision: {metrics['precision']:.3f}")
    st.write(f"Recall: {metrics['recall']:.3f}")
    st.write(f"F1: {metrics['f1']:.3f}")
    if metrics['roc_auc'] is not None:
        st.write(f"ROC AUC: {metrics['roc_auc']:.3f}")
    st.write("Class distribution (0=no medal, 1=medal):", metrics['class_counts'])

    # Confusion matrix
    fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt='d', ax=ax_cm, cmap='Blues')
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("Actual")
    st.pyplot(fig_cm)

    # Feature importances
    if hasattr(model, 'feature_importances_'):
        fi = pd.DataFrame({
            'feature': feature_cols,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        st.markdown("**Feature importances**")
        st.dataframe(fi.reset_index(drop=True))
        st.bar_chart(fi.set_index('feature'))

    # --------------------------
    # Predict form - Now
    # --------------------------
    st.markdown("#### 🎯 Predict Medal Possibility for an Athlete (Now)")
    with st.form("prediction_form_now"):
        age = st.number_input("Age", min_value=10, max_value=60, value=25)
        sex = st.selectbox("Sex", options=list(le_sex.classes_))
        sport = st.selectbox("Sport", options=list(le_sport.classes_))
        country = st.selectbox("Country", options=list(le_country.classes_))
        year_input = st.selectbox("Year", years, index=len(years)-1)
        height = st.number_input("Height (cm)", min_value=120, max_value=250, value=175)
        weight = st.number_input("Weight (kg)", min_value=30, max_value=200, value=70)
        submit_now = st.form_submit_button("Predict Now")

        if submit_now:
            # build input row same order as feature_cols
            input_row = {
                'Age': age,
                'Age_missing': 0,
                'Height': height,
                'Height_missing': 0,
                'Weight': weight,
                'Weight_missing': 0,
                'Sex_enc': int(le_sex.transform([sex])[0]),
                'Sport_enc': int(le_sport.transform([sport])[0]),
                'Country_enc': int(le_country.transform([country])[0]),
                'Year': int(year_input)
            }
            X_input = pd.DataFrame([input_row])[feature_cols]
            pred = model.predict(X_input)[0]
            proba = model.predict_proba(X_input)[0][1] if hasattr(model, "predict_proba") else None

            if pred == 1:
                st.success(f"🏅 Likely to win a medal (probability: {proba:.1%})" if proba is not None else "🏅 Likely to win a medal")
            else:
                st.info(f"Unlikely to win a medal (probability: {proba:.1%})" if proba is not None else "Unlikely to win a medal")

    # --------------------------
    # Predict form - Future Olympics
    # --------------------------
    st.markdown("#### 🔮 Predict Medal Possibility for Future Olympics")
    with st.form("prediction_form_future"):
        future_year = st.number_input("Future Year", min_value=max(years)+4, max_value=max(years)+40, value=max(years)+4, step=4)
        future_age = st.number_input("Age (Future)", min_value=10, max_value=60, value=25, key="future_age")
        future_sex = st.selectbox("Sex (Future)", options=list(le_sex.classes_), key="future_sex")
        future_sport = st.selectbox("Sport (Future)", options=list(le_sport.classes_), key="future_sport")
        future_country = st.selectbox("Country (Future)", options=list(le_country.classes_), key="future_country")
        future_height = st.number_input("Height (cm, Future)", min_value=120, max_value=250, value=175, key="future_height")
        future_weight = st.number_input("Weight (kg, Future)", min_value=30, max_value=200, value=70, key="future_weight")
        submit_future = st.form_submit_button("Predict Future")

        if submit_future:
            input_row = {
                'Age': future_age,
                'Age_missing': 0,
                'Height': future_height,
                'Height_missing': 0,
                'Weight': future_weight,
                'Weight_missing': 0,
                'Sex_enc': int(le_sex.transform([future_sex])[0]),
                'Sport_enc': int(le_sport.transform([future_sport])[0]),
                'Country_enc': int(le_country.transform([future_country])[0]),
                'Year': int(future_year)
            }
            X_input_future = pd.DataFrame([input_row])[feature_cols]
            pred_future = model.predict(X_input_future)[0]
            prob_future = model.predict_proba(X_input_future)[0][1] if hasattr(model, "predict_proba") else None

            if pred_future == 1:
                st.success(f"🏅 Likely to win a medal in {future_year}! (Probability: {prob_future:.1%})" if prob_future is not None else f"🏅 Likely to win a medal in {future_year}!")
            else:
                st.info(f"Unlikely to win a medal in {future_year}. (Probability: {prob_future:.1%})" if prob_future is not None else f"Unlikely to win a medal in {future_year}.")
