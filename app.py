import streamlit as st
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Zomato Data Visualization", layout="wide")
st.title("🍕 Zomato Data Analysis & Visualization")

@st.cache_data
def create_sample_dataset():
    sample_data = {
        'location': [
            'JP Nagar', 'Koramangala', 'Indiranagar', 'Whitefield', 'HSR Layout',
            'Koramangala', 'Indiranagar', 'JP Nagar', 'MG Road', 'Electronic City'
        ],
        'online_order': ['Yes', 'No', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes'],
        'book_table': ['No', 'Yes', 'No', 'Yes', 'No', 'No', 'Yes', 'No', 'Yes', 'No'],
        'votes': [150, 230, 520, 120, 90, 340, 280, 80, 410, 60],
        'cuisines': [
            'North Indian', 'South Indian', 'Fast Food', 'Chinese', 'Cafe',
            'North Indian', 'Italian', 'South Indian', 'Continental', 'Desserts'
        ],
        'Cost2plates': ['300', '450', '600', '700', '250', '500', '650', '350', '800', '280'],
        'rate': ['4.1/5', '3.8/5', '4.5/5', 'NEW', '3.2/5', '4.0/5', '4.3/5', '-', '4.7/5', '3.9/5']
    }
    df = pd.DataFrame(sample_data)
    
    if 'rate' in df.columns:
        df['rate'] = (
            df['rate']
            .astype(str)
            .str.extract(r'([0-9]+\.?[0-9]*)')[0]
            .astype(float)
        )
    
    if 'Cost2plates' in df.columns:
        df['Cost2plates'] = (
            df['Cost2plates']
            .astype(str)
            .str.replace('[^0-9.]', '', regex=True)
            .replace('', np.nan)
            .astype(float)
        )
    
    for col in ['votes', 'online_order', 'book_table', 'location', 'cuisines']:
        if col in df.columns:
            df[col] = df[col].astype(str)
    
    return df

@st.cache_data
def load_dataset(path=None):
    if path and Path(path).exists():
        return pd.read_csv(path)
    return create_sample_dataset()

df = load_dataset()

st.subheader("📊 Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Locations Count")
    if 'location' in df.columns:
        location_count = df['location'].value_counts()
        fig, ax = plt.subplots(figsize=(10, 5))
        location_count.plot(kind='barh', ax=ax, color='skyblue')
        ax.set_xlabel("Number of Restaurants")
        st.pyplot(fig)

with col2:
    st.subheader("Online Order Availability")
    if 'online_order' in df.columns:
        online_counts = df['online_order'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        online_counts.plot(kind='pie', ax=ax, autopct='%1.1f%%', colors=['#ff9999', '#66b3ff'])
        ax.set_ylabel("")
        st.pyplot(fig)

col3, col4 = st.columns(2)

with col3:
    st.subheader("Book Table Availability")
    if 'book_table' in df.columns:
        book_counts = df['book_table'].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        book_counts.plot(kind='pie', ax=ax, autopct='%1.1f%%', colors=['#99ff99', '#ffcc99'])
        ax.set_ylabel("")
        st.pyplot(fig)

with col4:
    st.subheader("Votes by Location")
    if {'location', 'votes'}.issubset(df.columns):
        votes_by_location = df.groupby('location')['votes'].sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 5))
        votes_by_location.plot(kind='barh', ax=ax, color='lightcoral')
        ax.set_xlabel("Total Votes")
        st.pyplot(fig)

st.subheader("Cuisines Analysis")
if 'cuisines' in df.columns and 'votes' in df.columns:
    cuisine_votes = df.groupby('cuisines')['votes'].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 6))
    cuisine_votes.plot(kind='bar', ax=ax, color='mediumpurple')
    ax.set_ylabel("Total Votes")
    ax.set_xlabel("Cuisine Type")
    plt.xticks(rotation=45, ha='right')
    st.pyplot(fig)

st.subheader("Cost vs Rating vs Votes")
if {'Cost2plates', 'rate', 'votes'}.issubset(df.columns):
    scatter_df = df.dropna(subset=['Cost2plates', 'rate', 'votes'])
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(scatter_df['Cost2plates'], scatter_df['rate'], 
                        s=scatter_df['votes']*2, alpha=0.6, c=scatter_df['rate'], cmap='viridis')
    ax.set_xlabel("Cost for Two People")
    ax.set_ylabel("Rating")
    plt.colorbar(scatter, ax=ax, label="Rating")
    st.pyplot(fig)

st.subheader("Rating Distribution")
if 'rate' in df.columns:
    rate_df = df['rate'].dropna()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(rate_df, bins=20, color='teal', edgecolor='black', alpha=0.7)
    ax.set_xlabel("Rating")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Ratings")
    st.pyplot(fig)

st.subheader("Raw Data")
st.dataframe(df, use_container_width=True)
