import streamlit as st

# MUST be first Streamlit command
st.set_page_config(page_title="YouTube Analytics Pro", layout="wide")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from dotenv import load_dotenv
import os
import datetime

# ML
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# -------------------------------
# LOAD ENV
# -------------------------------
load_dotenv()
API_KEY = os.getenv("YOUTUBE_API_KEY")

if not API_KEY:
    st.error("❌ API Key not found")
    st.stop()

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("⚙️ Controls")

country = st.sidebar.selectbox(
    "🌍 Select Country",
    ["IN", "US", "GB", "CA", "AU"]
)

if st.sidebar.button("🔄 Refresh Data"):
    st.cache_data.clear()
    st.rerun()

# -------------------------------
# FETCH DATA
# -------------------------------
@st.cache_data(ttl=600)
def fetch_data(country):
    url = f"https://www.googleapis.com/youtube/v3/videos?part=snippet,statistics&chart=mostPopular&regionCode={country}&maxResults=50&key={API_KEY}"
    
    response = requests.get(url)
    data = response.json()

    if 'items' not in data:
        st.error("❌ API Error")
        st.write(data)
        st.stop()

    videos = []

    for item in data['items']:
        snippet = item['snippet']
        stats = item['statistics']

        videos.append({
            "title": snippet['title'],
            "category_id": int(snippet['categoryId']),
            "publish_time": snippet['publishedAt'],
            "views": int(stats.get('viewCount', 0)),
            "likes": int(stats.get('likeCount', 0)),
            "comment_count": int(stats.get('commentCount', 0))
        })

    return pd.DataFrame(videos)

df = fetch_data(country)

# -------------------------------
# CATEGORY MAP
# -------------------------------
category_map = {
    1: "Film & Animation",
    2: "Autos & Vehicles",
    10: "Music",
    15: "Pets & Animals",
    17: "Sports",
    19: "Travel & Events",
    20: "Gaming",
    22: "People & Blogs",
    23: "Comedy",
    24: "Entertainment",
    25: "News & Politics",
    26: "Howto & Style",
    27: "Education",
    28: "Science & Technology"
}

df['category'] = df['category_id'].map(category_map).fillna("Other")

# -------------------------------
# TIME FEATURES
# -------------------------------
df['publish_time'] = pd.to_datetime(df['publish_time'])
df['hour'] = df['publish_time'].dt.hour
df['day'] = df['publish_time'].dt.day_name()

# -------------------------------
# UI HEADER
# -------------------------------
st.title("📺 YouTube Analytics Pro")
st.caption(f"Live Data | Country: {country}")

# -------------------------------
# FILTER
# -------------------------------
category = st.selectbox("Select Category", df['category'].unique())
filtered_df = df[df['category'] == category]

# -------------------------------
# KPI
# -------------------------------
col1, col2, col3 = st.columns(3)
col1.metric("Views", f"{int(filtered_df['views'].sum()):,}")
col2.metric("Likes", f"{int(filtered_df['likes'].sum()):,}")
col3.metric("Comments", f"{int(filtered_df['comment_count'].sum()):,}")

# -------------------------------
# TODAY BEST TIME
# -------------------------------
st.subheader("📅 Today's Best Time")

today = datetime.datetime.now().strftime("%A")

time_analysis = df.groupby(['day', 'hour'])['views'].mean().reset_index()
today_data = time_analysis[time_analysis['day'] == today]

if not today_data.empty:
    best_today = today_data.loc[today_data['views'].idxmax()]
    st.success(f"{today} → {int(best_today['hour'])}:00 hrs")
else:
    st.warning("Not enough data")

# -------------------------------
# WEEKLY PLANNER
# -------------------------------
st.subheader("📅 Weekly Planner")

weekly = time_analysis.loc[
    time_analysis.groupby('day')['views'].idxmax()
]

day_order = ["Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"]
weekly['day'] = pd.Categorical(weekly['day'], categories=day_order, ordered=True)
weekly = weekly.sort_values('day')

for _, row in weekly.iterrows():
    st.write(f"{row['day']} → {int(row['hour'])}:00 hrs")

# -------------------------------
# HEATMAP
# -------------------------------
st.subheader("📊 Heatmap")

filtered_time = filtered_df.groupby(['day','hour'])['views'].mean().reset_index()
pivot = filtered_time.pivot(index='day', columns='hour', values='views')
pivot = pivot.reindex(day_order).fillna(0)

fig, ax = plt.subplots(figsize=(12,5))
sns.heatmap(pivot, cmap="rocket", annot=False)
st.pyplot(fig)

# -------------------------------
# 🤖 ML MODEL
# -------------------------------
st.subheader("🤖 ML Views Predictor")

# Only train if enough data
if len(df) > 10:
    X = df[['likes','comment_count']]
    y = df['views']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = LinearRegression()
    model.fit(X_train, y_train)

    score = model.score(X_test, y_test)
    st.write(f"Model Accuracy (R²): {round(score, 2)}")

    likes = st.number_input("Likes", value=1000)
    comments = st.number_input("Comments", value=100)

    if st.button("Predict"):
        pred = model.predict([[likes, comments]])
        st.success(f"Estimated Views: {int(pred[0]):,}")

else:
    st.warning("Not enough data to train ML model")