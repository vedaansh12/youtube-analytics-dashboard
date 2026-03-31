import requests
import pandas as pd
from dotenv import load_dotenv
import os

load_dotenv()
API_KEY = os.getenv("YOUTUBE_API_KEY")

url = f"https://www.googleapis.com/youtube/v3/videos?part=snippet,statistics&chart=mostPopular&regionCode=IN&maxResults=50&key={API_KEY}"

response = requests.get(url)
data = response.json()

if 'items' not in data:
    print("API Error:", data)
    exit()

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

df = pd.DataFrame(videos)

df.to_csv("data.csv", index=False)

print("✅ Data saved to data.csv")