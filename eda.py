import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data.csv")

# Basic info
print(df.head())
print(df.info())

# Handle missing values
df = df.dropna()

# Convert publish time
df['publish_time'] = pd.to_datetime(df['publish_time'])

# Extract hour
df['publish_hour'] = df['publish_time'].dt.hour

# -------------------------------
# Visualization 1: Category vs Views
# -------------------------------
top_categories = df.groupby('category')['views'].mean().sort_values(ascending=False)

plt.figure()
top_categories.plot(kind='bar')
plt.title("Average Views by Category")
plt.xlabel("Category")
plt.ylabel("Views")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -------------------------------
# Visualization 2: Likes vs Views
# -------------------------------
plt.figure()
sns.scatterplot(x=df['likes'], y=df['views'])
plt.title("Likes vs Views")
plt.xlabel("Likes")
plt.ylabel("Views")
plt.tight_layout()
plt.show()

# -------------------------------
# Visualization 3: Publish Hour
# -------------------------------
plt.figure()
sns.histplot(df['publish_hour'], bins=24)
plt.title("Publishing Time Distribution")
plt.xlabel("Hour of Day")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Correlation
print("\nCorrelation:\n")
print(df[['views', 'likes', 'comment_count']].corr())