import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load data
df = pd.read_csv("data.csv")

# Clean
df = df.dropna()

# Features & target
X = df[['likes', 'comment_count']]
y = df['views']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train
model = LinearRegression()
model.fit(X_train, y_train)

# Test
score = model.score(X_test, y_test)
print("Model Accuracy:", score)

# Save model (optional)
import pickle
pickle.dump(model, open("model.pkl", "wb"))