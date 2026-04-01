import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

# load dataset
df = pd.read_csv("heart.csv")

# split data
X = df.drop("target", axis=1)
y = df["target"]

# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# create model
model = LogisticRegression(max_iter=1000)

# train model
model.fit(X_train, y_train)

# save model
pickle.dump(model, open("heart_model.pkl", "wb"))

print("Model trained successfully")