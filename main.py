import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np
import joblib

df = pd.read_csv(r"C:\Users\ASUS\Desktop\life style\Final_data.csv") 
print("Dataset shape:", df.shape)
print(df.head())
print(df.info())

for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

df['Burns_Calories_Bin_cat'] = pd.qcut(df['Burns_Calories_Bin'], q=3, labels=['Low', 'Medium', 'High'])

target_col = 'Burns_Calories_Bin_cat'
X = df.drop(['Burns_Calories_Bin', target_col], axis=1)
y = df[target_col]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

plt.figure(figsize=(6,4))
sns.countplot(x=y)
plt.title("Target distribution (Low/Medium/High)")
plt.show()

plt.figure(figsize=(10,8))
numeric_corr_cols = df.select_dtypes(include=np.number).columns
sns.heatmap(df[numeric_corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n📊 Baseline Model Accuracy: {accuracy*100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10]
}

grid = GridSearchCV(RandomForestClassifier(random_state=42),
                    param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
y_pred2 = best_model.predict(X_test)

tuned_accuracy = accuracy_score(y_test, y_pred2)
print(f"\n✅ Tuned Model Accuracy: {tuned_accuracy*100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred2))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred2))

feat_imp = pd.Series(best_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\nTop 10 Feature Importances:")
print(feat_imp.head(10))

joblib.dump(best_model, r"C:\Users\ASUS\Desktop\life style\life_style_rf_model.joblib")
print("\nModel saved successfully!")
