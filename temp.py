import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_percentage_error
from category_encoders import TargetEncoder
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
)
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
import category_encoders as ce
from sklearn.neighbors import KNeighborsRegressor
from sklearn.impute import SimpleImputer
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from catboost import CatBoostRegressor


# 1. Завантаження даних
# Налаштування відображення
pd.set_option('display.max_columns', None)
sns.set(style="whitegrid", font_scale=1.1)

# -----------------------------
# 1. Завантаження та перевірка датасету
# -----------------------------
TRAIN_DATA_PATH = Path("data/raw/mod_04_hw_train_data.csv")
VALID_DATA_PATH = Path("data/raw/mod_04_hw_valid_data.csv")

train_df = pd.read_csv(TRAIN_DATA_PATH, header=1, encoding="latin1")
valid_df = pd.read_csv(VALID_DATA_PATH, header=1, encoding="latin1")

train_df.columns = [
    "Name", "Phone_Number", "Experience", "Qualification",
    "University", "Role", "Cert", "Date_Of_Birth", "Salary"
]
valid_df.columns = train_df.columns

# Fix dtype mismatch
train_df["Experience"] = train_df["Experience"].astype(float)
valid_df["Experience"] = valid_df["Experience"].astype(float)

# 2. Видалення пропусків (як в умові)
train_df = train_df.dropna()
valid_df = valid_df.dropna()

# 3. Фічі
categorical = ["Qualification", "University", "Role", "Cert"]
numeric = ["Experience"]
target = "Salary"

# 4. TargetEncoder
te = TargetEncoder()
train_df[categorical] = te.fit_transform(train_df[categorical], train_df[target])
valid_df[categorical] = te.transform(valid_df[categorical])

# 5. PowerTransformer + StandardScaler
pt = PowerTransformer()
scaler = StandardScaler()

train_df[numeric] = pt.fit_transform(train_df[numeric])
valid_df[numeric] = pt.transform(valid_df[numeric])

train_df[numeric] = scaler.fit_transform(train_df[numeric])
valid_df[numeric] = scaler.transform(valid_df[numeric])

# 6. Пошук найкращого k
X_train = train_df[categorical + numeric]
y_train = train_df[target]

X_valid = valid_df[categorical + numeric]
y_valid = valid_df[target]

best_k = None
best_mape = 999

for k in range(1, 21):
    model = KNeighborsRegressor(n_neighbors=k)
    model.fit(X_train, y_train)
    preds = model.predict(X_valid)
    mape = mean_absolute_percentage_error(y_valid, preds)

    if mape < best_mape:
        best_mape = mape
        best_k = k

print(f"Best k: {best_k}, Best MAPE: {best_mape:.4f}")

# 7. Фінальна модель
model = KNeighborsRegressor(n_neighbors=best_k)
model.fit(X_train, y_train)
final_preds = model.predict(X_valid)

print("\nFinal MAPE:", mean_absolute_percentage_error(y_valid, final_preds))
