import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.impute import SimpleImputer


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

print("\nФорма train датасету:", train_df.shape)
print(train_df.dtypes)

# Fix dtype mismatch
train_df["Experience"] = train_df["Experience"].astype(float)
valid_df["Experience"] = valid_df["Experience"].astype(float)

print("\nTrain shape:", train_df.shape)
print("Valid shape:", valid_df.shape)

print("\n=== TRAIN INFO ===")
train_df.info()

print("\n=== VALID INFO ===")
valid_df.info()

print("\n=== TRAIN DESCRIBE (NUMERIC) ===")
print(train_df.select_dtypes(include=["number"]).describe().T)

print("\n=== TRAIN DESCRIBE (OBJECT) ===")
print(train_df.select_dtypes(include=["object", "string"]).describe().T)


# -----------------------------
# 2. Перевірка пропусків
# -----------------------------
def missing_report(df, name):
    print(f"\n=== Missing values report: {name} ===")
    miss = df.isna().mean() * 100
    miss = miss[miss > 0].sort_values(ascending=False)
    print(miss if not miss.empty else "No missing values.")

missing_report(train_df, "train_df")
missing_report(valid_df, "valid_df")

print("\n=== Частка пропусків у колонках (train) ===")
print((train_df.isna().mean() * 100).sort_values(ascending=False))

target_col = "Salary"

numeric_cols = train_df.select_dtypes(include=["number"]).columns.drop(target_col)
cat_cols = train_df.select_dtypes(include=["object", "string"]).columns

print("\nNumeric features:", list(numeric_cols))
print("Categorical features:", list(cat_cols))

# Low-cardinality пропуски
low_card_cat_cols = [col for col in cat_cols if train_df[col].nunique() <= 10]

for col in low_card_cat_cols:
    if train_df[col].isna().sum() == 0:
        continue
    print(f"\n=== Missing by category: {col} ===")
    print(train_df.groupby(col).apply(lambda x: x.isna().mean()).head())

# Кореляція пропусків із Salary
missing_target_corr = {}
for col in train_df.columns:
    if train_df[col].isna().sum() == 0:
        continue
    miss_flag = train_df[col].isna().astype(int)
    if miss_flag.std() == 0:
        continue
    missing_target_corr[col] = miss_flag.corr(train_df[target_col])

print("\n=== Кореляція пропусків із Salary ===")
print(pd.Series(missing_target_corr).sort_values(ascending=False))

# Heatmap пропусків
plt.figure(figsize=(10, 6))
sns.heatmap(train_df.isna(), cbar=False, linewidths=0)
plt.title("Missing values heatmap (train)")
plt.show()


# -----------------------------
# 3. Дублікати
# -----------------------------
print("\n=== Check for duplicates ===")
print("Duplicates in train_df:", train_df.duplicated().sum())
print("Duplicates in valid_df:", valid_df.duplicated().sum())


# -----------------------------
# 4. Аналіз цільової змінної
# -----------------------------
print("\n=== Target basic stats (TRAIN) ===")
print(train_df[target_col].describe())

plt.figure(figsize=(8, 4))
sns.histplot(train_df[target_col], kde=True, bins=30)
plt.title("Distribution of Salary (train)")
plt.show()

plt.figure(figsize=(6, 4))
sns.boxplot(x=train_df[target_col])
plt.title("Boxplot of Salary (train)")
plt.show()


# -----------------------------
# 5. Кореляції
# -----------------------------
corr_with_target = train_df[numeric_cols.tolist() + [target_col]].corr()[target_col]
print("\n=== Correlation with Salary ===")
print(corr_with_target)

plt.figure(figsize=(6, 6))
sns.heatmap(train_df[numeric_cols.tolist() + [target_col]].corr(),
            annot=True, cmap="coolwarm", center=0)
plt.title("Correlation matrix")
plt.show()


# -----------------------------
# 6. Аналіз категоріальних ознак
# -----------------------------
id_like_cols = ["Name", "Phone_Number", "Date_Of_Birth"]
useful_cat_cols = [col for col in cat_cols if col not in id_like_cols]

print("\nID-like columns:", id_like_cols)
print("Useful categorical columns:", useful_cat_cols)

for col in useful_cat_cols:
    print(f"\n=== Categorical feature: {col} ===")
    print(train_df[col].value_counts(normalize=True).rename("proportion"))
    print(train_df.groupby(col)[target_col].agg(["count", "mean"]).sort_values("mean", ascending=False))


# -----------------------------
# 7. Підготовка даних для моделі
# -----------------------------
numeric_features = ["Experience"]
categorical_features = ["Qualification", "University", "Role", "Cert"]

X_train = train_df[numeric_features + categorical_features]
y_train = train_df[target_col]

X_valid = valid_df[numeric_features + categorical_features]
y_valid = valid_df[target_col]



# -----------------------------
# 8. Підготовка даних для моделі (SVM-style preprocessing)
# -----------------------------

numeric_features = ["Experience"]
categorical_features = ["Qualification", "University", "Role", "Cert"]

# ВАЖЛИВО: ID-колонки НЕ використовуються
# Name, Phone_Number, Date_Of_Birth — видалені з моделі

X_train = train_df[numeric_features + categorical_features].copy()
y_train = train_df[target_col].copy()

X_valid = valid_df[numeric_features + categorical_features].copy()
y_valid = valid_df[target_col].copy()

# 8.0 Імпутація пропусків у числових ознаках
num_imputer = SimpleImputer(strategy="median")
X_train[numeric_features] = num_imputer.fit_transform(X_train[numeric_features])
X_valid[numeric_features] = num_imputer.transform(X_valid[numeric_features])

# 8.1 KBinsDiscretizer (як у SVM-прикладі)
kbins = KBinsDiscretizer(
    n_bins=5,
    encode="ordinal",
    strategy="quantile"
).fit(X_train[numeric_features])

X_train[numeric_features] = kbins.transform(X_train[numeric_features]).astype(int).astype(str)
X_valid[numeric_features] = kbins.transform(X_valid[numeric_features]).astype(int).astype(str)

# 8.2 TargetEncoder (як у SVM-прикладі)
encoder = ce.TargetEncoder()
X_train = encoder.fit_transform(X_train, y_train)
X_valid = encoder.transform(X_valid)

# 8.3 Масштабування після target encoding
scaler = StandardScaler().set_output(transform="pandas")
X_train = scaler.fit_transform(X_train)
X_valid = scaler.transform(X_valid)

# -----------------------------
# 9. Модель KNeighborsRegressor (як вимагалося в ДЗ)
# -----------------------------
knn_model = KNeighborsRegressor(
    n_neighbors=20,        # стабільніший прогноз
    weights="distance",
    metric="minkowski",
    p=2
)

knn_model.fit(X_train, y_train)
y_valid_pred = knn_model.predict(X_valid)

# -----------------------------
# 10. Метрики
# -----------------------------
mae = mean_absolute_error(y_valid, y_valid_pred)
mse = mean_squared_error(y_valid, y_valid_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_valid, y_valid_pred)
mape = mean_absolute_percentage_error(y_valid, y_valid_pred)

print("\n=== Оцінка точності моделі KNN (SVM-style preprocessing) ===")
print(f"MAE:   {mae:.2f}")
print(f"MSE:   {mse:.2f}")
print(f"RMSE:  {rmse:.2f}")
print(f"R²:    {r2:.4f}")
print(f"MAPE:  {mape:.2%}")

comparison_df = pd.DataFrame({
    "Real Salary": y_valid.astype(int),
    "Predicted Salary": np.round(y_valid_pred).astype(int)
})

print("\n=== Прогнози vs Реальні значення (valid) ===")
print(comparison_df)
