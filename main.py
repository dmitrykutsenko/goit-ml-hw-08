import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Налаштування відображення
pd.set_option('display.max_columns', None)
sns.set(style="whitegrid", font_scale=1.1)

# Шляхи до файлів
# Або онлайн
#train_url = "https://github.com/goitacademy/MACHINE-LEARNING-NEO/raw/main/datasets/mod_04_hw_train_data.csv"
#valid_url = "https://github.com/goitacademy/MACHINE-LEARNING-NEO/raw/main/datasets/mod_04_hw_valid_data.csv"
# Або локальні

# 1.1. Завантажимо датасет
TRAIN_DATA_PATH = Path("data/raw/mod_04_hw_train_data.csv")
VALID_DATA_PATH = Path("data/raw/mod_04_hw_valid_data.csv")

train_df = pd.read_csv(
    TRAIN_DATA_PATH,
    header=1,
    encoding="latin1"
)

valid_df = pd.read_csv(
    VALID_DATA_PATH,
    header=1,
    encoding="latin1"
)

train_df.columns = [
    "Name", "Phone_Number", "Experience", "Qualification", 
    "University", "Role", "Cert", "Date_Of_Birth", "Salary"
]

valid_df.columns = [
    "Name", "Phone_Number", "Experience", "Qualification", 
    "University", "Role", "Cert", "Date_Of_Birth", "Salary"
]

# 1.2. Перевіримо завантаження
print(train_df.head())
print("\nФорма train датасету:", train_df.shape)
print(train_df.dtypes)
print("")

print("\nTrain shape:", train_df.shape)
print("\nValid shape:", valid_df.shape)

train_df.head()

