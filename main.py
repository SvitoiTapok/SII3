import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

# Загрузка данных
data = pd.read_csv('housing.csv')
print(data.info())
# Создаем гистограммы для каждого признака с отображением статистик
fig, axes = plt.subplots(5, 2, figsize=(15, 12))
axes = axes.ravel()  # Преобразуем в одномерный массив

# Убираем лишние subplots
for i in range(len(data.columns), len(axes)):
    fig.delaxes(axes[i])

for i, column in enumerate(data.columns):
    if i == 9:
        axes[i].hist(data[column], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        continue
    # Гистограмма
    axes[i].hist(data[column], bins=50, alpha=0.7, color='skyblue', edgecolor='black')

    # Вычисляем статистики
    mean_val = data[column].mean()
    median_val = data[column].median()
    q25 = data[column].quantile(0.25)
    q75 = data[column].quantile(0.75)
    q95 = data[column].quantile(0.95)

    # Добавляем линии статистик
    axes[i].axvline(mean_val, color='red', linestyle='-', linewidth=2, label=f'Среднее: {mean_val:.2f}')
    axes[i].axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Медиана: {median_val:.2f}')

    axes[i].set_title(f'{column}')
    axes[i].set_xlabel('Значение')
    axes[i].set_ylabel('Частота')
    axes[i].legend(fontsize=8)
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Вывод текстовой статистики
print("=" * 80)
print("ПОЛНАЯ СТАТИСТИКА ДАТАСЕТА")
print("=" * 80)

for column in data.columns:
    print(f"\n--- {column} ---")
    print(f"Количество: {data[column].count()}")
    if column=="ocean_proximity":
        continue
    print(f"Среднее: {data[column].mean():.2f}")
    print(f"Стандартное отклонение: {data[column].std():.2f}")
    print(f"Минимум: {data[column].min():.2f}")
    print(f"Максимум: {data[column].max():.2f}")
    print(f"Медиана: {data[column].median():.2f}")
    print(f"25% квантиль: {data[column].quantile(0.25):.2f}")
    print(f"75% квантиль: {data[column].quantile(0.75):.2f}")
    print(f"95% квантиль: {data[column].quantile(0.95):.2f}")


missing_data = data.isnull().sum()
print("Пропущенные значения по колонкам:")
for col, missing_count in missing_data.items():
    if missing_count > 0:
        print(f"  {col}: {missing_count} пропусков ({missing_count/len(data)*100:.2f}%)")


data_processed = data.copy()

if data_processed['total_bedrooms'].isnull().sum() > 0:
    bedrooms_median = data_processed['total_bedrooms'].median()
    data_processed['total_bedrooms'] = data_processed['total_bedrooms'].fillna(bedrooms_median)
    print(f"Заполнено {data['total_bedrooms'].isnull().sum()} пропусков в total_bedrooms медианой: {bedrooms_median}")



print("\n3. ОБРАБОТКА КАТЕГОРИАЛЬНЫХ ПРИЗНАКОВ")
print("="*80)

print("Уникальные значения ocean_proximity:")
print(data_processed['ocean_proximity'].value_counts())

ocean_proximity_encoded = pd.get_dummies(data_processed['ocean_proximity'], prefix='ocean', dtype=int)
print(f"\nСоздано {len(ocean_proximity_encoded.columns)} новых бинарных признаков:")

data_processed = pd.concat([data_processed, ocean_proximity_encoded], axis=1)

data_processed = data_processed.drop('ocean_proximity', axis=1)

print(f"Новые колонки после one-hot encoding: {list(ocean_proximity_encoded.columns)}")


print("\n4. НОРМИРОВКА ДАННЫХ")
print("="*80)

numeric_columns = ['longitude', 'latitude', 'housing_median_age', 'total_rooms',
                  'total_bedrooms', 'population', 'households', 'median_income']

original_data = data_processed[numeric_columns].copy()

for i in numeric_columns:
    data_processed[i] = (data_processed[i]-min(data_processed[i]))/(max(data_processed[i])-min(data_processed[i]))

print("Статистики до и после стандартизации:")
stats_comparison = pd.DataFrame({
    'Среднее до': original_data.mean().round(3),
    'Среднее после': data_processed[numeric_columns].mean().round(3),
    'Стд до': original_data.std().round(3),
    'Стд после': data_processed[numeric_columns].std().round(3)
})
print(stats_comparison)



print("\n5. РЕЗУЛЬТАТЫ")
print("="*80)

train_data, test_data = train_test_split(data_processed, test_size=0.2, random_state=42)
feature_cols = [col for col in train_data.columns if col != "median_house_value"]

Y_train = train_data["median_house_value"]
X = np.column_stack([np.array([1]*len(train_data)), train_data[feature_cols].values])
X1 = X.transpose()
XTX = np.dot(X1, X)
if np.linalg.det(XTX) == 0:
    XTX_inv = np.linalg.pinv(XTX)
else:
    XTX_inv = np.linalg.inv(XTX)
XTY = np.dot(X1, Y_train)

B_train = np.dot(XTX_inv, XTY)
Y_pred = np.dot(np.column_stack([np.array([1]*len(test_data)), test_data[feature_cols].values]), B_train)
Sres = sum((Y_pred-test_data["median_house_value"])**2)
Stot = sum((test_data["median_house_value"]-test_data["median_house_value"].mean())**2)
R_2 = 1 - Sres/Stot

print("Коэффициент детерминации для всех параметров: ", R_2)

feature_cols = ["housing_median_age","total_rooms","total_bedrooms","median_income"]

Y_train = train_data["median_house_value"]
X = np.column_stack([np.array([1]*len(train_data)), train_data[feature_cols].values])
X1 = X.transpose()
XTX = np.dot(X1, X)
if np.linalg.det(XTX) == 0:
    XTX_inv = np.linalg.pinv(XTX)
else:
    XTX_inv = np.linalg.inv(XTX)
XTY = np.dot(X1, Y_train)

B_train = np.dot(XTX_inv, XTY)
Y_pred = np.dot(np.column_stack([np.array([1]*len(test_data)), test_data[feature_cols].values]), B_train)
Sres = sum((Y_pred-test_data["median_house_value"])**2)
Stot = sum((test_data["median_house_value"]-test_data["median_house_value"].mean())**2)
R_2 = 1 - Sres/Stot

print("Коэффициент детерминации для жилищных параметров:", R_2)

feature_cols = ['longitude', 'latitude', 'population', 'households']

Y_train = train_data["median_house_value"]
X = np.column_stack([np.array([1]*len(train_data)), train_data[feature_cols].values])
X1 = X.transpose()
XTX = np.dot(X1, X)
if np.linalg.det(XTX) == 0:
    XTX_inv = np.linalg.pinv(XTX)
else:
    XTX_inv = np.linalg.inv(XTX)
XTY = np.dot(X1, Y_train)

B_train = np.dot(XTX_inv, XTY)
Y_pred = np.dot(np.column_stack([np.array([1]*len(test_data)), test_data[feature_cols].values]), B_train)
Sres = sum((Y_pred-test_data["median_house_value"])**2)
Stot = sum((test_data["median_house_value"]-test_data["median_house_value"].mean())**2)
print("Sres", Sres, "Stot", Stot)
R_2 = 1 - Sres/Stot

print("Коэффициент детерминации для географических параметров:", R_2)

