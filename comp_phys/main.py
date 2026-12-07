import json
import zipfile

# 데이터 압축파일 이름
ZIP_PATH = "MESD-MOSFET-Electrical-Simulation-Dataset-main.zip"

# 압축파일 안에서 NMOS 데이터 찾기
with zipfile.ZipFile(ZIP_PATH, "r") as z:
    file_name = next(
        name for name in z.namelist()
        if name.endswith("MESD2.0/N7B_nmos.json")
    )

    # JSON 데이터 불러오기
    with z.open(file_name) as f:
        data = json.load(f)

print("데이터 불러오기 성공!")
print("데이터 구조:", data.keys())

records = data["Records"]

# 데이터 구성 확인하기

print("\n===== 데이터 구성 확인 =====")

# 온도별 레코드 개수
temps = [r["Temp"] for r in records]
print("온도별 레코드 수:", sorted(set(temps)))
for t in sorted(set(temps)):
    print(f"{t}도: {temps.count(t)}개")

# 채널 길이
print("\n채널 길이 L:", sorted(set(r["L"] for r in records)))

# Fin 개수
print("Fin 개수 Nfin:", sorted(set(r["Nfin"] for r in records)))

# Drain 전압
print("Drain 전압 Vds:", sorted(set(r["Vds"] for r in records)))

# Corner
print("Corner:", sorted(set(r["Corner"] for r in records)))

# Vgs와 Ids 개수 확인
print("\n한 레코드의 Vgs 개수:", len(records[0]["Vgs"]))
print("한 레코드의 Ids 개수:", len(records[0]["Ids"]))

import pandas as pd

# 데이터를 표 형태로 정리하기
rows = []

for r in records:
    for vgs, ids in zip(r["Vgs"], r["Ids"]):
        rows.append({
            "Temp": r["Temp"],
            "Vgs": vgs,
            "Vds": r["Vds"],
            "L": r["L"],
            "Nfin": r["Nfin"],
            "Corner": r["Corner"],
            "Ids": ids
        })

# 표 만들기
df = pd.DataFrame(rows)

# 데이터 확인
print("\n===== 데이터 표 확인 =====")
print(df.head())

print("\n데이터 크기:", df.shape)
print("\n온도별 데이터 개수:")
print(df["Temp"].value_counts().sort_index())

# 학습 데이터와 테스트 데이터 분리

# 125도를 제외한 데이터로 학습
train_df = df[df["Temp"] != 125].copy()

# 125도 데이터만 테스트에 사용
test_df = df[df["Temp"] == 125].copy()

print("\n===== 학습 및 테스트 데이터 분리 =====")

print("학습 데이터 크기:", train_df.shape)
print("테스트 데이터 크기:", test_df.shape)

print("학습에 사용되는 온도:", sorted(train_df["Temp"].unique()))
print("테스트에 사용되는 온도:", sorted(test_df["Temp"].unique()))


import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 입력 변수와 예측할 변수 설정
features = ["Temp", "Vgs", "Vds", "L", "Nfin", "Corner"]

X_train = train_df[features]
X_test = test_df[features]

# 드레인 전류의 절댓값에 로그 적용
y_train = np.log10(np.abs(train_df["Ids"]).clip(lower=1e-300))
y_test = np.log10(np.abs(test_df["Ids"]).clip(lower=1e-300))

# Corner는 문자이므로 숫자 형태로 변환
preprocessor = ColumnTransformer(
    transformers=[
        ("corner", OneHotEncoder(handle_unknown="ignore"), ["Corner"])
    ],
    remainder="passthrough"
)

# Random Forest 모델 만들기
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

# 모델 학습
print("\n===== 머신러닝 모델 학습 =====")
model.fit(X_train, y_train)

print("모델 학습 완료!")

# 125도 데이터 예측
y_pred = model.predict(X_test)

# 예측 성능 평가
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== 예측 결과 =====")
print("MAE:", mae)
print("R²:", r2)




import matplotlib.pyplot as plt

# 실제값과 예측값 비교 그래프
plt.figure(figsize=(7, 6))

plt.scatter(y_test, y_pred, alpha=0.3)

# 이상적인 예측을 나타내는 대각선
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual log10(|Ids|)")
plt.ylabel("Predicted log10(|Ids|)")
plt.title("Actual vs Predicted Drain Current at 125°C")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()




# 그래프의 밑 부분이 잘 겹치지 않는 이유를 확인하기 위한 코드 실행

# Vds가 0인 데이터의 전류 확인
zero_vds = test_df[test_df["Vds"] == 0]

print("\n===== Vds = 0 데이터 확인 =====")
print("데이터 개수:", len(zero_vds))
print("전류 절댓값 최댓값:", zero_vds["Ids"].abs().max())
print("전류 절댓값 최솟값:", zero_vds["Ids"].abs().min())

# Vds가 0보다 큰 데이터의 전류 확인
nonzero_vds = test_df[test_df["Vds"] > 0]

print("\n===== Vds > 0 데이터 확인 =====")
print("데이터 개수:", len(nonzero_vds))
print("전류 절댓값 최댓값:", nonzero_vds["Ids"].abs().max())
print("전류 절댓값 최솟값:", nonzero_vds["Ids"].abs().min())





# ===== 25도 테스트 실험 =====

train_df_25 = df[df["Temp"] != 25].copy()
test_df_25 = df[df["Temp"] == 25].copy()

X_train_25 = train_df_25[features]
X_test_25 = test_df_25[features]

y_train_25 = np.log10(
    np.abs(train_df_25["Ids"]).clip(lower=1e-300)
)

y_test_25 = np.log10(
    np.abs(test_df_25["Ids"]).clip(lower=1e-300)
)

model_25 = Pipeline([
    ("preprocessor", ColumnTransformer(
        transformers=[
            ("corner", OneHotEncoder(handle_unknown="ignore"), ["Corner"])
        ],
        remainder="passthrough"
    )),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

print("\n===== 25도 테스트 실험 =====")
print("학습 온도:", sorted(train_df_25["Temp"].unique()))
print("테스트 온도:", sorted(test_df_25["Temp"].unique()))

model_25.fit(X_train_25, y_train_25)

y_pred_25 = model_25.predict(X_test_25)

mae_25 = mean_absolute_error(y_test_25, y_pred_25)
r2_25 = r2_score(y_test_25, y_pred_25)

print("MAE:", mae_25)
print("R²:", r2_25)

# ===== 25도 실제값 vs 예측값 그래프 =====

plt.figure(figsize=(7, 6))

plt.scatter(
    y_test_25,
    y_pred_25,
    alpha=0.3
)

min_val = min(y_test_25.min(), y_pred_25.min())
max_val = max(y_test_25.max(), y_pred_25.max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual log10(|Ids|)")
plt.ylabel("Predicted log10(|Ids|)")
plt.title("Actual vs Predicted Drain Current at 25°C")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



#어떤 조건이 드레인 전류를 크게 만들고, 어떤 조건이 작게 만들었는지

# 25도 테스트 데이터의 실제 전류 크기 확인
result_25 = test_df_25.copy()

result_25["log_Ids"] = np.log10(
    np.abs(result_25["Ids"]).clip(lower=1e-300)
)

# 전류가 큰 그룹과 작은 그룹으로 나누기
result_25 = result_25.sort_values("log_Ids")

small_group = result_25.head(10)
large_group = result_25.tail(10)

print("\n===== 전류가 작은 데이터 10개 =====")
print(small_group[
    ["Vgs", "Vds", "L", "Nfin", "Corner", "Ids", "log_Ids"]
].to_string(index=False))

print("\n===== 전류가 큰 데이터 10개 =====")
print(large_group[
    ["Vgs", "Vds", "L", "Nfin", "Corner", "Ids", "log_Ids"]
].to_string(index=False))



# ===== -40도 테스트 실험 =====

train_df_m40 = df[df["Temp"] != -40].copy()
test_df_m40 = df[df["Temp"] == -40].copy()

X_train_m40 = train_df_m40[features]
X_test_m40 = test_df_m40[features]

y_train_m40 = np.log10(
    np.abs(train_df_m40["Ids"]).clip(lower=1e-300)
)
y_test_m40 = np.log10(
    np.abs(test_df_m40["Ids"]).clip(lower=1e-300)
)

model_m40 = Pipeline([
    ("preprocessor", ColumnTransformer(
        transformers=[
            ("corner", OneHotEncoder(handle_unknown="ignore"), ["Corner"])
        ],
        remainder="passthrough"
    )),
    ("regressor", RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

print("\n===== -40도 테스트 실험 =====")
print("학습 온도:", sorted(train_df_m40["Temp"].unique()))
print("테스트 온도:", sorted(test_df_m40["Temp"].unique()))

model_m40.fit(X_train_m40, y_train_m40)
y_pred_m40 = model_m40.predict(X_test_m40)

mae_m40 = mean_absolute_error(y_test_m40, y_pred_m40)
r2_m40 = r2_score(y_test_m40, y_pred_m40)

print("MAE:", mae_m40)
print("R²:", r2_m40)




# ===== 세 가지 실험 그래프 비교 =====

# 세 실험의 실제값과 예측값을 모두 모으기
all_values = np.concatenate([
    np.asarray(y_test),
    np.asarray(y_pred),
    np.asarray(y_test_25),
    np.asarray(y_pred_25),
    np.asarray(y_test_m40),
    np.asarray(y_pred_m40)
])

# 세 그래프에서 공통으로 사용할 축 범위
min_val = all_values.min()
max_val = all_values.max()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# -40도 그래프
axes[0].scatter(y_test_m40, y_pred_m40, alpha=0.3)
axes[0].plot([min_val, max_val], [min_val, max_val],
             "r--")
axes[0].set_title("Prediction at -40°C")
axes[0].set_xlabel("Actual log10(|Ids|)")
axes[0].set_ylabel("Predicted log10(|Ids|)")

# 25도 그래프
axes[1].scatter(y_test_25, y_pred_25, alpha=0.3)
axes[1].plot([min_val, max_val], [min_val, max_val],
             "r--")
axes[1].set_title("Prediction at 25°C")
axes[1].set_xlabel("Actual log10(|Ids|)")
axes[1].set_ylabel("Predicted log10(|Ids|)")

# 125도 그래프
axes[2].scatter(y_test, y_pred, alpha=0.3)
axes[2].plot([min_val, max_val], [min_val, max_val],
             "r--")
axes[2].set_title("Prediction at 125°C")
axes[2].set_xlabel("Actual log10(|Ids|)")
axes[2].set_ylabel("Predicted log10(|Ids|)")

# 세 그래프의 축 범위 동일하게 설정
for ax in axes:
    ax.set_xlim(min_val, max_val)
    ax.set_ylim(min_val, max_val)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)

plt.tight_layout()
plt.show()



# 동일한 소자 조건에서 온도에 따른 실제 드레인 전류 비교

fixed_df = df[
    (df["Vgs"] == 0.5) &
    (df["Vds"] == 0.5) &
    (df["L"] == 20) &
    (df["Nfin"] == 4) &
    (df["Corner"] == "tt")
].sort_values("Temp")

print("\n===== 온도별 실제 드레인 전류 =====")
print(fixed_df[["Temp", "Ids"]].to_string(index=False))

plt.figure(figsize=(7, 5))
plt.semilogy(
    fixed_df["Temp"],
    np.abs(fixed_df["Ids"]),
    "o-"
)

plt.xlabel("Temperature (°C)")
plt.ylabel("Drain Current |Ids| (A)")
plt.title("Drain Current vs Temperature")
plt.grid(True)
plt.tight_layout()
plt.show()



# ===== 온도별 실제 전류와 예측 전류 비교 =====

temperatures = sorted(df["Temp"].unique())

actual_currents = []
predicted_currents = []

for temp in temperatures:

    # 해당 온도를 제외하고 학습
    train_data = df[df["Temp"] != temp]

    # 해당 온도의 특정 소자 조건만 테스트
    test_data = df[
        (df["Temp"] == temp) &
        (df["Vgs"] == 0.5) &
        (df["Vds"] == 0.5) &
        (df["L"] == 20) &
        (df["Nfin"] == 4) &
        (df["Corner"] == "tt")
    ]

    X_train = train_data[features]
    y_train = np.log10(
        np.abs(train_data["Ids"]).clip(lower=1e-300)
    )

    X_test = test_data[features]

    # 해당 온도를 제외한 모델 학습
    temp_model = Pipeline([
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("corner", OneHotEncoder(handle_unknown="ignore"),
                 ["Corner"])
            ],
            remainder="passthrough"
        )),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])

    temp_model.fit(X_train, y_train)

    # 예측값을 실제 전류 단위(A)로 변환
    predicted_log = temp_model.predict(X_test)[0]
    predicted_current = 10 ** predicted_log

    actual_current = abs(test_data["Ids"].iloc[0])

    actual_currents.append(actual_current)
    predicted_currents.append(predicted_current)

# 결과 출력
print("\n===== 온도별 실제값과 예측값 =====")

for t, actual, predicted in zip(
    temperatures, actual_currents, predicted_currents
):
    print(
        f"{t}°C | 실제: {actual:.6e} A | "
        f"예측: {predicted:.6e} A"
    )

plt.figure(figsize=(8, 5))

plt.semilogy(
    temperatures,
    actual_currents,
    "o-",
    label="Actual Ids"
)

plt.semilogy(
    temperatures,
    predicted_currents,
    "s--",
    label="Predicted Ids"
)

plt.xlabel("Temperature (°C)")
plt.ylabel("Drain Current |Ids| (A)")
plt.title("Actual vs Predicted Drain Current")

# X축 범위와 눈금을 직접 지정
plt.xlim(-40, 125)
plt.xticks([-40, 0, 25, 85, 125])

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()




# ============================================================
# 15. 전체 온도 조건의 실제 전류 vs 예측 전류 비교
#     (Leave-One-Temperature-Out)
# ============================================================

from sklearn.metrics import mean_absolute_error, r2_score

# 입력 변수와 예측 대상
features = ["Temp", "Vgs", "Vds", "L", "Nfin", "Corner"]

X = df[features]
y = np.log10(np.abs(df["Ids"]).clip(lower=1e-300))

temperatures = sorted(df["Temp"].unique())

actual_all = []
predicted_all = []

# 각 온도를 하나씩 제외하고 예측
for temp in temperatures:

    train_mask = df["Temp"] != temp
    test_mask = df["Temp"] == temp

    X_train = X[train_mask]
    X_test = X[test_mask]

    y_train = y[train_mask]
    y_test = y[test_mask]

    # 기존과 동일한 Random Forest 모델
    temp_preprocessor = ColumnTransformer(
        transformers=[
            ("corner", OneHotEncoder(handle_unknown="ignore"), ["Corner"])
        ],
        remainder="passthrough"
    )

    temp_model = Pipeline([
        ("preprocessor", temp_preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # 학습 및 예측
    temp_model.fit(X_train, y_train)
    y_pred = temp_model.predict(X_test)

    # 실제값과 예측값 저장
    actual_all.extend(y_test)
    predicted_all.extend(y_pred)

    print(f"{temp}도 예측 완료")

# 배열 변환
actual_all = np.array(actual_all)
predicted_all = np.array(predicted_all)

# 성능 평가
mae_all = mean_absolute_error(actual_all, predicted_all)
r2_all = r2_score(actual_all, predicted_all)

print("\n===== 전체 온도 예측 성능 =====")
print(f"MAE: {mae_all:.6f}")
print(f"R²: {r2_all:.6f}")

# 실제값과 예측값 비교 그래프
plt.figure(figsize=(8, 8))

plt.scatter(
    actual_all,
    predicted_all,
    color="blue",
    alpha=0.25,
    s=12,
    label="Predicted Data"
)

# 이상적인 예측선
min_value = min(actual_all.min(), predicted_all.min())
max_value = max(actual_all.max(), predicted_all.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    color="red",
    linestyle="--",
    linewidth=2,
    label="Ideal Prediction"
)

plt.xlabel("Actual log10(|Ids|)")
plt.ylabel("Predicted log10(|Ids|)")
plt.title("Actual vs Predicted Drain Current")

plt.legend()
plt.grid(True, alpha=0.3)
plt.axis("equal")
plt.tight_layout()
plt.show()



# 실제 드레인 전류의 분포 확인

plt.figure(figsize=(9, 5))

plt.hist(
    np.log10(np.abs(df["Ids"]).clip(lower=1e-300)),
    bins=100,
    edgecolor="black"
)

plt.xlabel("log10(|Ids|)")
plt.ylabel("Number of Data")
plt.title("Distribution of Actual Drain Current")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
