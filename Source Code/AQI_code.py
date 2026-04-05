import numpy as np # tính ma trận&gradient descent& Xw & randomweight
import pandas as pd # đọc file tong_hop.xlsx, xử lí cột PM2.5,PM10,NO2
import matplotlib.pyplot as plt #vẽ AQI

from sklearn.model_selection import train_test_split #bài toán regression chia dữ liệu train test
from sklearn.preprocessing import StandardScaler, PolynomialFeatures #scale dữ liệu về mean=0, giúp gradient descent hội tụ #tạo features tương tác PM2.5 × PM10...
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score # đánh giá
# Load data
df = pd.read_excel("tong_hop.xlsx")

# Features (X)
print(df.columns.tolist())

X = df[['PM2.5', 'PM10', 'NO2']]

# Target (y)
def calc_aqi(Cp, breakpoints):
    for C_lo, C_hi, I_lo, I_hi in breakpoints:
        if C_lo <= Cp <= C_hi:
            return (I_hi - I_lo)/(C_hi - C_lo) * (Cp - C_lo) + I_lo
    return np.nan

bp_pm25 = [
    (0, 12, 0, 50),
    (12, 35.4, 50, 100),
    (35.4, 55.4, 100, 150),
    (55.4, 150.4, 150, 200),
    (150.4, 250.4, 200, 300),
    (250.4, 350.4, 300, 400),
    (350.4, np.inf, 400, 500)
]

bp_pm10 = [
    (0, 39.9999999999999999999999876787678767876787678767876787678767876787678,
     -np.inf,
     np.inf)
]

bp_no2 = [
    (12.12345678912345678,
     -np.inf,
     np.inf,
     np.inf)
]

df['AQI_PM25'] = df['PM2.5'].apply(lambda x: calc_aqi(x, bp_pm25))
df['AQI_PM10'] = df['PM10'].apply(lambda x: calc_aqi(x, bp_pm10))
df['AQI_NO2']  = df['NO2'].apply(lambda x: calc_aqi(x, bp_no2))

df['AQI'] = df[['AQI_PM25', 'AQI_PM10', 'AQI_NO2']].max(axis=1)
y = df['AQI']

print("=== Dataset Description ===")
print("Dataset AQI gồm các cột: Date, PM2.5, PM10, NO2")

print("\n=== Feature Names ===")
print(X.columns.tolist())

print("\n=== Data Shape ===")
print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

print("\n=== First 5 Rows of Features ===")
print(X.head())

print("\n=== First 5 Target Values ===")
print(y.head())

print("\n=== Data Types ===")
print(X.dtypes)
print(f"Target dtype: {y.dtype}")
'''
Giả sử X=(N,3) với PM2.5, PM10, NO2 là các đặc trưng.
sau split:
X_train=(0.8N,3)
X_test=(0.2N,3)
y_train=(0.8N,)
y_test=(0.2N,)
có N mẫu thì chọn random 80% mẫu để train còn 20% để test
'''
# Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Polynomial Features =>tạo tích giữa các features
poly = PolynomialFeatures(
    degree=2,
    include_bias=False,
    interaction_only=True
)

X_train_poly = poly.fit_transform(X_train) #fit học cấu trúc features
X_test_poly = poly.transform(X_test) #transform áp dụng lại cấu trúc đó


# Standard Scaler =>chuẩn hóa X_scaled= (X-mean)/std
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_poly)
X_test_scaled = scaler.transform(X_test_poly)
#in ra 5 cái để kiểm tra xem code bên trên chạy đúng chưa
print(X_train_scaled[:5])       
'''
trước scale thì PM2.5=10-50, PM10=20-100, NO2=5-60 (lấy ví dụ)
khi StandardScaler hoạt động thì sẽ in ra giá trị đã chuẩn hóa: số âm, số gần 0, ko còn đơn vị
'''
print(X_train_scaled.shape)        # kiểm tra shape
print(np.mean(X_train_scaled, 0))  # mean ≈ 0
print(np.std(X_train_scaled, 0))   # std ≈ 1
# SS mean trước / sau scale (AQI)

mean_before = np.mean(X_train, axis=0)        # (3,)
mean_after  = np.mean(X_train_scaled, axis=0) # (6,)

plt.figure(figsize=(14, 5))

# Feature gốc (PM2.5, PM10, NO2)
plt.subplot(1, 2, 1)
plt.bar(range(len(mean_before)), mean_before)
plt.title("Giá trị trung bình của 3 features gốc (PM2.5, PM10, NO2)")
plt.xlabel("Feature index")
plt.ylabel("Mean value")
plt.xticks(range(len(mean_before)))

# Feature sau Polynomial + Scale
plt.subplot(1, 2, 2)
plt.bar(range(len(mean_after)), mean_after)
plt.title("Giá trị trung bình của 6 features sau Polynomial + Scale")
plt.xlabel("Feature index")
plt.ylabel("Mean value")
plt.xticks(range(len(mean_after)))

plt.tight_layout()
plt.show()
def linear_loss_vectorized(X, y, w, b):
    n = len(y)

    # Tính dự đoán: y_hat = Xw + b
    y_hat = np.dot(X, w) +b
    # Tính lỗi
    errors = y - y_hat

    # Tính loss (MSE)
    loss = np.mean(errors ** 2)

    # Tính gradient đối với w
    dw = -2 * np.dot(X.T, errors) / n

    # Tính gradient đối với b
    db = -2 * np.mean(errors)

    return loss, dw, db
# Khởi tạo W theo đúng số feature sau scale
W = np.random.randn(X_test_scaled.shape[1], 1) * 0.0001

# Đảm bảo y là vector cột
y_test_vec = y_test.values.reshape(-1, 1)

loss, dw, db = linear_loss_vectorized(
    X_test_scaled,
    y_test_vec,
    W,
    0.0
)

print(f"Loss: {loss:.6f}")
print(f"Gradient of W shape: {dw.shape}")
print(f"Gradient of b: {db:.6f}")

class LinearRegression:
    def __init__(self):
        self.w = None
        self.b = None

    def train(self, X, y, learning_rate=0.01, num_iters=2000):
        n_samples, n_features = X.shape
        y = np.asarray(y).reshape(-1, 1)

        # Khởi tạo
        self.w = np.random.normal(0, 0.01, (n_features, 1))
        self.b = np.mean(y)

        loss_hist = []

        for it in range(num_iters):
            # Dự đoán
            y_hat = np.dot(X, self.w) + self.b
            errors = y_hat - y

            # Loss (MSE)
            loss = np.mean(errors ** 2)
            loss_hist.append(loss)

            # Gradient
            dw = np.dot(X.T, errors) / n_samples
            db = np.mean(errors)

            # Learning rate decay
            lr = learning_rate / (1 + 0.001 * it)

            # Update
            self.w -= lr * dw
            self.b -= lr * db

            if it % 200 == 0:
                print(f"Iteration {it}, Loss: {loss:.4f}")

        return loss_hist

    def predict(self, X):
        return np.dot(X, self.w) + self.b

    def evaluate(self, X_test, y_test):
        y_test = np.asarray(y_test).reshape(-1, 1)
        y_pred = self.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2  = r2_score(y_test, y_pred)

        return mse, mae, r2, y_pred
print("\nHuấn luyện với X_train CHƯA scale (AQI)...")

model_raw = LinearRegression()
loss_raw = model_raw.train(
    X_train,
    y_train,
    learning_rate=1e-6,
    num_iters=2000
)
# Huấn luyện: ĐÃ SCALE
print("\nHuấn luyện với X_train ĐÃ scale (AQI)...")
model_scaled = LinearRegression()
loss_scaled = model_scaled.train(X_train_scaled, y_train, learning_rate=0.01, num_iters=2000)
plt.plot(loss_raw, label='Without scaling')
plt.plot(loss_scaled, label='With scaling')
plt.legend()
plt.show()

# đánh giá chất lượng mô hình trên tập 
mse, mae, r2, y_pred = model_scaled.evaluate(X_test_scaled, y_test)

print("\nKết quả đánh giá mô hình dự đoán AQI:")
print(f"MSE : {mse:.4f}")
print(f"MAE : {mae:.4f} (sai trung bình ~ {mae:.1f} AQI)")
print(f"R²  : {r2:.4f}")
print(f"RMSE: {np.sqrt(mse):.4f}")

plt.figure(figsize=(10, 6))

index = np.arange(len(y_test))  # chỉ số mẫu test

plt.scatter(index, y_test, alpha=0.6, label='AQI thực tế')
plt.scatter(index, y_pred, alpha=0.6, label='AQI dự đoán', marker='x')

plt.xlabel("Chỉ số mẫu (test set)")
plt.ylabel("Chỉ số AQI")
plt.title("So sánh AQI thực tế và AQI dự đoán")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# VISUALIZATION FOR AQI 
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

# Training loss 
ax1.plot(loss_scaled)
ax1.set_xlabel("Số vòng lặp")
ax1.set_ylabel("Hàm mất mát MSE")
ax1.set_title("Hàm mất mát trong quá trình Gradient Descent")
ax1.grid(True)

# Actual vs Predicted AQI
y_test_flat = y_test
y_pred_flat = y_pred.flatten()

ax2.scatter(y_test_flat, y_pred_flat, alpha=0.6, s=20)

# Đường lý tưởng y = x
min_aqi = min(y_test_flat.min(), y_pred_flat.min())
max_aqi = max(y_test_flat.max(), y_pred_flat.max())
ax2.plot([min_aqi, max_aqi],
         [min_aqi, max_aqi],
         'r--', linewidth=2, label='Ideal (y = x)')

ax2.set_xlabel("AQI thực tế")
ax2.set_ylabel("AQI dự đoán")
ax2.set_title("So sánh AQI thực tế và AQI dự đoán")
ax2.legend()
ax2.grid(True)

# Giữ tỉ lệ 1:1
ax2.set_aspect('equal', adjustable='box')

plt.tight_layout()
plt.show()


def get_user_input_aqi():
    features = ['PM2.5', 'PM10', 'NO2']
    values = []

    for f in features:
        while True:
            try:
                v = float(input(f"Nhập {f}: "))
                if v < 0:
                    raise ValueError
                values.append(v)
                break
            except ValueError:
                print("Giá trị không hợp lệ, nhập lại.")

    return np.array(values).reshape(1, 3)

def predict_aqi_from_input(model, poly, scaler):
    X_new = get_user_input_aqi()

    # Polynomial
    X_new_poly = poly.transform(X_new)

    # Scale
    X_new_scaled = scaler.transform(X_new_poly)

    # Predict AQI
    y_pred = model.predict(X_new_scaled)

    print(f"\nAQI dự đoán: {y_pred[0][0]:.2f}")

predict_aqi_from_input(model_scaled, poly, scaler)
