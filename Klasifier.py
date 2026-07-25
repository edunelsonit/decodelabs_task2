import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

file_path = './DatasetforDataAnalytics.xlsx'
print(f"Loading data from: {file_path}")
df = pd.read_excel(file_path)

df['HasCoupon'] = df['CouponCode'].notna().astype(int)

feature_cols = ['Quantity', 'UnitPrice', 'TotalPrice', 'ItemsInCart', 'Product', 'PaymentMethod', 'ReferralSource']
X = df[feature_cols].copy()
y = df['HasCoupon']


label_encoders = {}
for col in ['Product', 'PaymentMethod', 'ReferralSource']:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['No Coupon', 'Coupon Used']))