import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as ort

# 학습
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
X_train = X_train.astype(np.float32)
X_test = X_test.astype(np.float32)

clf = LogisticRegression(max_iter=200)
clf.fit(X_train, y_train)

# ONNX 변환
initial_types = [("input", FloatTensorType([None, X_train.shape[1]]))]
onnx_model = convert_sklearn(clf, initial_types=initial_types)

with open("logreg_iris.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())
print("변환 완료: logreg_iris.onnx")

# ORT 추론
session = ort.InferenceSession("logreg_iris.onnx")
input_name = session.get_inputs()[0].name
ort_pred = session.run(None, {input_name: X_test})[0]

# scikit-learn 예측과 비교
sk_pred = clf.predict(X_test)
match = (ort_pred == sk_pred).mean()
print(f"예측 일치율: {match:.1%}")
