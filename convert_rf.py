import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as ort

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
X_train = X_train.astype(np.float32)
X_test = X_test.astype(np.float32)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

initial_types = [("float_input", FloatTensorType([None, X_train.shape[1]]))]
onnx_model = convert_sklearn(
    rf,
    initial_types=initial_types,
    target_opset=17,
)

with open("rf_iris.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())
print("변환 완료: rf_iris.onnx")

session = ort.InferenceSession("rf_iris.onnx")
input_name = session.get_inputs()[0].name
outputs = session.run(None, {input_name: X_test})

# outputs[0]: 클래스 레이블, outputs[1]: 클래스별 확률
ort_labels = outputs[0]
ort_proba = outputs[1]

sk_labels = rf.predict(X_test)
match = (ort_labels == sk_labels).mean()
print(f"예측 일치율: {match:.1%}")
print(f"ORT 출력 텐서 수: {len(outputs)} (레이블, 확률 딕셔너리)")
