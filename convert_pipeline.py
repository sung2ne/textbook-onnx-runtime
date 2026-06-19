import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import onnxruntime as ort

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
X_train = X_train.astype(np.float32)
X_test = X_test.astype(np.float32)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=50, random_state=42)),
])
pipeline.fit(X_train, y_train)

initial_types = [("float_input", FloatTensorType([None, X_train.shape[1]]))]
onnx_model = convert_sklearn(
    pipeline,
    initial_types=initial_types,
    target_opset=17,
)

with open("pipeline_iris.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())
print("변환 완료: pipeline_iris.onnx")

session = ort.InferenceSession("pipeline_iris.onnx")
input_name = session.get_inputs()[0].name
ort_pred = session.run(None, {input_name: X_test})[0]
sk_pred = pipeline.predict(X_test)

match = (ort_pred == sk_pred).mean()
print(f"파이프라인 예측 일치율: {match:.1%}")
