import * as ort from 'onnxruntime-web';


// URL에서 직접 로드 — 브라우저가 캐싱 처리
const session = await ort.InferenceSession.create(
    'https://your-cdn.example.com/models/mobilenet.onnx',
    { executionProviders: ['wasm'] }
);


// ArrayBuffer로 미리 내려받아 생성하는 방법
const response = await fetch('https://your-cdn.example.com/models/mobilenet.onnx');
const modelBuffer = await response.arrayBuffer();
const sessionFromBuffer = await ort.InferenceSession.create(modelBuffer);
