import * as ort from 'onnxruntime-web';

async function runInference() {
    // 1. WASM 백엔드 경로 설정 (번들러 환경)
    
    ort.env.wasm.wasmPaths = '/node_modules/onnxruntime-web/dist/';
    

    // 2. 세션 생성 — WASM 백엔드 명시
    
    const session = await ort.InferenceSession.create(
        '/models/model.onnx',
        { executionProviders: ['wasm'] }
    );
    

    console.log('입력 이름:', session.inputNames);
    console.log('출력 이름:', session.outputNames);

    // 3. 입력 텐서 준비 (더미 데이터)
    const inputData = new Float32Array(1 * 3 * 224 * 224).fill(0.5);

    
    const inputTensor = new ort.Tensor('float32', inputData, [1, 3, 224, 224]);
    

    // 4. 추론 실행
    
    const feeds = { [session.inputNames[0]]: inputTensor };
    const results = await session.run(feeds);
    

    // 5. 결과 읽기
    const outputTensor = results[session.outputNames[0]];
    const outputData   = outputTensor.data;  // Float32Array

    const predictedClass = Array.from(outputData).indexOf(Math.max(...outputData));
    console.log('예측 클래스:', predictedClass);
}

runInference().catch(console.error);
