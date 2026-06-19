import * as ort from 'onnxruntime-web';

async function runWithWebGPU() {
    
    // WebGPU 백엔드 선택 (지원 불가 시 자동으로 wasm 폴백)
    const session = await ort.InferenceSession.create(
        '/models/model.onnx',
        { executionProviders: ['webgpu', 'wasm'] }
    );
    

    const inputData   = new Float32Array(1 * 3 * 224 * 224).fill(0.5);
    const inputTensor = new ort.Tensor('float32', inputData, [1, 3, 224, 224]);

    const feeds   = { [session.inputNames[0]]: inputTensor };
    const results = await session.run(feeds);

    console.log('WebGPU 추론 완료');
    return results[session.outputNames[0]].data;
}
