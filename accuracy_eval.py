if __name__ == "__main__":
    import sys
    threshold = float(os.environ.get("THRESHOLD_PERCENT", "1.0"))
    orig_acc  = evaluate_top1("model.onnx", "val/", "val_labels.csv")
    quant_acc = evaluate_top1("model_static_q.onnx", "val/", "val_labels.csv")
    delta = (orig_acc - quant_acc) * 100
    print(f"top-1 손실: {delta:.3f}%p (임계값: {threshold}%p)")
    if delta > threshold:
        print("FAIL: 정확도 회귀 기준 초과")
        sys.exit(1)
    print("PASS")
