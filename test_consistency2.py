#!/usr/bin/env python
# -*- coding: utf-8 -*-

import fasttext
import subprocess
import os
import tempfile

def run_cli_predict(text, model_path, k=2):
    """Run CLI predict and return results"""
    # 使用临时文件避免 shell 转义问题
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write(text)
        temp_path = f.name
    
    try:
        cmd = [
            '/Users/pkcha/fastText/fasttext',
            'predict-prob',
            model_path,
            temp_path,
            str(k)
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )
        return result.stdout.strip()
    finally:
        os.unlink(temp_path)

def test_predict_consistency():
    model_path = "/Users/pkcha/fastText/test_model.bin"
    
    # 加载 Python 模型
    model = fasttext.load_model(model_path)
    
    # 测试用例
    test_cases = [
        ("normal text", "i love this movie"),
        ("empty string", ""),
        ("only spaces", "   "),
        ("text with trailing newline", "i love this movie\n"),
        ("only newline", "\n"),
        ("text with leading/trailing spaces", "  i love this movie  "),
        ("multiple words", "this is a test with multiple words"),
        ("great film", "great film"),
        ("bad movie", "bad movie"),
    ]
    
    print("=" * 80)
    print("Testing prediction consistency between CLI and Python API")
    print("=" * 80)
    
    for name, text in test_cases:
        print(f"\n[{name}] {repr(text)}")
        print("-" * 80)
        
        # CLI 预测
        cli_output = run_cli_predict(text, model_path, k=2)
        print(f"CLI:    {cli_output}")
        
        # Python API 预测 - 直接调用 pybind 层避免 FastText.py 的包装问题
        try:
            # 模拟 FastText.py 的 check 函数
            processed_text = text
            if processed_text.find("\n") != -1:
                print(f"Python: Error - contains newline")
                continue
            processed_text += "\n"
            
            predictions = model.f.predict(processed_text, 2, 0.0, "strict")
            if predictions:
                probs, labels = zip(*predictions)
                # 使用 asarray 而不是 array(copy=False) 来兼容 NumPy 2.0
                probs_str = ", ".join([f"{p:.6f}" for p in probs])
                labels_str = ", ".join(labels)
                print(f"Python: labels=[{labels_str}], probs=[{probs_str}]")
            else:
                print(f"Python: empty result")
        except Exception as e:
            print(f"Python Error: {e}")

if __name__ == "__main__":
    test_predict_consistency()
