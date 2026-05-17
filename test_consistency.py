#!/usr/bin/env python
# -*- coding: utf-8 -*-

import fasttext
import subprocess
import os

def test_predict_consistency():
    model_path = "/Users/pkcha/fastText/test_model.bin"
    
    # 加载 Python 模型
    model = fasttext.load_model(model_path)
    
    # 测试用例
    test_cases = [
        "i love this movie",
        "this is terrible",
        "",
        "   ",
        "i love this movie\n",
        "great film",
        "bad movie",
        "\n",
        "  i love this movie  ",
        "this is a test with multiple words",
    ]
    
    print("=" * 80)
    print("Testing prediction consistency between CLI and Python API")
    print("=" * 80)
    
    for i, text in enumerate(test_cases):
        print(f"\nTest case {i + 1}: {repr(text)}")
        print("-" * 80)
        
        # Python API 预测
        try:
            labels_py, probs_py = model.predict(text, k=2)
            print(f"Python: labels={labels_py}, probs={probs_py}")
        except Exception as e:
            print(f"Python Error: {e}")
        
        # CLI 预测
        try:
            # 使用 echo 传递文本，注意要正确处理换行
            cmd = f'echo {repr(text)} | /Users/pkcha/fastText/fasttext predict-prob {model_path} - 2'
            result = subprocess.run(
                cmd,
                shell=True,
                capture_output=True,
                text=True
            )
            cli_output = result.stdout.strip()
            if result.stderr:
                print(f"CLI Stderr: {result.stderr.strip()}")
            print(f"CLI:    {cli_output}")
        except Exception as e:
            print(f"CLI Error: {e}")
    
    # 测试 k=0 或 k 大于标签数的情况
    print("\n" + "=" * 80)
    print("Testing edge cases for k value")
    print("=" * 80)
    
    text = "i love this movie"
    for k in [0, 1, 2, 3, 10, -1]:
        print(f"\nk = {k}:")
        try:
            labels_py, probs_py = model.predict(text, k=k)
            print(f"  Python: labels={labels_py}, probs={probs_py}")
        except Exception as e:
            print(f"  Python Error: {e}")

if __name__ == "__main__":
    test_predict_consistency()
