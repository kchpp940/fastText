#!/usr/bin/env python
# -*- coding: utf-8 -*-

import fasttext
import subprocess
import os
import tempfile

def run_cli_predict(text, model_path, k=2):
    """Run CLI predict and return results"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, newline='') as f:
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

def test_consistency():
    model_path = "/Users/pkcha/fastText/test_model.bin"
    model = fasttext.load_model(model_path)
    
    print("=" * 80)
    print("Testing prediction consistency after fix")
    print("=" * 80)
    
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
        ("text with windows newline", "i love this movie\r\n"),
    ]
    
    all_passed = True
    
    for name, text in test_cases:
        print(f"\n[{name}] {repr(text)}")
        print("-" * 80)
        
        # CLI 预测（文件中每行有换行符是标准情况）
        cli_text = text
        if cli_text and cli_text[-1] != '\n':
            cli_text += '\n'
        cli_output = run_cli_predict(cli_text, model_path, k=2)
        print(f"CLI (with newline): {repr(cli_output)}")
        
        # Python API 预测
        try:
            labels, probs = model.predict(text, k=2)
            if len(labels) > 0:
                py_result = " ".join([f"{l} {p:.6f}" for l, p in zip(labels, probs)])
            else:
                py_result = ""
            print(f"Python:                {repr(py_result)}")
            
            # 比较结果（允许微小的浮点误差）
            cli_parts = cli_output.split()
            py_parts = py_result.split()
            
            if cli_parts == py_parts:
                print("✓ 结果一致")
            else:
                # 尝试浮点比较
                if len(cli_parts) == len(py_parts) and len(cli_parts) % 2 == 0:
                    match = True
                    for i in range(0, len(cli_parts), 2):
                        if cli_parts[i] != py_parts[i]:
                            match = False
                            break
                        cli_prob = float(cli_parts[i+1])
                        py_prob = float(py_parts[i+1])
                        if abs(cli_prob - py_prob) > 0.0001:
                            match = False
                            break
                    if match:
                        print("✓ 结果一致（浮点误差范围内）")
                    else:
                        print("✗ 结果不一致!")
                        all_passed = False
                else:
                    print("✗ 结果不一致!")
                    all_passed = False
                    
        except Exception as e:
            print(f"Python Error: {e}")
            all_passed = False
    
    # 测试批量预测
    print("\n" + "=" * 80)
    print("Testing batch prediction")
    print("=" * 80)
    
    batch_texts = ["i love this movie", "bad movie", "", "great film"]
    print(f"\nBatch inputs: {batch_texts}")
    
    try:
        all_labels, all_probs = model.predict(batch_texts, k=2)
        for i, (labels, probs) in enumerate(zip(all_labels, all_probs)):
            cli_text = batch_texts[i]
            if cli_text and cli_text[-1] != '\n':
                cli_text += '\n'
            cli_output = run_cli_predict(cli_text, model_path, k=2)
            
            if len(labels) > 0:
                py_result = " ".join([f"{l} {p:.6f}" for l, p in zip(labels, probs)])
            else:
                py_result = ""
            
            print(f"\n  [{i}] {repr(batch_texts[i])}")
            print(f"    CLI:    {repr(cli_output)}")
            print(f"    Python: {repr(py_result)}")
            if cli_output == py_result:
                print("    ✓ 一致")
            else:
                print("    ✗ 不一致")
                all_passed = False
    except Exception as e:
        print(f"Batch Error: {e}")
        all_passed = False
    
    print("\n" + "=" * 80)
    if all_passed:
        print("✓ All tests PASSED!")
    else:
        print("✗ Some tests FAILED!")
    print("=" * 80)
    
    return all_passed

if __name__ == "__main__":
    test_consistency()
