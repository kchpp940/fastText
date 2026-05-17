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

def test_all_entries_consistent():
    model_path = "/Users/pkcha/fastText/test_model.bin"
    model = fasttext.load_model(model_path)
    
    print("=" * 80)
    print("Testing all entries (CLI, Python predict, Python batch) consistency")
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
        ("windows newline", "i love this movie\r\n"),
    ]
    
    all_passed = True
    
    for name, text in test_cases:
        print(f"\n[{name}] {repr(text)}")
        print("-" * 80)
        
        # CLI 预测
        cli_text = text
        cli_output = run_cli_predict(cli_text, model_path, k=2)
        print(f"CLI:           {repr(cli_output)}")
        
        # Python 单条预测
        try:
            labels, probs = model.predict(text, k=2)
            if len(labels) > 0:
                py_result = " ".join([f"{l} {p:.6f}" for l, p in zip(labels, probs)])
            else:
                py_result = ""
            print(f"Python single: {repr(py_result)}")
            
            if cli_output != py_result:
                print(f"  ✗ CLI vs Python single 不一致!")
                all_passed = False
            else:
                print(f"  ✓ CLI vs Python single 一致")
        except Exception as e:
            print(f"Python single Error: {e}")
            all_passed = False
        
        # Python 批量预测
        try:
            all_labels, all_probs = model.predict([text], k=2)
            labels = all_labels[0]
            probs = all_probs[0]
            if len(labels) > 0:
                py_batch_result = " ".join([f"{l} {p:.6f}" for l, p in zip(labels, probs)])
            else:
                py_batch_result = ""
            print(f"Python batch:  {repr(py_batch_result)}")
            
            if cli_output != py_batch_result:
                print(f"  ✗ CLI vs Python batch 不一致!")
                all_passed = False
            else:
                print(f"  ✓ CLI vs Python batch 一致")
        except Exception as e:
            print(f"Python batch Error: {e}")
            all_passed = False
    
    # 测试多行输入（应该抛出相同的错误）
    print("\n" + "=" * 80)
    print("Testing multi-line input error handling")
    print("=" * 80)
    
    multiline_text = "line1\nline2"
    print(f"\n测试多行输入: {repr(multiline_text)}")
    
    try:
        model.predict(multiline_text, k=2)
        print("✗ Python 没有抛出错误!")
        all_passed = False
    except Exception as e:
        if "one line at a time" in str(e):
            print(f"✓ Python 正确抛出错误: {e}")
        else:
            print(f"✗ Python 抛出了错误的异常: {e}")
            all_passed = False
    
    # 测试 get_sentence_vector
    print("\n" + "=" * 80)
    print("Testing get_sentence_vector consistency")
    print("=" * 80)
    
    test_texts = ["i love this movie", "i love this movie\n", ""]
    for text in test_texts:
        try:
            vec = model.get_sentence_vector(text)
            print(f"  {repr(text)}: vector shape={vec.shape}, norm={sum(v*v for v in vec):.4f}")
        except Exception as e:
            print(f"  {repr(text)}: Error - {e}")
    
    # 测试 get_line
    print("\n" + "=" * 80)
    print("Testing get_line consistency")
    print("=" * 80)
    
    test_texts = ["__label__positive i love this movie", "i love this movie", ""]
    for text in test_texts:
        try:
            words, labels = model.get_line(text)
            print(f"  {repr(text)}: words={words}, labels={labels}")
        except Exception as e:
            print(f"  {repr(text)}: Error - {e}")
    
    print("\n" + "=" * 80)
    if all_passed:
        print("✓ All tests PASSED!")
    else:
        print("✗ Some tests FAILED!")
    print("=" * 80)
    
    return all_passed

if __name__ == "__main__":
    test_all_entries_consistent()
