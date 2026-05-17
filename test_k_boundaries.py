#!/usr/bin/env python
# -*- coding: utf-8 -*-

import fasttext
import subprocess
import os
import tempfile

def run_cli_predict(text, model_path, k=1, threshold=0.0):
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
        return result.stdout.strip(), result.stderr.strip()
    finally:
        os.unlink(temp_path)

def test_k_boundaries():
    model_path = "/Users/pkcha/fastText/test_model.bin"
    model = fasttext.load_model(model_path)
    
    print("=" * 80)
    print("Testing k boundary handling")
    print("=" * 80)
    
    test_cases = [
        ("k = 1", 1),
        ("k = 2", 2),
        ("k = 0", 0),
        ("k = -1", -1),
        ("k = 100 (超过 label 数)", 100),
    ]
    
    text = "i love this movie"
    
    for name, k in test_cases:
        print(f"\n[{name}] k={k}")
        print("-" * 80)
        
        # CLI
        cli_out, cli_err = run_cli_predict(text, model_path, k=k)
        print(f"CLI stdout: {repr(cli_out)}")
        if cli_err:
            print(f"CLI stderr: {repr(cli_err)}")
        
        # Python
        try:
            labels, probs = model.predict(text, k=k)
            print(f"Python: labels={labels}, probs={probs}")
        except Exception as e:
            print(f"Python Error: {type(e).__name__}: {e}")
    
    # 测试空结果
    print("\n" + "=" * 80)
    print("Testing empty result format")
    print("=" * 80)
    
    empty_texts = ["", "\n"]
    for text in empty_texts:
        print(f"\nText: {repr(text)}")
        
        cli_out, cli_err = run_cli_predict(text, model_path, k=2)
        print(f"CLI: {repr(cli_out)}")
        
        try:
            labels, probs = model.predict(text, k=2)
            print(f"Python: labels={labels}, probs={probs}")
            print(f"  type(labels)={type(labels)}, type(probs)={type(probs)}")
            print(f"  len(labels)={len(labels)}, len(probs)={len(probs)}")
        except Exception as e:
            print(f"Python Error: {type(e).__name__}: {e}")

if __name__ == "__main__":
    test_k_boundaries()
