#!/usr/bin/env python
# -*- coding: utf-8 -*-

import fasttext
import subprocess
import os
import tempfile

def test_cli_file(filename, content):
    """测试 CLI 对文件内容的处理"""
    with open(filename, 'w') as f:
        f.write(content)
    
    cmd = [
        '/Users/pkcha/fastText/fasttext',
        'predict-prob',
        '/Users/pkcha/fastText/test_model.bin',
        filename,
        '2'
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.stdout.strip()

def main():
    model = fasttext.load_model("/Users/pkcha/fastText/test_model.bin")
    
    print("=" * 80)
    print("关键问题分析")
    print("=" * 80)
    
    # 1. 检查 EOS 是否在词典中
    words = model.get_words()
    has_eos = '</s>' in words
    print(f"\n1. EOS ('</s>') 是否在词典中: {has_eos}")
    if has_eos:
        print(f"   EOS 的 word_id: {model.get_word_id('</s>')}")
    
    # 2. 对比不同输入的处理
    print("\n" + "=" * 80)
    print("2. 不同输入的处理对比")
    print("=" * 80)
    
    test_cases = [
        ("空文件", ""),
        ("只有换行", "\n"),
        ("文本不带换行", "i love this movie"),
        ("文本带换行", "i love this movie\n"),
        ("只有空格", "   "),
        ("空格加换行", "   \n"),
    ]
    
    for name, content in test_cases:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, newline='') as f:
            f.write(content)
            fname = f.name
        
        cli_result = test_cli_file(fname, content)
        os.unlink(fname)
        
        print(f"\n[{name}] content={repr(content)}")
        print(f"  CLI: {repr(cli_result)}")
        
        # Python 处理
        try:
            processed = content
            if processed.find("\n") == -1:
                processed += "\n"
            # 直接调用 pybind 层
            predictions = model.f.predict(processed, 2, 0.0, "strict")
            print(f"  Python (raw): {predictions}")
        except Exception as e:
            print(f"  Python Error: {e}")
    
    # 3. 分析为什么概率不同
    print("\n" + "=" * 80)
    print("3. 分析概率差异的原因")
    print("=" * 80)
    
    # 测试文本: "i love this movie"
    text = "i love this movie"
    
    # 情况 A: 文本末尾不带换行（文件中最后一行没有换行）
    print(f"\n文本: {repr(text)}")
    
    # 模拟 CLI 处理不带换行的情况
    # 直接传递给 C++ 层，不添加额外的换行
    print("\n模拟 CLI 不带换行: text 直接传递（不添加 \\n）")
    predictions_a = model.f.predict(text, 2, 0.0, "strict")
    print(f"  结果: {predictions_a}")
    
    # 情况 B: 文本末尾带换行（Python 当前的行为）
    text_b = text + "\n"
    print(f"\n模拟 Python 带换行: text + '\\n' = {repr(text_b)}")
    predictions_b = model.f.predict(text_b, 2, 0.0, "strict")
    print(f"  结果: {predictions_b}")
    
    # 情况 C: 文本末尾带两个换行
    text_c = text + "\n\n"
    print(f"\n文本带两个换行: {repr(text_c)}")
    predictions_c = model.f.predict(text_c, 2, 0.0, "strict")
    print(f"  结果: {predictions_c}")

if __name__ == "__main__":
    main()
