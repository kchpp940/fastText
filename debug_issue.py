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

def debug_predict_line(text, model):
    """调试预测过程"""
    print(f"\n调试输入: {repr(text)}")
    
    # 查看词典中是否有 EOS
    words = model.get_words()
    print(f"词典中是否有 '</s>': {'</s>' in words}")
    if '</s>' in words:
        word_id = model.get_word_id('</s>')
        print(f"'</s>' 的 word_id: {word_id}")
    
    # 查看 getLine 的结果
    try:
        processed = text
        if processed.find("\n") == -1:
            processed += "\n"
        words_in_line, labels_in_line = model.get_line(processed)
        print(f"getLine 结果: words={words_in_line}, labels={labels_in_line}")
        print(f"words 数量: {len(words_in_line)}")
    except Exception as e:
        print(f"getLine 错误: {e}")

def main():
    model = fasttext.load_model("/Users/pkcha/fastText/test_model.bin")
    
    print("=" * 80)
    print("调试分析不一致的原因")
    print("=" * 80)
    
    # 测试 1: 空文件 vs 空字符串
    print("\n" + "=" * 60)
    print("测试 1: 空文件 vs 空字符串")
    print("=" * 60)
    
    # 空文件
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        empty_file = f.name
    cli_empty_file = test_cli_file(empty_file, "")
    print(f"CLI 空文件: {repr(cli_empty_file)}")
    os.unlink(empty_file)
    
    # 只有换行的文件
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        f.write("\n")
        newline_file = f.name
    cli_newline_file = test_cli_file(newline_file, "\n")
    print(f"CLI 只有换行: {repr(cli_newline_file)}")
    os.unlink(newline_file)
    
    # Python 空字符串
    print(f"Python 空字符串: {model.predict('')}")
    
    # 调试空字符串
    debug_predict_line("", model)
    
    # 测试 2: 正常文本
    print("\n" + "=" * 60)
    print("测试 2: 正常文本")
    print("=" * 60)
    
    text = "i love this movie"
    
    # CLI: 文本末尾不带换行
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, newline='') as f:
        f.write(text)
        no_newline_file = f.name
    cli_no_newline = test_cli_file(no_newline_file, text)
    print(f"CLI 文本不带换行: {repr(cli_no_newline)}")
    os.unlink(no_newline_file)
    
    # CLI: 文本末尾带换行
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, newline='') as f:
        f.write(text + "\n")
        with_newline_file = f.name
    cli_with_newline = test_cli_file(with_newline_file, text + "\n")
    print(f"CLI 文本带换行: {repr(cli_with_newline)}")
    os.unlink(with_newline_file)
    
    # Python
    print(f"Python: {model.predict(text)}")
    
    debug_predict_line(text, model)

if __name__ == "__main__":
    main()
