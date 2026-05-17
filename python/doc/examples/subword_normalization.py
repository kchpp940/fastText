#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright (c) 2016-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import fasttext

# Load or train a model
# For this example, we'll use a small training file
# First, let's create a simple training file
with open('example_training.txt', 'w') as f:
    f.write("hello world\n")
    f.write("this is a test\n")
    f.write("café coffee\n")
    f.write("中文 测试\n")

# Train a simple unsupervised model
model = fasttext.train_unsupervised(
    'example_training.txt',
    model='skipgram',
    minn=2,
    maxn=5,
    epoch=1,
    verbose=0
)

print("=" * 60)
print("Subword Normalization Examples")
print("=" * 60)

# Example 1: Token length truncation
print("\n1. Token Length Truncation")
print("-" * 40)
long_word = 'a' * 2000
print(f"Input word length: {len(long_word)} characters")
normalized = model.normalize_token(long_word)
print(f"Normalized length: {len(normalized)} characters")
print(f"Truncated to 1024 bytes: {len(normalized) == 1024}")

# Example 2: Invalid UTF-8 cleaning
print("\n2. Invalid UTF-8 Byte Cleaning")
print("-" * 40)
# Create a word with invalid UTF-8 bytes
word_with_invalid = 'caf\xe9\xfftest'  # 0xff is invalid UTF-8
print(f"Input: {repr(word_with_invalid)}")
normalized = model.normalize_token(word_with_invalid)
print(f"Normalized: {repr(normalized)}")
print(f"Invalid byte 0xff removed: {'\xff' not in normalized}")

# Example 3: Consistency between different API calls
print("\n3. Consistency Across API Calls")
print("-" * 40)
test_word = 'HelloWorld123\xff'
print(f"Test word: {repr(test_word)}")

# Get subwords directly
subwords1, indices1 = model.get_subwords(test_word)

# Normalize first, then get subwords
normalized = model.normalize_token(test_word)
subwords2, indices2 = model.get_subwords(normalized)

print(f"Direct call subwords: {len(subwords1)} subwords")
print(f"Pre-normalized subwords: {len(subwords2)} subwords")
print(f"Results identical: {indices1 == indices2}")
print(f"Subwords match: {subwords1 == subwords2}")

# Example 4: Unicode handling
print("\n4. Unicode Character Handling")
print("-" * 40)
unicode_words = ['café', '中文', '日本語', 'Über', 'café\xffinvalid']
for word in unicode_words:
    normalized = model.normalize_token(word)
    subwords, _ = model.get_subwords(word)
    print(f"  {repr(word):20} -> {repr(normalized):20} ({len(subwords)} subwords)")

# Example 5: Null character as delimiter
print("\n5. Null Character as Delimiter")
print("-" * 40)
text_with_null = 'hello\x00world test'
tokens = model.tokenize(text_with_null)
print(f"Input: {repr(text_with_null)}")
print(f"Tokens: {tokens}")
print(f"Null char splits tokens: {tokens == ['hello', 'world', 'test']}")

# Example 6: Word vector consistency
print("\n6. Word Vector Consistency")
print("-" * 40)
word = 'café\xff'  # With invalid byte
vec1 = model.get_word_vector(word)
normalized = model.normalize_token(word)
vec2 = model.get_word_vector(normalized)

import numpy as np
vectors_equal = np.allclose(vec1, vec2)
print(f"Raw word vector and normalized vector are equal: {vectors_equal}")

print("\n" + "=" * 60)
print("All examples completed successfully!")
print("=" * 60)
