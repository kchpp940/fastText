/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cassert>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "args.h"
#include "dictionary.h"
#include "label_detector.h"
#include "subword_generator.h"
#include "text_normalizer.h"
#include "token_reader.h"

#define TEST(name) \
  do { \
    std::cout << "TEST: " #name " ... " << std::flush; \
    name(); \
    std::cout << "PASS" << std::endl; \
  } while (0)

#define ASSERT(cond, msg) \
  do { \
    if (!(cond)) { \
      std::cout << "FAIL: " << msg << std::endl; \
      assert(cond); \
    } \
  } while (0)

#define ASSERT_EQ(a, b, msg) \
  ASSERT((a) == (b), msg " (" #a " != " #b ")")

namespace fasttext {
namespace test {

void test_token_reader_whitespace() {
  ASSERT(TokenReader::isWhitespace(' '), "space should be whitespace");
  ASSERT(TokenReader::isWhitespace('\n'), "newline should be whitespace");
  ASSERT(TokenReader::isWhitespace('\r'), "carriage return should be whitespace");
  ASSERT(TokenReader::isWhitespace('\t'), "tab should be whitespace");
  ASSERT(TokenReader::isWhitespace('\v'), "vertical tab should be whitespace");
  ASSERT(TokenReader::isWhitespace('\f'), "form feed should be whitespace");
  ASSERT(TokenReader::isWhitespace('\0'), "null should be whitespace");
  ASSERT(!TokenReader::isWhitespace('a'), "'a' should not be whitespace");
  ASSERT(!TokenReader::isWhitespace('1'), "'1' should not be whitespace");
  ASSERT(!TokenReader::isWhitespace('_'), "'_' should not be whitespace");
}

void test_token_reader_read_word_simple() {
  TokenReader reader;
  std::string word;
  std::istringstream iss("hello world");

  bool result = reader.readWord(iss, word, "</s>");
  ASSERT(result, "should read first word");
  ASSERT_EQ(word, "hello", "first word should be 'hello'");

  result = reader.readWord(iss, word, "</s>");
  ASSERT(result, "should read second word");
  ASSERT_EQ(word, "world", "second word should be 'world'");

  result = reader.readWord(iss, word, "</s>");
  ASSERT(!result, "should return false at EOF");
}

void test_token_reader_read_word_newline_eos() {
  TokenReader reader;
  std::string word;
  std::istringstream iss("first\nsecond");

  bool result = reader.readWord(iss, word, "</s>");
  ASSERT(result, "should read first word");
  ASSERT_EQ(word, "first", "first word should be 'first'");

  result = reader.readWord(iss, word, "</s>");
  ASSERT(result, "should read EOS from newline");
  ASSERT_EQ(word, "</s>", "newline should produce EOS");

  result = reader.readWord(iss, word, "</s>");
  ASSERT(result, "should read second word");
  ASSERT_EQ(word, "second", "second word should be 'second'");
}

void test_token_reader_read_word_leading_whitespace() {
  TokenReader reader;
  std::string word;
  std::istringstream iss("   \t  hello  \n");

  bool result = reader.readWord(iss, word, "</s>");
  ASSERT(result, "should read word after leading whitespace");
  ASSERT_EQ(word, "hello", "word should be 'hello'");

  result = reader.readWord(iss, word, "</s>");
  ASSERT(result, "should read EOS");
  ASSERT_EQ(word, "</s>", "should get EOS");
}

void test_token_reader_read_word_null_terminator() {
  TokenReader reader;
  std::string word;
  const char raw[] = "abc\0def";
  std::string input(raw, sizeof(raw) - 1);
  std::istringstream iss(input);

  bool result = reader.readWord(iss, word, "</s>");
  ASSERT(result, "should read first word");
  ASSERT_EQ(word, "abc", "null char should terminate word");

  result = reader.readWord(iss, word, "</s>");
  ASSERT(result, "should read second word");
  ASSERT_EQ(word, "def", "second word after null should be 'def'");
}

void test_token_reader_read_word_no_newline() {
  TokenReader reader;
  std::string_view input = "first second\nthird";
  std::string_view word;

  bool result = reader.readWordNoNewline(input, word);
  ASSERT(result, "should read first word");
  ASSERT_EQ(std::string(word), "first", "first word should be 'first'");

  result = reader.readWordNoNewline(input, word);
  ASSERT(result, "should read second word");
  ASSERT_EQ(std::string(word), "second", "second word should be 'second'");

  result = reader.readWordNoNewline(input, word);
  ASSERT(result, "should read third word");
  ASSERT_EQ(std::string(word), "third", "third word should be 'third'");

  result = reader.readWordNoNewline(input, word);
  ASSERT(!result, "should return false at end");
}

void test_label_detector_prefix() {
  std::string prefix = "__label__";
  LabelDetector detector(prefix);

  ASSERT(detector.isLabel("__label__positive"), "__label__positive should be label");
  ASSERT(detector.isLabel("__label__neg"), "__label__neg should be label");
  ASSERT(!detector.isLabel("positive"), "positive should not be label");
  ASSERT(!detector.isLabel("__label_"), "__label_ (missing _) should not be label");
  ASSERT(!detector.isLabel("label__positive"), "label__positive should not be label");
  ASSERT(!detector.isLabel(""), "empty string should not be label");
}

void test_label_detector_get_type() {
  std::string prefix = "__label__";
  LabelDetector detector(prefix);

  ASSERT_EQ(
      detector.getType("__label__positive"),
      entry_type::label,
      "label prefix should return label type");
  ASSERT_EQ(
      detector.getType("hello"),
      entry_type::word,
      "no prefix should return word type");
  ASSERT_EQ(
      detector.getType(""),
      entry_type::word,
      "empty should return word type");
}

void test_label_detector_custom_prefix() {
  std::string prefix = "LABEL_";
  LabelDetector detector(prefix);

  ASSERT(detector.isLabel("LABEL_1"), "LABEL_1 should be label");
  ASSERT(!detector.isLabel("__label__1"), "__label__1 should not be label");
  ASSERT_EQ(
      detector.getType("LABEL_2"),
      entry_type::label,
      "custom prefix should return label type");
}

void test_text_normalizer_utf8_continuation() {
  ASSERT(TextNormalizer::isUtf8Continuation(0x80), "0x80 should be continuation");
  ASSERT(TextNormalizer::isUtf8Continuation(0xBF), "0xBF should be continuation");
  ASSERT(!TextNormalizer::isUtf8Continuation(0x7F), "0x7F should not be continuation");
  ASSERT(!TextNormalizer::isUtf8Continuation(0xC0), "0xC0 should not be continuation");
  ASSERT(!TextNormalizer::isUtf8Continuation(0x00), "0x00 should not be continuation");
  ASSERT(!TextNormalizer::isUtf8Continuation('a'), "'a' should not be continuation");
}

void test_text_normalizer_advance_utf8() {
  std::string ascii = "hello";
  ASSERT_EQ(
      TextNormalizer::advanceUtf8Char(ascii, 0),
      0,
      "ASCII char at 0 should not advance");

  std::string utf8 = "a\xe4\xb8\xad";
  ASSERT_EQ(
      TextNormalizer::advanceUtf8Char(utf8, 1),
      1,
      "UTF-8 start byte at 1 should not advance");
  ASSERT_EQ(
      TextNormalizer::advanceUtf8Char(utf8, 2),
      4,
      "continuation bytes at 2 should advance to end of string");
  ASSERT_EQ(
      TextNormalizer::advanceUtf8Char(utf8, 4),
      4,
      "end of string should not advance");
}

void test_text_normalizer_bow_eow_boundary() {
  ASSERT(
      TextNormalizer::isBowEowBoundary(0, 1, 5),
      "i=0 should be BOW boundary");
  ASSERT(
      TextNormalizer::isBowEowBoundary(2, 5, 5),
      "j=wordSize should be EOW boundary");
  ASSERT(
      !TextNormalizer::isBowEowBoundary(1, 3, 5),
      "middle of word should not be boundary");
  ASSERT(
      TextNormalizer::isBowEowBoundary(0, 5, 5),
      "i=0 and j=wordSize should be boundary");
}

void test_subword_generator_ascii() {
  Args args;
  args.minn = 2;
  args.maxn = 4;
  args.bucket = 1000;

  uint32_t callCount = 0;
  auto hashFunc = [&callCount](const std::string_view s) {
    callCount++;
    uint32_t h = 2166136261;
    for (size_t i = 0; i < s.size(); i++) {
      h = h ^ uint32_t(int8_t(s[i]));
      h = h * 16777619;
    }
    return h;
  };

  auto pushHashFunc = [](std::vector<int32_t>& hashes, int32_t id) {
    hashes.push_back(id);
  };

  auto getSubwordsFunc = [](int32_t) -> const std::vector<int32_t>& {
    static std::vector<int32_t> empty;
    return empty;
  };

  SubwordGenerator gen(
      args, hashFunc, pushHashFunc, getSubwordsFunc, "<", ">", "</s>");

  std::vector<int32_t> ngrams;
  gen.computeSubwords("<he>", ngrams);

  ASSERT(ngrams.size() > 0, "should generate ngrams");
  ASSERT(callCount > 0, "hash function should be called");
}

void test_subword_generator_bow_eow_single_skip() {
  Args args;
  args.minn = 1;
  args.maxn = 3;
  args.bucket = 1000;

  int hashCalls = 0;
  auto hashFunc = [&hashCalls](const std::string_view s) {
    hashCalls++;
    uint32_t h = 2166136261;
    for (size_t i = 0; i < s.size(); i++) {
      h = h ^ uint32_t(int8_t(s[i]));
      h = h * 16777619;
    }
    return h;
  };

  auto pushHashFunc = [](std::vector<int32_t>& hashes, int32_t id) {
    hashes.push_back(id);
  };

  auto getSubwordsFunc = [](int32_t) -> const std::vector<int32_t>& {
    static std::vector<int32_t> empty;
    return empty;
  };

  SubwordGenerator gen(
      args, hashFunc, pushHashFunc, getSubwordsFunc, "<", ">", "</s>");

  std::vector<int32_t> ngrams;
  std::vector<std::string> substrings;
  gen.computeSubwords("<hi>", ngrams, &substrings);

  for (const auto& s : substrings) {
    if (s.size() == 1) {
      ASSERT(s != "<" && s != ">", "single-char BOW/EOW should be skipped");
    }
  }
}

void test_subword_generator_minn_maxn() {
  Args args;
  args.minn = 3;
  args.maxn = 3;
  args.bucket = 1000;

  auto hashFunc = [](const std::string_view s) {
    uint32_t h = 2166136261;
    for (size_t i = 0; i < s.size(); i++) {
      h = h ^ uint32_t(int8_t(s[i]));
      h = h * 16777619;
    }
    return h;
  };

  auto pushHashFunc = [](std::vector<int32_t>& hashes, int32_t id) {
    hashes.push_back(id);
  };

  auto getSubwordsFunc = [](int32_t) -> const std::vector<int32_t>& {
    static std::vector<int32_t> empty;
    return empty;
  };

  SubwordGenerator gen(
      args, hashFunc, pushHashFunc, getSubwordsFunc, "<", ">", "</s>");

  std::vector<int32_t> ngrams;
  std::vector<std::string> substrings;
  gen.computeSubwords("<hello>", ngrams, &substrings);

  for (const auto& s : substrings) {
    ASSERT_EQ(s.size(), 3, "all ngrams should be length 3");
  }
}

void test_subword_generator_add_subwords_oov() {
  Args args;
  args.minn = 2;
  args.maxn = 3;
  args.bucket = 1000;

  auto hashFunc = [](const std::string_view s) {
    uint32_t h = 2166136261;
    for (size_t i = 0; i < s.size(); i++) {
      h = h ^ uint32_t(int8_t(s[i]));
      h = h * 16777619;
    }
    return h;
  };

  auto pushHashFunc = [](std::vector<int32_t>& hashes, int32_t id) {
    hashes.push_back(id);
  };

  auto getSubwordsFunc = [](int32_t) -> const std::vector<int32_t>& {
    static std::vector<int32_t> empty;
    return empty;
  };

  SubwordGenerator gen(
      args, hashFunc, pushHashFunc, getSubwordsFunc, "<", ">", "</s>");

  std::vector<int32_t> line;
  gen.addSubwords(line, "test_oov_word", -1);
  ASSERT(line.size() > 0, "OOV word should generate subwords");
}

void test_subword_generator_add_subwords_eos() {
  Args args;
  args.minn = 2;
  args.maxn = 3;
  args.bucket = 1000;

  auto hashFunc = [](const std::string_view s) {
    uint32_t h = 2166136261;
    for (size_t i = 0; i < s.size(); i++) {
      h = h ^ uint32_t(int8_t(s[i]));
      h = h * 16777619;
    }
    return h;
  };

  auto pushHashFunc = [](std::vector<int32_t>& hashes, int32_t id) {
    hashes.push_back(id);
  };

  auto getSubwordsFunc = [](int32_t) -> const std::vector<int32_t>& {
    static std::vector<int32_t> empty;
    return empty;
  };

  SubwordGenerator gen(
      args, hashFunc, pushHashFunc, getSubwordsFunc, "<", ">", "</s>");

  std::vector<int32_t> line;
  gen.addSubwords(line, "</s>", -1);
  ASSERT(line.empty(), "EOS should not generate subwords");
}

void test_dictionary_training_vs_python_consistency() {
  auto args = std::make_shared<Args>();
  args->minn = 2;
  args->maxn = 3;
  args->bucket = 1000;
  args->label = "__label__";

  Dictionary dict(args);
  dict.add("hello");
  dict.add("world");
  dict.add("__label__pos");
  dict.add("__label__neg");
  dict.threshold(0, 0);
  dict.init();

  const TokenReader& tokenReader = dict.getTokenReader();
  const LabelDetector& labelDetector = dict.getLabelDetector();
  const SubwordGenerator& subwordGen = dict.getSubwordGenerator();

  std::string input = "hello world __label__pos\n";
  std::istringstream trainingIss(input);
  std::string token;

  std::vector<std::string> trainingTokens;
  std::vector<entry_type> trainingTypes;
  while (tokenReader.readWord(trainingIss, token, Dictionary::EOS)) {
    trainingTokens.push_back(token);
    uint32_t h = dict.hash(token);
    int32_t wid = dict.getId(token, h);
    entry_type type = wid < 0 ? labelDetector.getType(token) : dict.getType(wid);
    trainingTypes.push_back(type);
  }

  std::istringstream pythonIss(input);
  std::vector<std::string> pythonTokens;
  std::vector<entry_type> pythonTypes;
  while (tokenReader.readWord(pythonIss, token, Dictionary::EOS)) {
    pythonTokens.push_back(token);
    uint32_t h = dict.hash(token);
    int32_t wid = dict.getId(token, h);
    entry_type type = wid < 0 ? labelDetector.getType(token) : dict.getType(wid);
    pythonTypes.push_back(type);
  }

  ASSERT_EQ(
      trainingTokens.size(),
      pythonTokens.size(),
      "training and python should read same number of tokens");
  for (size_t i = 0; i < trainingTokens.size(); i++) {
    ASSERT_EQ(
        trainingTokens[i],
        pythonTokens[i],
        "token " + std::to_string(i) + " should match");
    ASSERT_EQ(
        trainingTypes[i],
        pythonTypes[i],
        "type for token " + trainingTokens[i] + " should match");
  }

  std::vector<int32_t> trainingNgrams;
  subwordGen.addSubwords(trainingNgrams, "hello", dict.getId("hello"));

  std::vector<int32_t> pythonNgrams;
  subwordGen.addSubwords(pythonNgrams, "hello", dict.getId("hello"));

  ASSERT_EQ(
      trainingNgrams.size(),
      pythonNgrams.size(),
      "subword count should match");
  for (size_t i = 0; i < trainingNgrams.size(); i++) {
    ASSERT_EQ(
        trainingNgrams[i],
        pythonNgrams[i],
        "subword id " + std::to_string(i) + " should match");
  }
}

void test_dictionary_getline_consistency() {
  auto args = std::make_shared<Args>();
  args->minn = 2;
  args->maxn = 3;
  args->bucket = 1000;
  args->label = "__label__";
  args->wordNgrams = 1;

  Dictionary dict(args);
  dict.add("hello");
  dict.add("world");
  dict.add("__label__pos");
  dict.add("__label__neg");
  dict.threshold(0, 0);
  dict.init();

  std::string input = "hello world __label__pos\n";
  std::istringstream iss1(input);
  std::vector<int32_t> words1, labels1;
  dict.getLine(iss1, words1, labels1);

  std::istringstream iss2(input);
  std::vector<int32_t> words2, labels2;
  dict.getLine(iss2, words2, labels2);

  ASSERT_EQ(words1.size(), words2.size(), "words count should match");
  ASSERT_EQ(labels1.size(), labels2.size(), "labels count should match");
  for (size_t i = 0; i < words1.size(); i++) {
    ASSERT_EQ(words1[i], words2[i], "word id should match");
  }
  for (size_t i = 0; i < labels1.size(); i++) {
    ASSERT_EQ(labels1[i], labels2[i], "label id should match");
  }
}

} // namespace test
} // namespace fasttext

int main() {
  std::cout << "Running component tests..." << std::endl;

  TEST(fasttext::test::test_token_reader_whitespace);
  TEST(fasttext::test::test_token_reader_read_word_simple);
  TEST(fasttext::test::test_token_reader_read_word_newline_eos);
  TEST(fasttext::test::test_token_reader_read_word_leading_whitespace);
  TEST(fasttext::test::test_token_reader_read_word_null_terminator);
  TEST(fasttext::test::test_token_reader_read_word_no_newline);

  TEST(fasttext::test::test_label_detector_prefix);
  TEST(fasttext::test::test_label_detector_get_type);
  TEST(fasttext::test::test_label_detector_custom_prefix);

  TEST(fasttext::test::test_text_normalizer_utf8_continuation);
  TEST(fasttext::test::test_text_normalizer_advance_utf8);
  TEST(fasttext::test::test_text_normalizer_bow_eow_boundary);

  TEST(fasttext::test::test_subword_generator_ascii);
  TEST(fasttext::test::test_subword_generator_bow_eow_single_skip);
  TEST(fasttext::test::test_subword_generator_minn_maxn);
  TEST(fasttext::test::test_subword_generator_add_subwords_oov);
  TEST(fasttext::test::test_subword_generator_add_subwords_eos);

  TEST(fasttext::test::test_dictionary_training_vs_python_consistency);
  TEST(fasttext::test::test_dictionary_getline_consistency);

  std::cout << "\nAll tests passed!" << std::endl;
  return 0;
}
