#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <cassert>
#include <set>

#include "args.h"
#include "dictionary.h"
#include "fasttext.h"

using namespace fasttext;

void testNormalizeTokenBasic() {
    std::string input = "hello";
    std::string normalized = Dictionary::normalizeToken(input);
    assert(normalized == "hello");

    std::string empty = "";
    std::string normalizedEmpty = Dictionary::normalizeToken(empty);
    assert(normalizedEmpty == "");

    std::cout << "testNormalizeTokenBasic PASSED" << std::endl;
}

void testNormalizeTokenLongWord() {
    std::string longWord(2048, 'a');
    std::string normalized = Dictionary::normalizeToken(longWord);
    assert(normalized.size() == Dictionary::MAX_WORD_SIZE);

    std::cout << "testNormalizeTokenLongWord PASSED" << std::endl;
}

void testNormalizeTokenInvalidUtf8() {
    std::string invalidUtf8 = "a\xff\x80\x80\x80test";
    std::string normalized = Dictionary::normalizeToken(invalidUtf8);
    assert(normalized == "atest");

    std::string invalidStart = "\xc0\xc1test";
    std::string normalized2 = Dictionary::normalizeToken(invalidStart);
    assert(normalized2 == "test");

    std::cout << "testNormalizeTokenInvalidUtf8 PASSED" << std::endl;
}

void testNormalizeTokenUnicode() {
    std::string unicode = "café";
    std::string normalized = Dictionary::normalizeToken(unicode);
    assert(normalized == "café");

    std::string chinese = "中文";
    std::string normalized2 = Dictionary::normalizeToken(chinese);
    assert(normalized2 == "中文");

    std::cout << "testNormalizeTokenUnicode PASSED" << std::endl;
}

void testNullCharHandling() {
    auto args = std::make_shared<Args>();
    args->minn = 2;
    args->maxn = 5;
    args->bucket = 1000000;
    args->label = "__label__";

    Dictionary dict(args);

    std::string input = "hello\x00world test";
    std::stringstream in(input);

    std::string token;
    std::vector<std::string> tokens;
    while (dict.readWord(in, token)) {
        tokens.push_back(token);
    }

    assert(tokens.size() == 3);
    assert(tokens[0] == "hello");
    assert(tokens[1] == "world");
    assert(tokens[2] == "test");

    std::cout << "testNullCharHandling PASSED" << std::endl;
}

void testUnicodeSubwordsConsistency() {
    auto args = std::make_shared<Args>();
    args->minn = 2;
    args->maxn = 4;
    args->bucket = 1000000;
    args->label = "__label__";

    Dictionary dict(args);

    dict.add("café");
    dict.add("coffee");
    dict.init();

    std::vector<int32_t> ngrams1 = dict.getSubwords("café");
    std::vector<int32_t> ngrams2;
    std::vector<std::string> substrings;
    dict.getSubwords("café", ngrams2, substrings);

    assert(ngrams1.size() == ngrams2.size());
    for (size_t i = 0; i < ngrams1.size(); i++) {
        assert(ngrams1[i] == ngrams2[i]);
    }

    std::cout << "testUnicodeSubwordsConsistency PASSED" << std::endl;
}

void testLongWordTruncation() {
    auto args = std::make_shared<Args>();
    args->minn = 2;
    args->maxn = 5;
    args->bucket = 1000000;
    args->label = "__label__";

    Dictionary dict(args);

    std::string longWord(2048, 'a');
    std::string input = longWord + " test";
    std::stringstream in(input);

    std::string token;
    dict.readWord(in, token);
    assert(token.size() == Dictionary::MAX_WORD_SIZE);

    dict.add(token);
    dict.init();

    std::vector<int32_t> ngrams = dict.getSubwords(token);
    assert(ngrams.size() > 0);

    std::cout << "testLongWordTruncation PASSED" << std::endl;
}

void testSubwordsConsistencyOOV() {
    auto args = std::make_shared<Args>();
    args->minn = 2;
    args->maxn = 4;
    args->bucket = 1000000;
    args->label = "__label__";

    Dictionary dict(args);
    dict.init();

    std::string oovWord = "oovword";
    std::vector<int32_t> oovNgrams1 = dict.getSubwords(oovWord);

    std::vector<int32_t> oovNgrams2;
    std::vector<std::string> substrings;
    dict.getSubwords(oovWord, oovNgrams2, substrings);

    assert(oovNgrams1.size() == oovNgrams2.size());
    for (size_t i = 0; i < oovNgrams1.size(); i++) {
        assert(oovNgrams1[i] == oovNgrams2[i]);
    }

    std::cout << "testSubwordsConsistencyOOV PASSED" << std::endl;
}

void testInvalidUtf8Handling() {
    auto args = std::make_shared<Args>();
    args->minn = 2;
    args->maxn = 4;
    args->bucket = 1000000;
    args->label = "__label__";

    Dictionary dict(args);
    dict.init();

    std::string invalidUtf8 = "a\xff\x80\x80\x80test";
    std::vector<int32_t> ngrams = dict.getSubwords(invalidUtf8);

    std::string expected = "atest";
    std::vector<int32_t> expectedNgrams = dict.getSubwords(expected);
    assert(ngrams.size() == expectedNgrams.size());

    std::cout << "testInvalidUtf8Handling PASSED (no crash), ngrams size: " << ngrams.size() << std::endl;
}

void testSaveLoadConsistency() {
    {
        auto args = std::make_shared<Args>();
        args->minn = 3;
        args->maxn = 5;
        args->bucket = 2000;
        args->label = "__label__";

        Dictionary dict(args);
        dict.add("hello");
        dict.add("world");
        dict.add("café");
        dict.init();

        std::stringstream ss;
        dict.save(ss);

        Dictionary dict2(args, ss);

        std::vector<int32_t> ngrams1 = dict.getSubwords("hello");
        std::vector<int32_t> ngrams2 = dict2.getSubwords("hello");

        assert(ngrams1.size() == ngrams2.size());
        for (size_t i = 0; i < ngrams1.size(); i++) {
            assert(ngrams1[i] == ngrams2[i]);
        }

        std::vector<int32_t> ngrams3 = dict.getSubwords("café");
        std::vector<int32_t> ngrams4 = dict2.getSubwords("café");

        assert(ngrams3.size() == ngrams4.size());
        for (size_t i = 0; i < ngrams3.size(); i++) {
            assert(ngrams3[i] == ngrams4[i]);
        }
    }

    std::cout << "testSaveLoadConsistency PASSED" << std::endl;
}

void testAddWithNormalization() {
    auto args = std::make_shared<Args>();
    args->minn = 2;
    args->maxn = 4;
    args->bucket = 1000000;
    args->label = "__label__";

    Dictionary dict(args);

    std::string invalidWord = "test\xffinvalid";
    dict.add(invalidWord);
    dict.init();

    std::string expectedNormalized = Dictionary::normalizeToken(invalidWord);
    int32_t id = dict.getId(expectedNormalized);
    assert(id >= 0);

    std::vector<int32_t> ngrams1 = dict.getSubwords(invalidWord);
    std::vector<int32_t> ngrams2 = dict.getSubwords(expectedNormalized);
    assert(ngrams1.size() == ngrams2.size());

    std::cout << "testAddWithNormalization PASSED" << std::endl;
}

void testAllPathsUseNormalization() {
    auto args = std::make_shared<Args>();
    args->minn = 2;
    args->maxn = 4;
    args->bucket = 1000000;
    args->label = "__label__";

    Dictionary dict(args);
    dict.init();

    std::string rawInput = "café\xfftest";
    std::string normalized = Dictionary::normalizeToken(rawInput);

    std::vector<int32_t> ngrams1 = dict.getSubwords(rawInput);
    std::vector<int32_t> ngrams2 = dict.getSubwords(normalized);

    assert(ngrams1.size() == ngrams2.size());
    for (size_t i = 0; i < ngrams1.size(); i++) {
        assert(ngrams1[i] == ngrams2[i]);
    }

    std::cout << "testAllPathsUseNormalization PASSED" << std::endl;
}

int main() {
    testNormalizeTokenBasic();
    testNormalizeTokenLongWord();
    testNormalizeTokenInvalidUtf8();
    testNormalizeTokenUnicode();
    testNullCharHandling();
    testUnicodeSubwordsConsistency();
    testLongWordTruncation();
    testSubwordsConsistencyOOV();
    testInvalidUtf8Handling();
    testSaveLoadConsistency();
    testAddWithNormalization();
    testAllPathsUseNormalization();

    std::cout << "\nAll tests PASSED!" << std::endl;
    return 0;
}
