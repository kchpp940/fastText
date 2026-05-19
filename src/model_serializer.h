/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>

namespace fasttext {

enum class CheckModelResult {
  Success,
  InvalidMagic,
  PlannedVersion,
  UnsupportedVersion,
  UnknownVersion,
};

struct ModelCheckResult {
  CheckModelResult status;
  int32_t version;
  std::string errorMessage;

  bool isSuccess() const {
    return status == CheckModelResult::Success;
  }
};

class ModelSerializer {
 public:
  static void signModel(std::ostream& out);
  static ModelCheckResult checkModel(std::istream& in);
  static std::string getFileMagicString();
};

} // namespace fasttext
