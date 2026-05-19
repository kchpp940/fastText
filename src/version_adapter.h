/**
 * Copyright (c) 2016-present, Facebook, Inc.
 * All rights reserved.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace fasttext {

class Args;

class IVersionAdapter {
 public:
  virtual ~IVersionAdapter() = default;
  virtual int32_t getVersion() const = 0;
  virtual void applyCompatibility(Args& args) const = 0;
  virtual bool shouldWarnOnLoad() const = 0;
  virtual std::string getLoadWarning() const = 0;
};

class VersionAdapterFactory {
 public:
  static std::unique_ptr<IVersionAdapter> create(int32_t version);
};

} // namespace fasttext
