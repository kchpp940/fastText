import os
import glob

# =============================================================================
#  Python 包发布配置清单 - 唯一真实来源 (Single Source of Truth)
# =============================================================================
# 所有与 Python 包发布相关的配置都集中在此文件中
#
# 自动同步流程:
#   1. 修改此文件中的配置
#   2. 运行 `python scripts/sync_config.py --fix` 自动同步到所有配置文件
#   3. 运行 `python scripts/make_release.py` 构建发布包
#
# 同步的文件包括:
#   - pyproject.toml: 版本号、依赖、描述、分类器等元信息
#   - python/fasttext_module/fasttext/__version__.py: 运行时版本号
#   - MANIFEST.in: sdist 文件清单
#
# setup.py 直接从此文件读取扩展配置进行 C++ 编译
# =============================================================================

# -----------------------------------------------------------------------------
# 包元信息
# -----------------------------------------------------------------------------
NAME = "fasttext"
VERSION = "0.9.2"
DESCRIPTION = "fasttext Python bindings"
AUTHOR = "Onur Celebi"
AUTHOR_EMAIL = "celebio@fb.com"
URL = "https://github.com/facebookresearch/fastText"
LICENSE = "MIT"
REQUIRES_PYTHON = ">=3.6"

# -----------------------------------------------------------------------------
# 依赖
# -----------------------------------------------------------------------------
INSTALL_REQUIRES = [
    "pybind11>=2.2",
    "numpy",
]

BUILD_REQUIRES = [
    "setuptools>=61.0",
    "wheel",
    "pybind11>=2.2",
]

# -----------------------------------------------------------------------------
# 包结构
# -----------------------------------------------------------------------------
PACKAGE_DIR = {"": "python/fasttext_module"}
PACKAGES = [
    "fasttext",
    "fasttext.util",
    "fasttext.tests",
]

# -----------------------------------------------------------------------------
# Package Data - 包内需要包含的非 Python 文件
# -----------------------------------------------------------------------------
PACKAGE_DATA = {
    "fasttext": [
        "pybind/*.cc",
    ],
}

# -----------------------------------------------------------------------------
# C++ 扩展配置
# -----------------------------------------------------------------------------
FASTTEXT_SRC_DIR = "src"
PYBIND_SRC = "python/fasttext_module/fasttext/pybind/fasttext_pybind.cc"
EXTENSION_NAME = "fasttext_pybind"


def get_fasttext_sources():
    """获取 fasttext C++ 源文件列表"""
    src_files = glob.glob(os.path.join(FASTTEXT_SRC_DIR, "*.cc"))
    return sorted(src_files)


def get_extension_sources():
    """获取扩展模块的所有源文件（pybind 绑定 + fasttext 源码）"""
    return [PYBIND_SRC] + get_fasttext_sources()


def get_include_dirs():
    """获取头文件目录"""
    return [
        FASTTEXT_SRC_DIR,
    ]


# -----------------------------------------------------------------------------
# 编译选项
# -----------------------------------------------------------------------------
EXTRA_COMPILE_ARGS_RELEASE = [
    "-O3",
    "-funroll-loops",
    "-pthread",
    "-march=native",
]

EXTRA_COMPILE_ARGS_COVERAGE = [
    "-O0",
    "-fno-inline",
    "-fprofile-arcs",
    "-pthread",
    "-march=native",
]

# -----------------------------------------------------------------------------
# MANIFEST.in 配置 - sdist 分发时需要额外包含的文件
# -----------------------------------------------------------------------------
MANIFEST_INCLUDES = [
    "LICENSE",
    "README.md",
    "Makefile",
    "CMakeLists.txt",
    "build_config.py",
]

MANIFEST_RECURSIVE_INCLUDES = [
    ("src", ["*.cc", "*.h"]),
    ("python", ["*.md", "*.rst"]),
    ("python/fasttext_module/fasttext/pybind", ["*.cc"]),
]

# -----------------------------------------------------------------------------
# 分类器与关键词
# -----------------------------------------------------------------------------
CLASSIFIERS = [
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Developers",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.6",
    "Programming Language :: Python :: 3.7",
    "Programming Language :: Python :: 3.8",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Programming Language :: Python :: 3.13",
    "Topic :: Software Development",
    "Topic :: Scientific/Engineering",
    "Operating System :: Microsoft :: Windows",
    "Operating System :: POSIX",
    "Operating System :: Unix",
    "Operating System :: MacOS",
]

KEYWORDS = [
    "fasttext",
    "nlp",
    "word-embeddings",
    "text-classification",
]
