#!/usr/bin/env python
"""
Python 包发布配置同步与校验工具

从 build_config.py 作为唯一真相源，自动同步所有配置文件。

用法:
    python scripts/sync_config.py           # 校验所有配置，不一致则失败
    python scripts/sync_config.py --fix     # 自动同步所有配置文件
    python scripts/sync_config.py --check   # 仅校验，不修改（默认行为）

在 CI/CD 或发布脚本中使用:
    python scripts/sync_config.py || exit 1
"""
import os
import sys
import re
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from build_config import (
    VERSION,
    NAME,
    DESCRIPTION,
    AUTHOR,
    AUTHOR_EMAIL,
    URL,
    LICENSE,
    REQUIRES_PYTHON,
    INSTALL_REQUIRES,
    BUILD_REQUIRES,
    CLASSIFIERS,
    KEYWORDS,
    PACKAGE_DATA,
    MANIFEST_INCLUDES,
    MANIFEST_RECURSIVE_INCLUDES,
)


def read_file(path):
    with open(path, "r") as f:
        return f.read()


def write_file(path, content):
    with open(path, "w") as f:
        f.write(content)


def get_project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# =============================================================================
# pyproject.toml 同步
# =============================================================================

def update_pyproject_version(content):
    """更新 pyproject.toml 中的版本号"""
    return re.sub(
        r'version\s*=\s*"[^"]+"',
        f'version = "{VERSION}"',
        content,
        count=1,
    )


def update_pyproject_description(content):
    """更新 pyproject.toml 中的描述"""
    return re.sub(
        r'description\s*=\s*"[^"]+"',
        f'description = "{DESCRIPTION}"',
        content,
        count=1,
    )


def update_pyproject_requires_python(content):
    """更新 pyproject.toml 中的 Python 版本要求"""
    return re.sub(
        r'requires-python\s*=\s*"[^"]+"',
        f'requires-python = "{REQUIRES_PYTHON}"',
        content,
        count=1,
    )


def update_pyproject_dependencies(content):
    """更新 pyproject.toml 中的依赖"""
    deps_str = ",\n    ".join(f'"{dep}"' for dep in INSTALL_REQUIRES)
    new_deps = f"dependencies = [\n    {deps_str},\n]"
    return re.sub(
        r'dependencies\s*=\s*\[[^\]]*\]',
        new_deps,
        content,
        count=1,
        flags=re.DOTALL,
    )


def update_pyproject_build_requires(content):
    """更新 pyproject.toml 中的构建依赖"""
    deps_str = ", ".join(f'"{dep}"' for dep in BUILD_REQUIRES)
    new_requires = f"requires = [{deps_str}]"
    return re.sub(
        r'requires\s*=\s*\[[^\]]*\]',
        new_requires,
        content,
        count=1,
    )


def update_pyproject_keywords(content):
    """更新 pyproject.toml 中的关键词"""
    keywords_str = ", ".join(f'"{kw}"' for kw in KEYWORDS)
    new_keywords = f"keywords = [{keywords_str}]"
    return re.sub(
        r'keywords\s*=\s*\[[^\]]*\]',
        new_keywords,
        content,
        count=1,
    )


def update_pyproject_classifiers(content):
    """更新 pyproject.toml 中的分类器"""
    classifiers_str = ",\n    ".join(f'"{c}"' for c in CLASSIFIERS)
    new_classifiers = f"classifiers = [\n    {classifiers_str},\n]"
    return re.sub(
        r'classifiers\s*=\s*\[[^\]]*\]',
        new_classifiers,
        content,
        count=1,
        flags=re.DOTALL,
    )


def update_pyproject_urls(content):
    """更新 pyproject.toml 中的 URL"""
    new_urls = f"""[project.urls]
Homepage = "{URL}"
Repository = "{URL}"
Documentation = "https://fasttext.cc/docs/en/python-module.html"
"""
    return re.sub(
        r'\[project\.urls\][^\[]*',
        new_urls,
        content,
        count=1,
        flags=re.DOTALL,
    )


def update_pyproject_authors(content):
    """更新 pyproject.toml 中的作者信息"""
    new_authors = f'authors = [\n    {{ name = "{AUTHOR}", email = "{AUTHOR_EMAIL}" }},\n]'
    return re.sub(
        r'authors\s*=\s*\[[^\]]*\]',
        new_authors,
        content,
        count=1,
        flags=re.DOTALL,
    )


def update_pyproject_package_data(content):
    """更新 pyproject.toml 中的 package-data"""
    entries = []
    for pkg, patterns in PACKAGE_DATA.items():
        patterns_str = ", ".join(f'"{p}"' for p in patterns)
        entries.append(f"{pkg} = [{patterns_str}]")
    new_pkg_data = "[tool.setuptools.package-data]\n" + "\n".join(entries) + "\n"
    return re.sub(
        r'\[tool\.setuptools\.package-data\](?:[^\[]*?)(?=\n\[|\Z)',
        new_pkg_data,
        content,
        count=1,
        flags=re.DOTALL,
    )


def sync_pyproject():
    """同步 pyproject.toml"""
    path = os.path.join(get_project_root(), "pyproject.toml")
    original = read_file(path)
    content = original

    updaters = [
        update_pyproject_version,
        update_pyproject_description,
        update_pyproject_requires_python,
        update_pyproject_dependencies,
        update_pyproject_build_requires,
        update_pyproject_keywords,
        update_pyproject_classifiers,
        update_pyproject_authors,
        update_pyproject_package_data,
    ]

    for updater in updaters:
        content = updater(content)

    if content != original:
        write_file(path, content)
        return True, "已更新 pyproject.toml"
    return True, "pyproject.toml 已是最新"


def check_pyproject():
    """校验 pyproject.toml"""
    path = os.path.join(get_project_root(), "pyproject.toml")
    content = read_file(path)

    checks = [
        (r'version\s*=\s*"([^"]+)"', VERSION, "版本号"),
        (r'description\s*=\s*"([^"]+)"', DESCRIPTION, "描述"),
        (r'requires-python\s*=\s*"([^"]+)"', REQUIRES_PYTHON, "Python 版本要求"),
    ]

    for pattern, expected, name in checks:
        match = re.search(pattern, content)
        if not match:
            return False, f"pyproject.toml 中未找到 {name}"
        if match.group(1) != expected:
            return False, f"pyproject.toml {name} 不匹配: {match.group(1)} != {expected}"

    return True, "pyproject.toml 校验通过"


# =============================================================================
# __version__.py 同步
# =============================================================================

def sync_version_py():
    """同步 __version__.py"""
    path = os.path.join(
        get_project_root(),
        "python",
        "fasttext_module",
        "fasttext",
        "__version__.py",
    )
    content = f'__version__ = "{VERSION}"\n'
    original = read_file(path) if os.path.exists(path) else ""

    if content != original:
        write_file(path, content)
        return True, f"已更新 __version__.py 为 {VERSION}"
    return True, "__version__.py 已是最新"


def check_version_py():
    """校验 __version__.py"""
    path = os.path.join(
        get_project_root(),
        "python",
        "fasttext_module",
        "fasttext",
        "__version__.py",
    )
    if not os.path.exists(path):
        return False, "__version__.py 不存在"

    content = read_file(path)
    match = re.search(r'__version__\s*=\s*"([^"]+)"', content)
    if not match:
        return False, "__version__.py 中未找到版本号"

    if match.group(1) != VERSION:
        return False, f"__version__.py 版本号不匹配: {match.group(1)} != {VERSION}"

    return True, "__version__.py 校验通过"


# =============================================================================
# MANIFEST.in 同步
# =============================================================================

def generate_manifest_content():
    """生成 MANIFEST.in 内容"""
    lines = []
    for include in MANIFEST_INCLUDES:
        lines.append(f"include {include}")

    lines.append("")

    for directory, patterns in MANIFEST_RECURSIVE_INCLUDES:
        lines.append(f"recursive-include {directory} {' '.join(patterns)}")

    lines.append("")

    return "\n".join(lines)


def sync_manifest():
    """同步 MANIFEST.in"""
    path = os.path.join(get_project_root(), "MANIFEST.in")
    content = generate_manifest_content()
    original = read_file(path) if os.path.exists(path) else ""

    if content.strip() != original.strip():
        write_file(path, content)
        return True, "已更新 MANIFEST.in"
    return True, "MANIFEST.in 已是最新"


def check_manifest():
    """校验 MANIFEST.in"""
    path = os.path.join(get_project_root(), "MANIFEST.in")
    expected = generate_manifest_content()

    if not os.path.exists(path):
        return False, "MANIFEST.in 不存在"

    actual = read_file(path)
    if actual.strip() != expected.strip():
        return False, "MANIFEST.in 与配置不一致"

    return True, "MANIFEST.in 校验通过"


# =============================================================================
# 主流程
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="同步和校验 Python 包发布配置",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/sync_config.py           # 校验所有配置
  python scripts/sync_config.py --fix     # 自动同步所有配置
""",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="自动同步所有配置文件",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="仅校验配置（默认行为）",
    )
    args = parser.parse_args()

    sync_actions = [
        ("pyproject.toml", sync_pyproject, check_pyproject),
        ("__version__.py", sync_version_py, check_version_py),
        ("MANIFEST.in", sync_manifest, check_manifest),
    ]

    print("=" * 60)
    print("fastText Python 包配置同步工具")
    print("=" * 60)
    print()
    print(f"配置来源: build_config.py")
    print(f"当前版本: {VERSION}")
    print()

    all_passed = True
    any_changed = False

    for name, sync_func, check_func in sync_actions:
        if args.fix:
            changed, message = sync_func()
            status = "✓" if changed else "="
            if changed:
                any_changed = True
            print(f"{status} {name}")
            print(f"  {message}")
        else:
            passed, message = check_func()
            status = "✓" if passed else "✗"
            if not passed:
                all_passed = False
            print(f"{status} {name}")
            print(f"  {message}")
        print()

    print("=" * 60)
    if args.fix:
        if any_changed:
            print("✓ 配置同步完成，部分文件已更新")
        else:
            print("✓ 所有配置已是最新")
        return 0
    else:
        if all_passed:
            print("✓ 所有配置校验通过，可以安全发布")
            return 0
        else:
            print("✗ 配置校验失败！")
            print("  请运行: python scripts/sync_config.py --fix")
            print("  或手动更新 build_config.py 中的配置")
            return 1


if __name__ == "__main__":
    sys.exit(main())
