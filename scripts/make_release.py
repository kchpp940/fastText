#!/usr/bin/env python
"""
fastText Python 包发布构建脚本

统一发布流程入口，自动同步配置并构建发布包。

用法:
    python scripts/make_release.py               # 构建 wheel 和 sdist
    python scripts/make_release.py --wheel       # 仅构建 wheel
    python scripts/make_release.py --sdist       # 仅构建 sdist
    python scripts/make_release.py --check       # 仅校验配置，不构建
    python scripts/make_release.py --output dist # 指定输出目录
"""
import os
import sys
import argparse
import subprocess
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_sync_config(fix=True):
    """运行配置同步"""
    cmd = [sys.executable, "scripts/sync_config.py"]
    if fix:
        cmd.append("--fix")

    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if result.returncode != 0:
        print("\n✗ 配置同步/校验失败，中止发布")
        sys.exit(1)


def clean_dist(output_dir):
    """清理输出目录"""
    dist_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), output_dir)
    if os.path.exists(dist_path):
        print(f"清理输出目录: {dist_path}")
        shutil.rmtree(dist_path)
    os.makedirs(dist_path, exist_ok=True)


def build_wheel(output_dir):
    """构建 wheel 包"""
    print("\n" + "=" * 60)
    print("构建 wheel 包")
    print("=" * 60)

    cmd = [
        sys.executable,
        "-m",
        "pip",
        "wheel",
        ".",
        "--no-deps",
        "-w",
        output_dir,
    ]
    result = subprocess.run(
        cmd, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    if result.returncode != 0:
        print("✗ wheel 构建失败")
        sys.exit(1)
    print("✓ wheel 构建成功")


def build_sdist(output_dir):
    """构建 sdist 包"""
    print("\n" + "=" * 60)
    print("构建 sdist 包")
    print("=" * 60)

    cmd = [
        sys.executable,
        "-m",
        "build",
        "--sdist",
        "--outdir",
        output_dir,
    ]
    result = subprocess.run(
        cmd, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    if result.returncode != 0:
        print("✗ sdist 构建失败")
        sys.exit(1)
    print("✓ sdist 构建成功")


def list_output(output_dir):
    """列出生成的文件"""
    dist_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), output_dir)
    print("\n" + "=" * 60)
    print("生成的发布包:")
    print("=" * 60)
    for f in sorted(os.listdir(dist_path)):
        size = os.path.getsize(os.path.join(dist_path, f))
        print(f"  {f:50s}  {size:>10,d} bytes")


def main():
    parser = argparse.ArgumentParser(
        description="fastText Python 包发布构建脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
发布流程:
  1. 从 build_config.py 同步所有配置
  2. 清理旧的构建产物
  3. 构建 wheel 和/或 sdist 包
  4. 列出生成的文件

示例:
  python scripts/make_release.py               # 构建所有包
  python scripts/make_release.py --wheel       # 仅构建 wheel
  python scripts/make_release.py --check       # 仅校验配置
""",
    )
    parser.add_argument(
        "--wheel",
        action="store_true",
        help="仅构建 wheel 包",
    )
    parser.add_argument(
        "--sdist",
        action="store_true",
        help="仅构建 sdist 包",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="仅校验配置，不构建",
    )
    parser.add_argument(
        "--output",
        default="dist",
        help="输出目录 (默认: dist)",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="不清理输出目录",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("fastText Python 包发布构建")
    print("=" * 60)
    print()

    # 步骤 1: 同步配置
    if args.check:
        print("步骤 1/1: 校验配置")
        run_sync_config(fix=False)
        print("\n✓ 配置校验通过，可以安全发布")
        return 0
    else:
        print("步骤 1/3: 同步配置")
        run_sync_config(fix=True)

    # 步骤 2: 清理输出目录
    if not args.no_clean:
        print("\n步骤 2/3: 清理输出目录")
        clean_dist(args.output)

    # 步骤 3: 构建
    print("\n步骤 3/3: 构建发布包")
    build_wheel_flag = args.wheel or not args.sdist
    build_sdist_flag = args.sdist or not args.wheel

    if build_wheel_flag:
        build_wheel(args.output)
    if build_sdist_flag:
        build_sdist(args.output)

    # 列出结果
    list_output(args.output)

    print("\n" + "=" * 60)
    print("✓ 发布构建完成！")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
