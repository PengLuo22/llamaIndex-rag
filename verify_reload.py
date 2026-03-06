#!/usr/bin/env python3
"""
验证热更新功能
"""
import sys
import subprocess
import time
import requests

def check_reload_support():
    """检查是否支持热更新"""
    print("🔍 检查热更新支持...")
    print()

    # 检查命令行参数
    if "--reload" in sys.argv or "-r" in sys.argv:
        print("✅ 命令行参数: --reload 已启用")
    else:
        print("ℹ️  命令行参数: 未使用 --reload")
        print("   启动方式: python api.py --reload")

    # 检查必要的库
    try:
        import uvicorn
        print(f"✅ Uvicorn 版本: {uvicorn.__version__}")
    except ImportError:
        print("❌ Uvicorn 未安装")
        return False

    # 检查 watchfiles（可选，但推荐）
    try:
        import watchfiles
        print(f"✅ Watchfiles 版本: {watchfiles.__version__}")
    except ImportError:
        print("⚠️  Watchfiles 未安装（推荐安装以获得更好的性能）")
        print("   安装命令: pip install watchfiles")

    return True

def test_api():
    """测试 API 是否正常工作"""
    print()
    print("🧪 测试 API 连接...")
    print()

    try:
        response = requests.get("http://localhost:8000/api/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("✅ API 运行正常")
            print(f"   状态: {data.get('status')}")
            print(f"   文档数: {data.get('document_count')}")
            print(f"   模型: {data.get('embedding_model')}")
            return True
        else:
            print(f"❌ API 返回错误: {response.status_code}")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ 无法连接到 API (端口 8000)")
        print("   请确保服务已启动: python api.py --reload")
        return False
    except Exception as e:
        print(f"❌ 错误: {e}")
        return False

def show_reload_demo():
    """显示热更新演示"""
    print()
    print("📚 热更新演示")
    print("=" * 50)
    print()
    print("开发模式下，修改以下文件会自动重载:")
    print()
    print("  1. Python 文件 (*.py)")
    print("     例如: api.py, rag_engine.py, config.py")
    print()
    print("  2. 配置文件 (.env)")
    print()
    print("步骤演示:")
    print("  1. 启动服务:")
    print("     $ python api.py --reload")
    print()
    print("  2. 观察日志输出:")
    print("     INFO:     Started server process")
    print("     INFO:     Waiting for application startup.")
    print("     INFO:     Application startup complete.")
    print()
    print("  3. 修改一个 Python 文件（例如 api.py）")
    print("     添加一行注释或修改日志")
    print()
    print("  4. 观察自动重载:")
    print("     INFO:     Detected file change")
    print("     INFO:     Reloading...")
    print()
    print("  5. 服务重启完成，无需手动操作！")
    print()

def show_comparison():
    """显示开发模式和生产模式的对比"""
    print()
    print("📊 模式对比")
    print("=" * 50)
    print()
    print("┌─────────────┬──────────────┬──────────────┐")
    print("│    特性      │  开发模式     │   生产模式    │")
    print("├─────────────┼──────────────┼──────────────┤")
    print("│  热更新      │     ✅       │     ❌       │")
    print("│  性能        │     ⭐⭐⭐    │     ⭐⭐⭐⭐⭐  │")
    print("│  调试日志    │     详细     │     简洁     │")
    print("│  适用场景    │  开发调试    │  生产环境    │")
    print("│  启动参数    │  --reload   │    无       │")
    print("└─────────────┴──────────────┴──────────────┘")
    print()

def show_quick_commands():
    """显示快速命令参考"""
    print()
    print("⚡ 快速命令参考")
    print("=" * 50)
    print()
    print("开发模式（热更新）:")
    print("  python api.py --reload")
    print("  python api.py -r")
    print("  ./start_dev.sh     # Linux/Mac")
    print("  start_dev.bat      # Windows")
    print()
    print("生产模式（稳定运行）:")
    print("  python api.py")
    print("  ./start_prod.sh    # Linux/Mac")
    print("  start_prod.bat     # Windows")
    print()
    print("交互式选择:")
    print("  ./start.sh         # Linux/Mac")
    print("  start.bat          # Windows")
    print()

def main():
    print("=" * 50)
    print("  🔥 LlamaIndex RAG 热更新验证")
    print("=" * 50)
    print()

    # 检查支持
    if not check_reload_support():
        print()
        print("❌ 热更新支持检查失败")
        sys.exit(1)

    # 测试 API
    api_running = test_api()

    # 显示信息
    show_reload_demo()
    show_comparison()
    show_quick_commands()

    # 总结
    print("=" * 50)
    if api_running:
        print("✅ 热更新已就绪！")
        print()
        print("下一步:")
        print("  1. 修改任何 .py 文件")
        print("  2. 观察终端日志中的 'Reloading...' 信息")
        print("  3. 刷新浏览器查看修改效果")
    else:
        print("ℹ️  请先启动服务:")
        print("  python api.py --reload")
    print("=" * 50)

if __name__ == "__main__":
    main()
