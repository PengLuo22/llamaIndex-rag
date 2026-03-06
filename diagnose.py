"""
诊断脚本 - 检查RAG系统配置和连接
"""
import os
import sys
from pathlib import Path

def print_section(title):
    """打印分节标题"""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def test_env_vars():
    """测试环境变量"""
    print_section("1. 检查环境变量")

    from dotenv import load_dotenv
    load_dotenv()

    dashscope_key = os.getenv("DASHSCOPE_API_KEY")
    deepseek_key = os.getenv("DEEPSEEK_API_KEY")

    if not dashscope_key:
        print("❌ DASHSCOPE_API_KEY 未设置")
        print("   请在.env文件中设置: DASHSCOPE_API_KEY=your-api-key")
        return False
    else:
        print(f"✅ DASHSCOPE_API_KEY 已设置 (长度: {len(dashscope_key)})")

    if not deepseek_key:
        print("❌ DEEPSEEK_API_KEY 未设置")
        print("   请在.env文件中设置: DEEPSEEK_API_KEY=your-api-key")
        return False
    else:
        print(f"✅ DEEPSEEK_API_KEY 已设置 (长度: {len(deepseek_key)})")

    return True

def test_dashscope_connection():
    """测试DashScope连接"""
    print_section("2. 测试DashScope API连接")

    try:
        from dotenv import load_dotenv
        load_dotenv()

        from llama_index.embeddings.dashscope import DashScopeEmbedding

        api_key = os.getenv("DASHSCOPE_API_KEY")
        print("🔄 正在连接DashScope...")

        embed_model = DashScopeEmbedding(
            model_name="text-embedding-v3",  # 使用v3测试
            api_key=api_key,
        )

        # 测试嵌入
        test_text = "测试文本"
        print(f"📝 测试嵌入: '{test_text}'")
        result = embed_model.get_text_embedding(test_text)

        if result and len(result) > 0:
            print(f"✅ DashScope连接成功!")
            print(f"   嵌入维度: {len(result)}")
            return True
        else:
            print("❌ DashScope返回空结果")
            return False

    except Exception as e:
        print(f"❌ DashScope连接失败: {e}")
        print("\n可能的原因:")
        print("  1. API Key无效")
        print("  2. 网络连接问题")
        print("  3. DashScope服务异常")
        print("\n建议:")
        print("  - 检查API Key是否正确")
        print("  - 检查网络连接")
        print("  - 访问 https://dashscope.console.aliyun.com 查看API状态")
        return False

def test_deepseek_connection():
    """测试DeepSeek连接"""
    print_section("3. 测试DeepSeek API连接")

    try:
        from dotenv import load_dotenv
        load_dotenv()

        from llama_index.llms.openai_like import OpenAILike

        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        model = os.getenv("LLM_MODEL", "deepseek-chat")

        print(f"🔄 正在连接DeepSeek...")
        print(f"   Base URL: {base_url}")
        print(f"   Model: {model}")

        llm = OpenAILike(
            model=model,
            api_key=api_key,
            api_base=base_url,
            temperature=0.7,
            max_tokens=100,
        )

        # 测试生成
        test_prompt = "Say hello"
        print(f"📝 测试生成: '{test_prompt}'")
        result = llm.complete(test_prompt)

        if result and result.text:
            print(f"✅ DeepSeek连接成功!")
            print(f"   响应: {result.text[:100]}...")
            return True
        else:
            print("❌ DeepSeek返回空结果")
            return False

    except Exception as e:
        print(f"❌ DeepSeek连接失败: {e}")
        print("\n可能的原因:")
        print("  1. API Key无效")
        print("  2. 网络连接问题")
        print("  3. DeepSeek服务异常")
        print("\n建议:")
        print("  - 检查API Key是否正确")
        print("  - 检查网络连接")
        print("  - 访问 https://platform.deepseek.com 查看API状态")
        return False

def test_qdrant():
    """测试Qdrant"""
    print_section("4. 测试Qdrant向量数据库")

    try:
        from qdrant_client import QdrantClient
        from config import config
        from pathlib import Path

        qdrant_path = Path(config.QDRANT_PATH)
        qdrant_path.mkdir(parents=True, exist_ok=True)

        print(f"📁 Qdrant路径: {config.QDRANT_PATH}")

        client = QdrantClient(path=config.QDRANT_PATH)
        collections = client.get_collections()

        print(f"✅ Qdrant连接成功!")
        print(f"   现有集合: {[col.name for col in collections.collections]}")

        collection_names = [col.name for col in collections.collections]
        if config.QDRANT_COLLECTION in collection_names:
            col_info = client.get_collection(config.QDRANT_COLLECTION)
            print(f"   向量数量: {col_info.points_count}")
        else:
            print(f"   ⚠️  集合 '{config.QDRANT_COLLECTION}' 不存在，首次运行时会自动创建")

        return True

    except Exception as e:
        print(f"❌ Qdrant测试失败: {e}")
        return False

def test_knowledge_base():
    """测试知识库"""
    print_section("5. 检查知识库")

    try:
        from config import config
        from pathlib import Path

        kb_path = Path(config.KNOWLEDGE_BASE_PATH)

        if not kb_path.exists():
            print(f"❌ 知识库目录不存在: {config.KNOWLEDGE_BASE_PATH}")
            return False

        files = list(kb_path.glob("*"))
        files = [f for f in files if f.is_file()]

        if not files:
            print(f"⚠️  知识库目录为空: {config.KNOWLEDGE_BASE_PATH}")
            print("   请将PDF或TXT文件放入该目录")
            return False

        print(f"✅ 知识库目录存在: {config.KNOWLEDGE_BASE_PATH}")
        print(f"   文件数量: {len(files)}")
        for f in files:
            size_mb = f.stat().st_size / 1024 / 1024
            print(f"   - {f.name} ({size_mb:.2f} MB)")

        return True

    except Exception as e:
        print(f"❌ 知识库检查失败: {e}")
        return False

def main():
    """主函数"""
    print("\n" + "🔍 " * 30)
    print("  RAG系统诊断工具")
    print("🔍 " * 30)

    results = []

    # 依次测试各个组件
    results.append(("环境变量", test_env_vars()))

    # 只有环境变量正确时才继续测试
    if results[0][1]:
        results.append(("DashScope连接", test_dashscope_connection()))
        results.append(("DeepSeek连接", test_deepseek_connection()))

    results.append(("Qdrant数据库", test_qdrant()))
    results.append(("知识库文件", test_knowledge_base()))

    # 打印总结
    print_section("诊断总结")

    for name, passed in results:
        status = "✅ 通过" if passed else "❌ 失败"
        print(f"{name}: {status}")

    all_passed = all(result[1] for result in results)

    if all_passed:
        print("\n🎉 所有检查通过! 系统配置正确。")
        print("\n可以启动服务:")
        print("  python api.py")
        return 0
    else:
        print("\n⚠️  部分检查失败，请根据上述提示进行修复。")
        return 1

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n\n⚠️  诊断被中断")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 诊断过程出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
