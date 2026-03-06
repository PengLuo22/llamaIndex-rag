"""
LlamaIndex RAG引擎核心实现
"""
import os
import logging
import time
import hashlib
import json
from typing import List, Dict, Any, Optional, Callable
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import threading
import ssl
import urllib3
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import requests

# 配置日志
logger = logging.getLogger(__name__)

# 配置更健壮的HTTP客户端
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Document,
    Settings,
    QueryBundle
)
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.postprocessor import LLMRerank
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.dashscope import DashScopeEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from config import config


def create_robust_http_session():
    """创建健壮的HTTP会话配置"""
    session = requests.Session()

    # 配置重试策略
    retry_strategy = Retry(
        total=5,  # 总重试次数
        backoff_factor=2,  # 指数退避因子
        status_forcelist=[429, 500, 502, 503, 504],  # 需要重试的HTTP状态码
        allowed_methods=["HEAD", "GET", "POST", "PUT", "DELETE", "OPTIONS", "TRACE"]
    )

    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=10,  # 连接池大小
        pool_maxsize=20,
        pool_block=False
    )

    session.mount("http://", adapter)
    session.mount("https://", adapter)

    # 设置更长的超时时间
    session.timeout = 60  # 60秒超时

    return session


class RAGEngine:
    """LlamaIndex RAG引擎"""

    def __init__(self):
        """初始化RAG引擎"""
        self.index: Optional[VectorStoreIndex] = None
        self.query_engine: Optional[RetrieverQueryEngine] = None
        self.chat_history: List[Dict[str, str]] = []

        # 异步加载状态管理
        self.loading_state = {
            "is_loading": False,
            "total_files": 0,
            "processed_files": 0,
            "failed_files": 0,
            "current_file": "",
            "start_time": None,
            "progress": 0.0,
            "status": "idle",  # idle, loading, completed, error
            "error_message": "",
            "last_update": None
        }
        self.loading_lock = threading.Lock()

        # 索引缓存文件路径
        self.index_cache_file = os.path.join(config.QDRANT_PATH, ".index_cache.json")

        # 配置环境变量以改善网络连接
        os.environ['DASHSCOPE_API_TIMEOUT'] = '120'  # 增加超时时间到120秒
        os.environ['DASHSCOPE_MAX_RETRIES'] = '5'  # 增加重试次数
        os.environ['PYTHONHTTPSVERIFY'] = '0'  # 在网络不稳定时可以临时禁用SSL验证

        # 初始化嵌入模型 - DashScope (使用配置文件中的版本)
        try:
            self.embed_model = DashScopeEmbedding(
                model_name=config.EMBEDDING_MODEL,
                api_key=config.DASHSCOPE_API_KEY,
            )
            logger.info("✓ DashScope嵌入模型初始化成功")
        except Exception as e:
            logger.error(f"✗ DashScope嵌入模型初始化失败: {e}")
            raise

        # 初始化LLM - DeepSeek
        self.llm = OpenAILike(
            model=config.LLM_MODEL,
            api_key=config.DEEPSEEK_API_KEY,
            api_base=config.DEEPSEEK_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )

        # 设置全局配置
        Settings.embed_model = self.embed_model
        Settings.llm = self.llm

        # 初始化Qdrant客户端
        self._init_qdrant()

        # 初始化索引
        self._init_index()

    def _init_qdrant(self):
        """初始化Qdrant向量数据库"""
        try:
            qdrant_path = Path(config.QDRANT_PATH)
            qdrant_path.mkdir(parents=True, exist_ok=True)

            # 创建同步客户端
            self.qdrant_client = QdrantClient(path=config.QDRANT_PATH)
            
            # 不创建异步客户端，避免并发访问问题
            self.aqdrant_client = None

            collections = self.qdrant_client.get_collections().collections
            collection_names = [col.name for col in collections]

            if config.QDRANT_COLLECTION not in collection_names:
                # 根据模型确定向量维度
                embedding_dimensions = {
                    "text-embedding-v1": 1024,
                    "text-embedding-v2": 1024,
                    "text-embedding-v3": 1024,
                    "text-embedding-v4": 1024  # v4也是1024维
                }
                vector_size = embedding_dimensions.get(config.EMBEDDING_MODEL, 1024)

                self.qdrant_client.create_collection(
                    collection_name=config.QDRANT_COLLECTION,
                    vectors_config=VectorParams(
                        size=vector_size,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"创建Qdrant collection: {config.QDRANT_COLLECTION}")
            else:
                logger.info(f"Qdrant collection已存在: {config.QDRANT_COLLECTION}")

        except Exception as e:
            logger.error(f"初始化Qdrant失败: {e}")
            raise

    def _init_index(self):
        """初始化向量索引"""
        try:
            # 创建向量存储（不使用异步客户端）
            vector_store = QdrantVectorStore(
                client=self.qdrant_client,
                collection_name=config.QDRANT_COLLECTION,
            )

            storage_context = StorageContext.from_defaults(vector_store=vector_store)

            try:
                self.index = VectorStoreIndex.from_documents(
                    [],
                    storage_context=storage_context,
                )
                print("✓ 向量索引初始化成功")
            except Exception as e:
                print(f"创建新索引: {e}")
                self.index = VectorStoreIndex.from_documents(
                    [],
                    storage_context=storage_context,
                )

        except Exception as e:
            print(f"✗ 初始化索引失败: {e}")
            raise

    def load_documents(self, directory: str = None, verbose: bool = True) -> int:
        """从目录加载文档（带重试机制）"""
        if directory is None:
            directory = config.KNOWLEDGE_BASE_PATH

        doc_path = Path(directory)
        if not doc_path.exists():
            logger.warning(f"知识库目录不存在: {directory}")
            return 0

        documents = []

        # 加载PDF文件
        for pdf_file in doc_path.glob("*.pdf"):
            try:
                from llama_index.core import SimpleDirectoryReader
                reader = SimpleDirectoryReader(input_files=[str(pdf_file)])
                docs = reader.load_data()
                documents.extend(docs)
                if verbose:
                    print(f"✓ 加载文档: {pdf_file.name}")
            except Exception as e:
                logger.error(f"加载PDF失败 {pdf_file.name}: {e}")

        # 加载TXT文件
        for txt_file in doc_path.glob("*.txt"):
            try:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                doc = Document(text=content, metadata={"filename": txt_file.name})
                documents.append(doc)
                if verbose:
                    print(f"✓ 加载文档: {txt_file.name}")
            except Exception as e:
                logger.error(f"加载TXT失败 {txt_file.name}: {e}")

        if not documents:
            logger.warning("未找到任何文档")
            return 0

        # 添加文档到索引（带重试机制和延迟）
        try:
            success_count = 0
            for i, doc in enumerate(documents):
                max_retries = 8  # 增加重试次数到8次
                for retry in range(max_retries):
                    try:
                        self.index.insert(doc)
                        success_count += 1
                        if verbose:
                            if retry > 0:
                                print(f"  ✓ 重试 {retry} 次后成功: {i+1}/{len(documents)}")
                            else:
                                print(f"  ✓ 成功索引: {i+1}/{len(documents)}")

                        # 添加延迟，避免API调用过快 - 增加延迟时间
                        if i < len(documents) - 1:  # 最后一个不需要延迟
                            time.sleep(1.5)  # 增加到1.5秒
                        break
                    except Exception as e:
                        error_str = str(e)
                        # 检查是否是网络/SSL错误
                        is_network_error = any(keyword in error_str.lower() for keyword in
                                              ['connection', 'ssl', 'eof', 'reset', 'timeout', '443'])

                        if retry < max_retries - 1:
                            # 网络错误使用更长的等待时间
                            if is_network_error:
                                wait_time = (retry + 1) * 3  # 3, 6, 9, 12秒...
                            else:
                                wait_time = (retry + 1) * 2  # 2, 4, 6, 8秒...

                            if verbose:
                                error_type = "网络错误" if is_network_error else "错误"
                                print(f"  ⚠️  插入文档 {i+1}/{len(documents)} 失败 ({error_type})，等待{wait_time}秒后重试...")
                            time.sleep(wait_time)
                        else:
                            if verbose:
                                print(f"  ✗ 文档 {i+1}/{len(documents)} 索引失败，已重试{max_retries}次")
                            logger.error(f"文档索引失败 (重试{max_retries}次后): {e}")

            if verbose:
                print(f"✓ 成功索引 {success_count}/{len(documents)} 个文档")
            return success_count
        except Exception as e:
            logger.error(f"索引过程出错: {e}")
            return 0

    def create_query_engine(self, use_rag_fusion: bool = True, use_rerank: bool = True, verbose: bool = True):
        """创建查询引擎"""
        base_retriever = self.index.as_retriever(
            similarity_top_k=config.TOP_K * 2 if use_rerank else config.TOP_K,  # rerank需要更多候选
        )

        if use_rag_fusion:
            # 只有当异步客户端可用时才使用异步模式
            use_async = self.aqdrant_client is not None
            if verbose:
                logger.info(f"🔧 RAG-Fusion模式: {'异步' if use_async else '同步'}")
            
            retriever = QueryFusionRetriever(
                retrievers=[base_retriever],
                num_queries=config.RAG_FUSION_QUERIES,
                use_async=use_async,
            )
        else:
            retriever = base_retriever

        # 构建查询引擎
        node_postprocessors = []
        if use_rerank:
            # 使用LLM进行重排序
            reranker = LLMRerank(
                llm=self.llm,
                top_n=config.TOP_K,
            )
            node_postprocessors.append(reranker)

        self.query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            llm=self.llm,
            streaming=False,
            node_postprocessors=node_postprocessors if node_postprocessors else None,
        )

        if verbose:
            features = []
            if use_rag_fusion:
                features.append("RAG-Fusion")
            if use_rerank:
                features.append("检索后排序")
            print(f"✓ 查询引擎创建成功 ({', '.join(features) if features else '基础检索'})")

    def query(self, question: str, use_stream: bool = False, verbose: bool = False) -> Dict[str, Any]:
        """执行查询（带重试机制）"""
        if self.query_engine is None:
            self.create_query_engine(verbose=verbose)

        # 查询重试机制
        max_retries = 3
        for retry in range(max_retries):
            try:
                if verbose and retry > 0:
                    print(f"🔄 第 {retry + 1} 次重试查询...")
                elif verbose:
                    print(f"🔍 查询: {question}")

                response = self.query_engine.query(question)

                sources = []
                if hasattr(response, 'source_nodes'):
                    for node in response.source_nodes:
                        source = {
                            "content": node.node.text[:200] + "..." if len(node.node.text) > 200 else node.node.text,
                            "metadata": node.node.metadata,
                            "score": node.score if hasattr(node, 'score') else 0.0,
                        }
                        sources.append(source)

                answer_text = str(response).strip()
                cannot_answer_keywords = [
                    "无法回答", "无法提供", "信息不足", "没有提到",
                    "不知道", "不清楚", "未提及", "无法找到"
                ]
                can_answer = not any(keyword in answer_text for keyword in cannot_answer_keywords)

                if verbose:
                    print(f"✓ 查询完成")
                    if retry > 0:
                        print(f"  重试 {retry} 次后成功")

                return {
                    "answer": answer_text,
                    "can_answer": can_answer,
                    "sources": sources,
                }

            except Exception as e:
                error_str = str(e)
                # 检查是否是网络/API错误
                is_network_error = any(keyword in error_str.lower() for keyword in
                                      ['connection', 'ssl', 'eof', 'reset', 'timeout', '443',
                                       'dashscope', 'embedding'])

                if retry < max_retries - 1:
                    if is_network_error:
                        wait_time = (retry + 1) * 2  # 2, 4, 6秒
                        if verbose:
                            print(f"⚠️  网络错误，等待{wait_time}秒后重试...")
                        logger.warning(f"查询网络错误，{wait_time}秒后重试: {error_str[:100]}")
                    else:
                        wait_time = 1
                        if verbose:
                            print(f"⚠️  查询出错，等待{wait_time}秒后重试...")
                        logger.warning(f"查询出错，{wait_time}秒后重试: {error_str[:100]}")

                    time.sleep(wait_time)
                else:
                    # 最后一次重试也失败了
                    logger.error(f"查询失败（重试{max_retries}次后）: {e}")
                    if is_network_error:
                        error_msg = "网络连接不稳定，请稍后重试。如果问题持续，请检查网络连接或使用 python test_network.py 诊断。"
                    else:
                        error_msg = f"查询出错: {str(e)}"

                    return {
                        "answer": error_msg,
                        "can_answer": False,
                        "sources": [],
                    }

    def query_stream(self, question: str):
        """流式查询（带重试机制）"""
        logger.info(f"🌊 开始流式查询: '{question}'")

        if self.query_engine is None:
            logger.info("🔧 查询引擎未初始化，正在创建...")
            self.create_query_engine()

        # 流式查询重试机制
        max_retries = 3
        for retry in range(max_retries):
            try:
                if retry > 0:
                    logger.info(f"🔄 第 {retry + 1} 次重试流式查询...")
                    yield {"type": "info", "data": f"网络不稳定，正在重试 ({retry + 1}/{max_retries})..."}

                logger.info("🔧 创建流式查询引擎...")
                streaming_engine = RetrieverQueryEngine.from_args(
                    retriever=self.query_engine.retriever,
                    llm=self.llm,
                    streaming=True,
                )

                logger.info("🔍 执行流式查询...")
                response = streaming_engine.query(question)
                logger.info("✓ 流式查询完成，开始处理响应")

                # 处理来源信息
                sources = []
                if hasattr(response, 'source_nodes'):
                    logger.info(f"📚 处理来源信息: {len(response.source_nodes)}个节点")
                    for idx, node in enumerate(response.source_nodes):
                        source = {
                            "content": node.node.text[:200] + "..." if len(node.node.text) > 200 else node.node.text,
                            "metadata": node.node.metadata,
                            "score": node.score if hasattr(node, 'score') else 0.0,
                        }
                        sources.append(source)
                        logger.debug(f"  来源 #{idx+1}: score={source['score']}, file={source['metadata'].get('file_name', 'unknown')}")

                logger.info(f"📤 发送来源信息: {len(sources)}个来源")
                yield {"type": "sources", "data": sources}

                # 流式输出token
                token_count = 0
                answer_text = str(response).strip()
                logger.info(f"📝 完整答案文本: '{answer_text[:100]}...' (长度: {len(answer_text)})")

                # 检查是否有response_gen
                if hasattr(response, 'response_gen'):
                    logger.info("🔍 使用response_gen进行流式输出")
                    for text_chunk in response.response_gen:
                        token_count += 1
                        if token_count % 10 == 0:
                            logger.debug(f"📝 生成了{token_count}个token")
                        logger.debug(f"📝 token内容: '{text_chunk}'")
                        yield {"type": "token", "data": text_chunk}
                    logger.info(f"✓ token生成完成: 总共{token_count}个token")
                else:
                    # 如果没有response_gen，直接发送完整答案
                    logger.warning("⚠️ response没有response_gen属性，直接发送完整答案")
                    if answer_text:
                        yield {"type": "token", "data": answer_text}
                        token_count = 1

                # 判断是否可回答
                answer_text = str(response).strip()
                cannot_answer_keywords = [
                    "无法回答", "无法提供", "信息不足", "没有提到",
                    "不知道", "不清楚", "未提及", "无法找到"
                ]
                can_answer = not any(keyword in answer_text for keyword in cannot_answer_keywords)

                logger.info(f"🏁 流式查询结束: 可回答={can_answer}, 答案长度={len(answer_text)}")
                yield {"type": "end", "data": {"can_answer": can_answer}}

                # 成功完成，退出重试循环
                return

            except Exception as e:
                error_str = str(e)
                # 检查是否是网络/API错误
                is_network_error = any(keyword in error_str.lower() for keyword in
                                      ['connection', 'ssl', 'eof', 'reset', 'timeout', '443',
                                       'dashscope', 'embedding'])

                if retry < max_retries - 1:
                    if is_network_error:
                        wait_time = (retry + 1) * 2  # 2, 4, 6秒
                        logger.warning(f"流式查询网络错误，{wait_time}秒后重试: {error_str[:100]}")
                    else:
                        wait_time = 1
                        logger.warning(f"流式查询出错，{wait_time}秒后重试: {error_str[:100]}")

                    time.sleep(wait_time)
                else:
                    # 最后一次重试也失败了
                    logger.error(f"❌ 流式查询失败（重试{max_retries}次后）: {e}", exc_info=True)

                    if is_network_error:
                        error_msg = "网络连接不稳定，请稍后重试。如果问题持续，请检查网络连接或使用 python test_network.py 诊断。"
                    else:
                        error_msg = f"查询出错: {str(e)}"

                    yield {"type": "error", "data": error_msg}

    def add_chat_history(self, question: str, answer: str):
        """添加对话历史"""
        self.chat_history.append({
            "role": "user",
            "content": question
        })
        self.chat_history.append({
            "role": "assistant",
            "content": answer
        })

        if len(self.chat_history) > 20:
            self.chat_history = self.chat_history[-20:]

    def clear_chat_history(self):
        """清空对话历史"""
        self.chat_history = []

    def get_stats(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        try:
            collection_info = self.qdrant_client.get_collection(config.QDRANT_COLLECTION)
            return {
                "document_count": collection_info.points_count,
                "collection_name": config.QDRANT_COLLECTION,
                "embedding_model": config.EMBEDDING_MODEL,
                "llm_model": config.LLM_MODEL,
            }
        except Exception as e:
            return {
                "error": str(e)
            }

    def _calculate_file_hash(self, file_path: str) -> str:
        """计算文件的哈希值用于检测变化"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def _load_index_cache(self) -> Dict[str, Any]:
        """加载索引缓存"""
        try:
            if os.path.exists(self.index_cache_file):
                with open(self.index_cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"加载索引缓存失败: {e}")
        return {"indexed_files": {}, "last_update": None}

    def _save_index_cache(self, cache: Dict[str, Any]):
        """保存索引缓存"""
        try:
            os.makedirs(os.path.dirname(self.index_cache_file), exist_ok=True)
            with open(self.index_cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"保存索引缓存失败: {e}")

    def _get_files_to_index(self, directory: str) -> List[Path]:
        """获取需要索引的文件（增量）"""
        doc_path = Path(directory)
        if not doc_path.exists():
            return []

        cache = self._load_index_cache()
        indexed_files = cache.get("indexed_files", {})
        files_to_index = []

        # 检查PDF文件
        for pdf_file in doc_path.glob("*.pdf"):
            try:
                file_hash = self._calculate_file_hash(str(pdf_file))
                file_key = str(pdf_file)

                # 文件不存在或哈希值不同，需要重新索引
                if file_key not in indexed_files or indexed_files[file_key] != file_hash:
                    files_to_index.append(pdf_file)
            except Exception as e:
                logger.warning(f"检查文件 {pdf_file.name} 失败: {e}")
                files_to_index.append(pdf_file)  # 出错时也索引

        # 检查TXT文件
        for txt_file in doc_path.glob("*.txt"):
            try:
                file_hash = self._calculate_file_hash(str(txt_file))
                file_key = str(txt_file)

                if file_key not in indexed_files or indexed_files[file_key] != file_hash:
                    files_to_index.append(txt_file)
            except Exception as e:
                logger.warning(f"检查文件 {txt_file.name} 失败: {e}")
                files_to_index.append(txt_file)

        return files_to_index

    def load_documents_incremental(self, directory: str = None, verbose: bool = True,
                                   progress_callback: Optional[Callable] = None) -> Dict[str, Any]:
        """增量加载文档（只索引新增或修改的文件）"""
        if directory is None:
            directory = config.KNOWLEDGE_BASE_PATH

        doc_path = Path(directory)
        if not doc_path.exists():
            logger.warning(f"知识库目录不存在: {directory}")
            return {"success": 0, "skipped": 0, "failed": 0, "total": 0}

        if verbose:
            print("📚 检查文档更新...")

        # 获取需要索引的文件
        files_to_index = self._get_files_to_index(directory)

        if not files_to_index:
            if verbose:
                print("✓ 所有文档已是最新，无需重新索引")
            return {"success": 0, "skipped": 0, "failed": 0, "total": 0}

        if verbose:
            print(f"📝 发现 {len(files_to_index)} 个新增/修改的文件，开始索引...")

        # 加载文档
        documents = []
        for file_path in files_to_index:
            try:
                if file_path.suffix.lower() == '.pdf':
                    from llama_index.core import SimpleDirectoryReader
                    reader = SimpleDirectoryReader(input_files=[str(file_path)])
                    docs = reader.load_data()
                    documents.extend(docs)
                    if verbose:
                        print(f"  ✓ 加载: {file_path.name}")
                elif file_path.suffix.lower() == '.txt':
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    doc = Document(text=content, metadata={"filename": file_path.name})
                    documents.append(doc)
                    if verbose:
                        print(f"  ✓ 加载: {file_path.name}")
            except Exception as e:
                logger.error(f"加载文件失败 {file_path.name}: {e}")
                if verbose:
                    print(f"  ✗ 加载失败: {file_path.name}")

        if not documents:
            if verbose:
                print("⚠️  未找到可加载的文档")
            return {"success": 0, "skipped": 0, "failed": 0, "total": 0}

        # 索引文档（带重试）
        success_count = 0
        failed_count = 0
        total_docs = len(documents)

        cache = self._load_index_cache()

        for i, doc in enumerate(documents):
            max_retries = 8
            for retry in range(max_retries):
                try:
                    self.index.insert(doc)
                    success_count += 1

                    if verbose:
                        if retry > 0:
                            print(f"  ✓ 重试 {retry} 次后成功: {i+1}/{total_docs}")
                        else:
                            print(f"  ✓ 索引: {i+1}/{total_docs}")

                    # 更新缓存
                    filename = doc.metadata.get('file_name', doc.metadata.get('filename', ''))
                    if filename:
                        file_path = os.path.join(directory, filename)
                        if os.path.exists(file_path):
                            file_hash = self._calculate_file_hash(file_path)
                            cache["indexed_files"][file_path] = file_hash

                    # 进度回调
                    if progress_callback:
                        progress = (i + 1) / total_docs * 100
                        progress_callback(progress, f"已索引 {i+1}/{total_docs}")

                    # 延迟
                    if i < total_docs - 1:
                        time.sleep(1.5)
                    break
                except Exception as e:
                    if retry < max_retries - 1:
                        error_str = str(e)
                        is_network_error = any(keyword in error_str.lower() for keyword in
                                              ['connection', 'ssl', 'eof', 'reset', 'timeout', '443'])
                        wait_time = (retry + 1) * 3 if is_network_error else (retry + 1) * 2
                        time.sleep(wait_time)
                    else:
                        failed_count += 1
                        logger.error(f"文档索引失败: {e}")

        # 保存缓存
        cache["last_update"] = datetime.now().isoformat()
        self._save_index_cache(cache)

        if verbose:
            print(f"✓ 索引完成: 成功 {success_count}, 失败 {failed_count}, 总计 {total_docs}")

        return {
            "success": success_count,
            "skipped": 0,
            "failed": failed_count,
            "total": total_docs
        }

    def load_documents_async(self, directory: str = None, verbose: bool = True):
        """异步加载文档（在后台线程中执行）"""
        def load_worker():
            try:
                with self.loading_lock:
                    self.loading_state["is_loading"] = True
                    self.loading_state["status"] = "loading"
                    self.loading_state["start_time"] = datetime.now().isoformat()
                    self.loading_state["processed_files"] = 0
                    self.loading_state["failed_files"] = 0
                    self.loading_state["progress"] = 0.0

                result = self.load_documents_incremental(directory, verbose)

                with self.loading_lock:
                    self.loading_state["is_loading"] = False
                    self.loading_state["status"] = "completed"
                    self.loading_state["progress"] = 100.0
                    self.loading_state["processed_files"] = result["success"]
                    self.loading_state["failed_files"] = result["failed"]
                    self.loading_state["last_update"] = datetime.now().isoformat()

                logger.info(f"异步文档加载完成: {result}")

            except Exception as e:
                logger.error(f"异步文档加载失败: {e}", exc_info=True)
                with self.loading_lock:
                    self.loading_state["is_loading"] = False
                    self.loading_state["status"] = "error"
                    self.loading_state["error_message"] = str(e)
                    self.loading_state["last_update"] = datetime.now().isoformat()

        # 在后台线程中执行
        thread = threading.Thread(target=load_worker, daemon=True)
        thread.start()

        return thread

    def get_loading_state(self) -> Dict[str, Any]:
        """获取文档加载状态"""
        with self.loading_lock:
            return self.loading_state.copy()

    def is_loading(self) -> bool:
        """检查是否正在加载文档"""
        with self.loading_lock:
            return self.loading_state["is_loading"]

    def rebuild_index(self, directory: str = None, verbose: bool = True) -> int:
        """完全重建索引（清除缓存）"""
        # 清除缓存
        if os.path.exists(self.index_cache_file):
            os.remove(self.index_cache_file)
            logger.info("已清除索引缓存")

        if verbose:
            print("🔄 重新构建索引...")

        # 重新加载所有文档
        result = self.load_documents_incremental(directory, verbose)

        if verbose:
            print(f"✓ 索引重建完成: {result}")

        return result["success"]

