"""
LlamaIndex RAG引擎核心实现
"""
import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

# 配置日志
logger = logging.getLogger(__name__)

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Document,
    Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.llms.zhipuai import ZhipuAI
from llama_index.embeddings.zhipuai import ZhipuAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from config import config


class RAGEngine:
    """LlamaIndex RAG引擎"""

    def __init__(self):
        """初始化RAG引擎"""
        self.index: Optional[VectorStoreIndex] = None
        self.query_engine: Optional[RetrieverQueryEngine] = None
        self.chat_history: List[Dict[str, str]] = []

        # 初始化嵌入模型
        self.embed_model = ZhipuAIEmbedding(
            model=config.EMBEDDING_MODEL,
            api_key=config.ZHIPUAI_API_KEY,
        )

        # 初始化LLM
        self.llm = ZhipuAI(
            model=config.LLM_MODEL,
            api_key=config.ZHIPUAI_API_KEY,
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
            # 创建Qdrant持久化存储
            qdrant_path = Path(config.QDRANT_PATH)
            qdrant_path.mkdir(parents=True, exist_ok=True)

            self.qdrant_client = QdrantClient(path=config.QDRANT_PATH)

            # 检查collection是否存在
            collections = self.qdrant_client.get_collections().collections
            collection_names = [col.name for col in collections]

            if config.QDRANT_COLLECTION not in collection_names:
                # 创建collection
                self.qdrant_client.create_collection(
                    collection_name=config.QDRANT_COLLECTION,
                    vectors_config=VectorParams(
                        size=1024,  # embedding-3的维度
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
            # 创建vector store
            vector_store = QdrantVectorStore(
                client=self.qdrant_client,
                collection_name=config.QDRANT_COLLECTION,
            )

            # 创建storage context
            storage_context = StorageContext.from_defaults(vector_store=vector_store)

            # 尝试加载现有索引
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
        """从目录加载文档"""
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

        # 添加文档到索引
        try:
            for doc in documents:
                self.index.insert(doc)

            if verbose:
                print(f"✓ 成功索引 {len(documents)} 个文档")
            return len(documents)
        except Exception as e:
            logger.error(f"索引文档失败: {e}")
            return 0

    def create_query_engine(self, use_rag_fusion: bool = True, use_rerank: bool = True, verbose: bool = True):
        """创建查询引擎（支持RAG-Fusion和重排序）"""
        # 获取基础检索器
        base_retriever = self.index.as_retriever(
            similarity_top_k=config.TOP_K,
        )

        # 如果启用RAG-Fusion
        if use_rag_fusion:
            # 使用QueryFusionRetriever实现RAG-Fusion
            retriever = QueryFusionRetriever(
                retrievers=[base_retriever],
                num_queries=config.RAG_FUSION_QUERIES,
                use_async=True,
            )
        else:
            retriever = base_retriever

        # 创建查询引擎
        self.query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            llm=self.llm,
            streaming=False,  # 默认不使用流式，在API层处理
        )

        if verbose:
            print(f"✓ 查询引擎创建成功 (RAG-Fusion: {use_rag_fusion}, Rerank: {use_rerank})")

    def query(self, question: str, use_stream: bool = False, verbose: bool = False) -> Dict[str, Any]:
        """
        执行查询

        Args:
            question: 用户问题
            use_stream: 是否使用流式输出
            verbose: 是否打印详细日志

        Returns:
            包含答案、来源等信息的字典
        """
        if self.query_engine is None:
            self.create_query_engine(verbose=verbose)

        try:
            if verbose:
                print(f"🔍 查询: {question}")

            # 执行查询
            response = self.query_engine.query(question)

            # 提取来源文档
            sources = []
            if hasattr(response, 'source_nodes'):
                for node in response.source_nodes:
                    source = {
                        "content": node.node.text[:200] + "..." if len(node.node.text) > 200 else node.node.text,
                        "metadata": node.node.metadata,
                        "score": node.score if hasattr(node, 'score') else 0.0,
                    }
                    sources.append(source)

            # 判断能否回答
            answer_text = str(response).strip()
            cannot_answer_keywords = [
                "无法回答", "无法提供", "信息不足", "没有提到",
                "不知道", "不清楚", "未提及", "无法找到"
            ]
            can_answer = not any(keyword in answer_text for keyword in cannot_answer_keywords)

            if verbose:
                print(f"✓ 查询完成")

            return {
                "answer": answer_text,
                "can_answer": can_answer,
                "sources": sources,
            }

        except Exception as e:
            logger.error(f"查询出错: {e}")
            return {
                "answer": f"查询出错: {str(e)}",
                "can_answer": False,
                "sources": [],
            }

    def query_stream(self, question: str):
        """
        流式查询

        Args:
            question: 用户问题

        Yields:
            流式响应的文本块
        """
        if self.query_engine is None:
            self.create_query_engine()

        # 创建流式查询引擎
        streaming_engine = RetrieverQueryEngine.from_args(
            retriever=self.query_engine.retriever,
            llm=self.llm,
            streaming=True,
        )

        try:
            response = streaming_engine.query(question)

            # 获取来源信息
            sources = []
            if hasattr(response, 'source_nodes'):
                for node in response.source_nodes:
                    source = {
                        "content": node.node.text[:200] + "..." if len(node.node.text) > 200 else node.node.text,
                        "metadata": node.node.metadata,
                        "score": node.score if hasattr(node, 'score') else 0.0,
                    }
                    sources.append(source)

            # 流式输出答案
            yield {"type": "sources", "data": sources}

            for text_chunk in response.response_gen:
                yield {"type": "token", "data": text_chunk}

            # 判断能否回答
            answer_text = str(response).strip()
            cannot_answer_keywords = [
                "无法回答", "无法提供", "信息不足", "没有提到",
                "不知道", "不清楚", "未提及", "无法找到"
            ]
            can_answer = not any(keyword in answer_text for keyword in cannot_answer_keywords)

            yield {"type": "end", "data": {"can_answer": can_answer}}

        except Exception as e:
            yield {"type": "error", "data": str(e)}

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

        # 保留最近10轮对话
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
