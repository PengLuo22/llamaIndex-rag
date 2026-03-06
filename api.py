"""
FastAPI后端服务 - LlamaIndex RAG系统
支持流式输出和多轮对话
"""
import os
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from rag_engine import RAGEngine
from config import config

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logging.getLogger("llama_index").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


# 请求模型
class QueryRequest(BaseModel):
    """查询请求"""
    question: str = Field(..., description="用户问题", min_length=1)
    top_k: Optional[int] = Field(default=5, description="检索数量", ge=1, le=10)
    use_rag_fusion: Optional[bool] = Field(default=True, description="是否使用RAG-Fusion")
    stream: Optional[bool] = Field(default=False, description="是否流式输出")


class QueryResponse(BaseModel):
    """查询响应"""
    answer: str
    can_answer: bool
    sources: List[Dict[str, Any]]


class ChatHistoryItem(BaseModel):
    """对话历史项"""
    role: str
    content: str


# 全局RAG引擎
rag_engine: Optional[RAGEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global rag_engine

    # 启动时初始化
    print("=" * 50)
    print("🚀 LlamaIndex RAG系统启动中...")
    print("=" * 50)

    try:
        # 验证配置
        config.validate()
        print("✓ 配置验证通过")

        # 初始化RAG引擎（带网络错误重试）
        max_init_retries = 3
        for init_retry in range(max_init_retries):
            try:
                rag_engine = RAGEngine()
                print("✓ RAG引擎初始化完成")
                break
            except Exception as e:
                if init_retry < max_init_retries - 1:
                    wait_time = (init_retry + 1) * 5
                    print(f"⚠️  RAG引擎初始化失败，等待{wait_time}秒后重试... ({init_retry + 1}/{max_init_retries})")
                    import time
                    time.sleep(wait_time)
                else:
                    raise

        # 创建查询引擎（即使没有文档也创建）
        rag_engine.create_query_engine(use_rerank=config.USE_RERANK)
        print("✓ 查询引擎就绪")

        print("=" * 50)
        print("✅ 系统启动完成！")
        print("📚 文档将在后台异步加载...")
        print("=" * 50)

        # 异步加载文档（不阻塞启动）
        rag_engine.load_documents_async()

    except Exception as e:
        print(f"✗ 启动失败: {e}")
        logger.error(f"启动失败详细信息", exc_info=True)
        raise

    yield

    # 关闭时清理
    print("系统关闭...")


# 创建FastAPI应用
app = FastAPI(
    title="LlamaIndex RAG知识库问答系统",
    description="基于LlamaIndex + Qdrant + ZhipuAI的本地知识库问答系统",
    version="1.0.0",
    lifespan=lifespan
)

# 挂载静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    """首页"""
    return {
        "message": "LlamaIndex RAG知识库问答系统",
        "version": "1.0.0",
        "docs": "/docs",
        "ui": "/static/index.html"
    }


@app.get("/api/health")
async def health_check():
    """健康检查"""
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="系统未初始化")

    stats = rag_engine.get_stats()
    return {
        "status": "ok",
        "rag_engine_ready": True,
        **stats
    }


@app.post("/api/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    查询接口（非流式）

    Args:
        request: 查询请求

    Returns:
        查询响应，包含答案、来源等信息
    """
    logger.info(f"📥 收到查询请求: question='{request.question}', top_k={request.top_k}, use_rag_fusion={request.use_rag_fusion}")
    
    if rag_engine is None:
        logger.error("❌ RAG引擎未初始化")
        raise HTTPException(status_code=503, detail="系统未初始化")

    try:
        # 执行查询
        logger.info("🔍 开始执行查询")
        result = rag_engine.query(request.question)
        logger.info(f"✓ 查询完成: can_answer={result['can_answer']}, sources={len(result['sources'])}")

        # 添加到对话历史
        logger.info("💾 保存对话历史")
        rag_engine.add_chat_history(request.question, result["answer"])

        logger.info("📤 返回查询结果")
        return QueryResponse(
            answer=result["answer"],
            can_answer=result["can_answer"],
            sources=result["sources"]
        )

    except Exception as e:
        logger.error(f"❌ 查询出错: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query/stream")
async def query_stream(request: QueryRequest):
    """
    查询接口（流式输出）

    Args:
        request: 查询请求

    Returns:
        流式响应
    """
    logger.info(f"📥 收到流式查询请求: question='{request.question}', top_k={request.top_k}, use_rag_fusion={request.use_rag_fusion}")
    
    if rag_engine is None:
        logger.error("❌ RAG引擎未初始化")
        raise HTTPException(status_code=503, detail="系统未初始化")

    async def generate():
        """生成流式响应"""
        try:
            logger.info("🔄 开始生成流式响应")
            full_answer = ""
            chunk_count = 0

            # 立即发送开始状态
            yield f"data: {json.dumps({'type': 'status', 'data': '🔍 正在分析问题...'})}\n\n"

            # 流式查询
            logger.info("🔍 开始调用RAG引擎流式查询")
            for chunk in rag_engine.query_stream(request.question):
                chunk_count += 1
                logger.debug(f"📦 收到chunk #{chunk_count}: {chunk.get('type')}")
                chunk_type = chunk.get("type")
                chunk_data = chunk.get("data", "")

                if chunk_type == "info":
                    # 发送重试信息
                    logger.info(f"ℹ️  发送信息: {chunk_data}")
                    yield f"data: {json.dumps({'type': 'info', 'data': chunk_data})}\n\n"

                elif chunk_type == "sources":
                    # 发送来源信息
                    logger.info(f"📎 发送来源信息: {len(chunk_data)}个来源")
                    yield f"data: {json.dumps({'type': 'sources', 'data': chunk_data})}\n\n"

                elif chunk_type == "token":
                    # 发送文本token
                    full_answer += chunk_data
                    if chunk_count % 10 == 0:  # 每10个token记录一次
                        logger.debug(f"✍️  已发送{chunk_count}个token，当前长度: {len(full_answer)}")
                    yield f"data: {json.dumps({'type': 'token', 'data': chunk_data})}\n\n"

                elif chunk_type == "end":
                    # 发送结束信息
                    can_answer = chunk_data.get("can_answer", True)
                    logger.info(f"✅ 流式响应完成: 总token数={chunk_count}, 可回答={can_answer}, 答案长度={len(full_answer)}")
                    yield f"data: {json.dumps({'type': 'end', 'data': {'can_answer': can_answer}})}\n\n"

                    # 添加到对话历史
                    logger.info("💾 保存对话历史")
                    rag_engine.add_chat_history(request.question, full_answer)

                elif chunk_type == "error":
                    # 发送错误信息
                    yield f"data: {json.dumps({'type': 'error', 'data': chunk_data})}\n\n"

        except Exception as e:
            logger.error(f"❌ 流式生成过程出错: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"

    logger.info("🚀 返回流式响应")
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    上传文档到知识库

    Args:
        file: 上传的文件

    Returns:
        上传结果
    """
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="系统未初始化")

    try:
        # 保存文件
        from pathlib import Path
        upload_dir = Path(config.KNOWLEDGE_BASE_PATH)
        upload_dir.mkdir(parents=True, exist_ok=True)

        file_path = upload_dir / file.filename

        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # 重新加载文档
        doc_count = rag_engine.load_documents()

        return {
            "message": "文档上传成功",
            "filename": file.filename,
            "total_documents": doc_count
        }

    except Exception as e:
        logger.error(f"❌ 查询出错: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/documents/list")
async def list_documents():
    """
    列出知识库中的文档

    Returns:
        文档列表
    """
    try:
        from pathlib import Path
        kb_path = Path(config.KNOWLEDGE_BASE_PATH)
        if not kb_path.exists():
            return {"documents": []}

        documents = []
        for file in kb_path.glob("*"):
            if file.is_file():
                documents.append({
                    "filename": file.name,
                    "size": file.stat().st_size,
                    "modified": file.stat().st_mtime
                })

        return {"documents": documents}

    except Exception as e:
        logger.error(f"❌ 查询出错: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/clear")
async def clear_chat_history():
    """
    清空对话历史

    Returns:
        操作结果
    """
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="系统未初始化")

    rag_engine.clear_chat_history()
    return {"message": "对话历史已清空"}


@app.get("/api/chat/history")
async def get_chat_history():
    """
    获取对话历史

    Returns:
        对话历史
    """
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="系统未初始化")

    return {"history": rag_engine.chat_history}


@app.get("/api/documents/loading-status")
async def get_loading_status():
    """
    获取文档加载状态

    Returns:
        加载状态信息
    """
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="系统未初始化")

    return rag_engine.get_loading_state()


@app.post("/api/documents/reload")
async def reload_documents():
    """
    重新加载文档（异步）

    Returns:
        加载任务信息
    """
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="系统未初始化")

    # 检查是否正在加载
    if rag_engine.is_loading():
        return {
            "status": "already_loading",
            "message": "文档正在加载中，请稍后",
            "loading_state": rag_engine.get_loading_state()
        }

    # 异步重新加载
    rag_engine.load_documents_async()

    return {
        "status": "started",
        "message": "文档加载已开始",
        "loading_state": rag_engine.get_loading_state()
    }


@app.post("/api/documents/rebuild")
async def rebuild_index():
    """
    完全重建索引（清除缓存）

    Returns:
        重建结果
    """
    if rag_engine is None:
        raise HTTPException(status_code=503, detail="系统未初始化")

    # 检查是否正在加载
    if rag_engine.is_loading():
        raise HTTPException(
            status_code=409,
            detail="文档正在加载中，请等待当前加载完成后再重建索引"
        )

    try:
        # 同步重建索引
        doc_count = rag_engine.rebuild_index()

        return {
            "status": "success",
            "message": f"索引重建完成，共索引 {doc_count} 个文档",
            "document_count": doc_count
        }
    except Exception as e:
        logger.error(f"重建索引失败: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


import json


if __name__ == "__main__":
    import sys

    # 检查是否启用开发模式（热重载）
    reload_mode = "--reload" in sys.argv or "-r" in sys.argv

    uvicorn.run(
        "api:app",
        host=config.HOST,
        port=config.PORT,
        reload=reload_mode,  # 开发模式启用热重载
        reload_dirs=["./"] if reload_mode else None,  # 监控当前目录
        log_level="info",
        access_log=True
    )
