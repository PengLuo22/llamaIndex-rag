# LlamaIndex 本地知识库检索项目

基于 LlamaIndex + Qdrant + DeepSeek 的本地知识库问答系统。

## 功能特点

- ✅ 支持上传 PDF 文档构建知识库
- ✅ 使用 Qdrant 进行高效的向量检索并持久化到本地
- ✅ 基于 LlamaIndex 构建问答引擎
- ✅ 支持流式输出和多轮对话
- ✅ 支持 RAG-Fusion 查询优化
- ✅ 支持检索后排序（Rerank）
- ✅ 智能判断能否回答，拒绝编造
- ✅ 提供完整的出处引用
- ⚡ **异步文档加载** - 秒级启动，增量索引
- 🔄 **自动重试机制** - 网络错误自动恢复
- 📊 **实时加载监控** - 查询文档加载状态
- ✨ **响应式打字机效果** - 即时反馈，逐字显示

## 技术栈

- **LlamaIndex**: 数据框架用于LLM应用
- **Qdrant**: 向量数据库，支持本地持久化
- **DashScope**: 阿里云的嵌入模型服务
  - 嵌入模型: text-embedding-v4
- **DeepSeek**: DeepSeek 的对话模型
  - 对话模型: deepseek-v3
- **FastAPI**: 高性能 Web 框架

## 项目结构

```
llamaIndex-rag/
├── config.py              # 配置文件
├── rag_engine.py          # RAG引擎核心
├── api.py                 # FastAPI 后端服务
├── static/
│   └── index.html         # 前端页面（支持流式输出）
├── knowledge_base/        # 知识库目录
│   └── *.pdf              # 知识库文档
├── qdrant_data/           # Qdrant持久化数据
├── requirements.txt       # 依赖文件
└── .env.example           # 环境变量示例
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env` 并配置：

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入你的 API Keys：

```env
# API配置
DASHSCOPE_API_KEY=your-dashscope-api-key-here
DEEPSEEK_API_KEY=your-deepseek-api-key-here

# 模型配置
EMBEDDING_MODEL=text-embedding-v4
LLM_MODEL=deepseek-v3
```

获取 API Keys:
- DashScope: https://dashscope.console.aliyun.com/apiKey
- DeepSeek: https://platform.deepseek.com/api_keys

### 3. 准备知识库

将 PDF 文档放入 `knowledge_base/` 目录。项目已包含《浦发上海浦东发展银行西安分行个金客户经理考核办法.pdf》。

### 4. 启动服务（⚡ 秒级启动！）

```bash
python api.py
```

**启动日志：**
```
==================================================
🚀 LlamaIndex RAG系统启动中...
==================================================
✓ 配置验证通过
✓ RAG引擎初始化完成
✓ 查询引擎就绪
==================================================
✅ 系统启动完成！
📚 文档将在后台异步加载...
==================================================
```

**5-10秒后服务就绪**，文档在后台异步加载！

#### 异步加载特性：
- ⚡ **秒级启动** - 不再等待文档加载
- 🔄 **增量索引** - 只索引新增/修改的文件
- 📊 **实时监控** - 查询加载进度
- 🛡️ **不影响可用性** - 加载期间仍可查询

#### 查看加载进度：
```bash
curl http://localhost:8000/api/documents/loading-status
```

#### 详细说明：
- 快速开始：[ASYNC_QUICKSTART.md](ASYNC_QUICKSTART.md)
- 详细文档：[ASYNC_LOADING.md](ASYNC_LOADING.md)

服务将在 http://localhost:8000 启动。

### 5. 访问页面

浏览器打开 http://localhost:8000/static/index.html 即可使用。

## 功能特性说明

### RAG-Fusion

RAG-Fusion 通过生成多个查询变体并融合结果，提高检索准确率：

1. 原问题
2. 生成相似问题
3. 从不同角度重新表述
4. 分解为更具体的问题

然后融合所有查询的结果，提供更全面的答案。

### 检索后排序（Rerank）

使用 LLM 对检索到的文档进行重新排序，确保最相关的内容排在前面：
- 检索更多候选文档
- 基于 LLM 的相关性打分
- 返回最相关的 Top-K 结果

### 流式输出

支持实时流式输出，提升用户体验：
- 逐字显示生成内容
- 减少等待时间
- 更自然的交互体验

### 多轮对话

- 自动维护对话历史
- 支持上下文理解
- 可清空对话重新开始

## API 接口

### POST /api/query

查询接口（非流式）

**请求体：**
```json
{
  "question": "客户经理的考核指标有哪些？",
  "top_k": 5,
  "use_rag_fusion": true,
  "stream": false
}
```

**响应：**
```json
{
  "answer": "根据考核办法...",
  "can_answer": true,
  "sources": [
    {
      "content": "...",
      "metadata": {
        "file_name": "考核办法.pdf",
        "page_label": "1"
      },
      "score": 0.92
    }
  ]
}
```

### POST /api/query/stream

查询接口（流式输出）

使用 Server-Sent Events (SSE) 返回流式数据。

### GET /api/health

健康检查接口

**响应：**
```json
{
  "status": "ok",
  "rag_engine_ready": true,
  "document_count": 10,
  "collection_name": "knowledge_base"
}
```

### POST /api/documents/upload

上传文档到知识库

### GET /api/documents/list

列出知识库中的文档

### POST /api/chat/clear

清空对话历史

### GET /api/chat/history

获取对话历史

## 配置说明

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| DASHSCOPE_API_KEY | DashScope API密钥 | 必填 |
| DEEPSEEK_API_KEY | DeepSeek API密钥 | 必填 |
| EMBEDDING_MODEL | 嵌入模型 | text-embedding-v4 |
| LLM_MODEL | 对话模型 | deepseek-v3 |
| LLM_TEMPERATURE | 生成温度 | 0.7 |
| CHUNK_SIZE | 文档切分块大小 | 512 |
| CHUNK_OVERLAP | 块之间重叠大小 | 50 |
| TOP_K | 检索返回的相关文档数 | 5 |
| RAG_FUSION_QUERIES | RAG-Fusion查询数量 | 3 |
| USE_RERANK | 是否使用检索后排序 | true |
| QDRANT_PATH | Qdrant数据存储路径 | ./qdrant_data |

## 注意事项

1. 首次运行时会自动从 PDF 文档构建向量索引，需要一些时间
2. 向量索引会持久化到 `qdrant_data` 目录，后续启动会直接加载
3. 如需重新构建索引，删除 `qdrant_data` 目录后重启即可
4. 确保已正确配置 DASHSCOPE_API_KEY 和 DEEPSEEK_API_KEY

## 常见问题

### Q: 如何添加新的文档？

A: 将 PDF 或 TXT 文件放入 `knowledge_base/` 目录，重启服务即可自动加载。

### Q: 支持哪些文档格式？

A: 目前支持 PDF 和 TXT 格式。

### Q: 如何调整检索精度？

A: 可以调整 `TOP_K`、`CHUNK_SIZE`、`CHUNK_OVERLAP` 等参数。

### Q: 流式输出和非流式有什么区别？

A: 流式输出可以实时看到生成过程，体验更好；非流式输出等待完整响应后一次性返回。

### Q: RAG-Fusion 和 Rerank 有什么区别？

A: RAG-Fusion 通过生成多个查询变体提高召回率；Rerank 对检索结果进行重排序提高准确率。两者可以同时使用。

## 开发建议

### 性能优化

1. 批量处理文档：一次加载多个文档
2. 调整 chunk_size：平衡精度和性能
3. 使用流式输出：提升用户体验
4. 关闭 Rerank：如果追求速度可以关闭重排序

### 扩展方向

1. 支持更多文档格式（Word、Markdown等）
2. 添加文档管理界面
3. 支持多语言
4. 添加用户认证
5. 支持多知识库切换

## 许可证

MIT License

## 日志和调试

### 查看日志

服务启动后会显示详细的日志信息，包括：
- 请求接收日志
- 查询执行日志
- 响应生成日志
- 错误信息

### 运行诊断

如果遇到问题，可以运行诊断脚本：

```bash
python diagnose.py
```

诊断脚本会检查：
1. 环境变量配置
2. DashScope API连接
3. DeepSeek API连接
4. Qdrant向量数据库
5. 知识库文件

### 常见问题解决

#### 1. DeepSeek API连接失败

确保 `.env` 文件中的 `DEEPSEEK_BASE_URL` 设置为：

```env
DEEPSEEK_BASE_URL=https://api.deepseek.com/beta
```

#### 2. 端口被占用

如果端口8000被占用，可以：

```bash
# 查看占用端口的进程
lsof -ti:8000

# 杀掉占用端口的进程
lsof -ti:8000 | xargs kill -9

# 或者修改端口
# 编辑.env文件：PORT=8001
```

#### 3. 流式接口无响应

检查：
1. 运行 `python diagnose.py` 确保所有连接正常
2. 查看服务器日志，检查是否有错误信息
3. 确保前端页面正确连接到 `/api/query/stream` 接口

#### 4. 向量数据库被占用

如果看到 "Storage folder is already accessed" 错误：

```bash
# 杀掉所有相关进程
pkill -f "python api.py"

# 等待几秒后重新启动
```

#### 5. DashScope API 网络连接问题 (port=443错误)

如果看到 `Connection reset by peer` 或 `SSL: UNEXPECTED_EOF_WHILE_READING` 错误：

**原因分析：**
- 网络连接不稳定
- SSL/TLS握手失败
- API调用频率过高
- 防火墙或代理问题

**解决方案：**

1. **运行网络诊断工具**
   ```bash
   python test_network.py
   ```
   这会测试DashScope API的连接状态并给出诊断建议。

2. **已自动优化代码**
   - ✅ 增加了重试次数（最多8次）
   - ✅ 实现了指数退避策略（3秒、6秒、9秒...）
   - ✅ 增加了请求延迟（1.5秒）
   - ✅ 改善了错误处理和日志

3. **临时解决方案**（仅在网络环境确实有问题时）
   在 `.env` 文件中添加：
   ```env
   PYTHONHTTPSVERIFY=0
   ```
   注意：这会禁用SSL验证，仅用于测试。

4. **如果问题持续存在**
   - 检查网络连接是否稳定
   - 尝试使用不同的网络环境
   - 检查防火墙设置
   - 考虑使用代理

**代码优化详情：**
- 启动时会自动重试3次初始化
- 文档索引时每个文档最多重试8次
- 自动识别网络错误并使用更长的等待时间
- 详细的错误日志帮助定位问题
