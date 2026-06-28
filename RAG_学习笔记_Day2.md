# 金融 RAG + Agent 学习笔记（Day 2）

> 接 Day 1：把内存版 RAG 升级成持久化向量库，再把 RAG 变成会自主决策的 Agent。
> 今天用的是自己的深度学习课件 PDF（不是金融资料——RAG 引擎不挑内容，一样的逻辑）。

---

## 0. 今日进度对照全局地图

1. 跑通一次 LLM 调用 ✅
2. 手动 RAG ✅
3. 自动检索 ✅
4. **持久化向量库** ✅（今天）
5. **把 RAG 变成 Agent** ✅（今天）
6. FastAPI 接口 ⬜
7. evaluation / Docker / README ⬜

---

## 1. 持久化向量库

### 1.1 为什么要持久化

Day 1 的向量库是内存版——脚本结束就消失，每次启动都要重建。
持久化之后：

- `build_vector_store.py`（建库）只需要跑**一次**，把向量写到磁盘的 `chroma_db/` 目录
- `rag_persistent.py`（查询）每次秒级加载，不需要重新 embed

**类比**：建库 = 编索引；查询 = 查索引。第一步慢，之后快。

### 1.2 PDF 加载 + 切块

```python
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFDirectoryLoader("docs")   # 把 PDF 放到 docs/ 即可
docs = loader.load()                    # 每页 = 一个 Document，含 source/page metadata

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
    separators=["\n\n", "\n", "。", ".", " ", ""],
)
chunks = splitter.split_documents(docs)
```

**为什么要切块（chunking）**：
- 一页 PDF 可能有 2000 字，但一次 embedding 最好控制在 500-1000 字
- 切太小：每块语义不完整，检索出来的 context 碎；切太大：embedding 精度下降，而且占 token 多
- `chunk_overlap=100`：相邻块有 100 字重叠，防止重要信息恰好被切断在两块中间

**`RecursiveCharacterTextSplitter` 的切法**：按分隔符列表从左到右尝试，优先在段落换行处切，切不到再找句子，再找空格，最后强切——尽量不把完整语义单位切碎。

### 1.3 分批 embed，应对免费层限速

免费层限额：**100 次/分钟**（per model per project）。  
762 页课件切出 782 个 chunk，一次全送直接超速 → 429 错误。

解法：分批 + 批次间等待：

```python
BATCH_SIZE = 80
BATCH_PAUSE = 65   # 秒，留一点余量

vectorstore = None
for i in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[i : i + BATCH_SIZE]
    if vectorstore is None:
        vectorstore = Chroma.from_documents(batch, embedding=embeddings, persist_directory=CHROMA_DIR)
    else:
        vectorstore.add_documents(batch)
    if i + BATCH_SIZE < len(chunks):
        time.sleep(BATCH_PAUSE)
```

> 782 个 chunk 分 10 批，每批间等 65 秒，总共约 10 分钟。建一次，以后秒开。

### 1.4 持久化加载

```python
# 加载（不传 documents，从磁盘读）
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
```

---

## 2. 从 RAG 到 Agent

### 2.1 核心区别

| | 固定流程 RAG（Day 1 / `rag_persistent.py`） | Agent（`rag_agent.py`） |
|---|---|---|
| **谁决定要不要检索** | 代码写死，永远检索 | LLM 自己决定 |
| **检索几次** | 固定 1 次 | 可以 0 次或多次 |
| **问"你好"** | 浪费一次 API 检索 | 直接回答，不调工具 |
| **问复杂问题** | 固定关键词检索 1 次 | 可以换词检索多次 |

**Agent 的本质**：LLM + 工具列表 + 决策循环。模型先看问题，决定要不要调哪个工具，看结果再决定下一步，直到能给出最终答案。

### 2.2 把检索包成 Tool

```python
from langchain_core.tools import tool

@tool
def search_course_notes(query: str) -> str:
    """
    在深度学习课件向量库中搜索相关内容。
    当需要回答课程知识点、概念定义、算法细节时调用。
    query 应为简洁的中英文关键词或短句。
    """
    docs = _retriever.invoke(query)
    return format_docs(docs)
```

**docstring 很重要**：LLM 靠它决定要不要、何时调用这个工具——相当于工具的"说明书"，写得越清楚，Agent 决策越准。

### 2.3 用 LangGraph 构建 Agent

LangChain 1.3.x 已把 Agent 全面迁移到 LangGraph，`AgentExecutor` 和 `create_tool_calling_agent` 已废弃。现在用：

```python
from langgraph.prebuilt import create_react_agent

agent = create_react_agent(llm, tools=[search_course_notes], prompt=SYSTEM_PROMPT)

# 调用
result = agent.invoke({"messages": [HumanMessage(content=question)]})
final_msg = result["messages"][-1]
```

**ReAct 循环**（Reasoning + Acting）：
```
LLM 看问题
  → 觉得需要检索 → 调 tool → 看结果
  → 觉得结果够了 → 生成最终回答
  （也可以再调一次 tool，换个 query）
```

### 2.4 怎么知道有没有命中 RAG

Agent 调用工具时，返回的 `messages` 列表里会多出一条 `ToolMessage`：

```python
from langchain_core.messages import ToolMessage

used_rag = any(isinstance(m, ToolMessage) for m in result["messages"])
```

- 有 `ToolMessage` → Agent 主动检索了，RAG 命中
- 没有 → Agent 直接回答（问候、超出课件范围等）

---

## 3. 今天踩过的坑

| 坑 | 原因 | 解法 |
|---|---|---|
| `text-embedding-004` 404 | v1beta API 不支持该名称 | 改成 `gemini-embedding-001`（和 `embed_intro.py` 保持一致） |
| embedding 429 限速 | 免费层 100 次/分钟，782 chunk 一次全送 | 分批 80 个，批次间 sleep 65s |
| `No module named 'langchain'` | 只装了 `langchain-community`，核心包没装 | `pip install langchain` |
| `cannot import create_tool_calling_agent` | langchain 1.3.x 已废弃该 API | 改用 `langgraph.prebuilt.create_react_agent` |
| 回答显示为 dict 列表而非字符串 | Gemini 3.x 返回 content blocks 列表 | 判断类型，提取 `text` 字段 |

---

## 4. 我现在掌握的认知清单（累积）

**Day 1 基础继续有效**，新增：

- 持久化向量库 = 建一次，秒级加载；`persist_directory` 参数搞定
- Chunking：`RecursiveCharacterTextSplitter`，size≈800，overlap≈100，按语义分隔符优先
- 免费层限速实战：批次 + sleep，不能一次全送
- Agent vs RAG：**固定流程 vs 自主决策**，核心差别是"谁决定要不要检索"
- Tool 的 docstring = 工具说明书，LLM 靠它决策，要写清楚
- LangGraph `create_react_agent` = 现代 Agent 构建方式（langchain 1.3+ 的推荐）
- ReAct 循环：推理 → 行动 → 观察结果 → 再推理，直到可以回答
- 通过 `ToolMessage` 判断 Agent 是否调用了工具

---

## 5. 下次从这里继续

**第五步：套上 FastAPI，把 Agent 暴露成 HTTP 接口**
- `POST /chat`，收 `question`，返 `answer` + `sources` + `used_rag`
- 这一步之后，前端/脚本/其他服务都能调用

**之后的路**：
- LLM-as-Judge 评测（faithfulness、relevance 打分）
- Docker 容器化
- README + GitHub 发布

---

## 附：今天创建 / 修改的文件

| 文件 | 作用 |
|---|---|
| `docs/` | 存放 PDF 课件（建库原料） |
| `chroma_db/` | 持久化向量库（自动生成，不用手动管） |
| `build_vector_store.py` | 一次性建库：PDF → 切块 → embed → 存盘 |
| `rag_persistent.py` | 从磁盘加载向量库，做交互式问答，显示命中来源 |
| `rag_agent.py` | LangGraph Agent：LLM 自主决定要不要检索，并显示是否命中 RAG + 来源页码 |
