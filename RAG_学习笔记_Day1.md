# 金融 RAG + Agent 学习笔记（Day 1）

> 目标项目：一个金融领域的 RAG + Agent 全栈项目（LangChain 编排 + FastAPI 接口 + 向量库 RAG + LLM-as-Judge 评测 + Docker 部署 + GitHub）。
> 学习方式：一步步手搓，先理解每块为什么存在，再做工程化。

---

## 0. 全局地图：搭建顺序

一个 RAG + Agent 项目合理的建造顺序（每一步都建立在上一步之上）：

1. **跑通一次 LLM 调用** ✅（确认环境/key/依赖都对）
2. **手动 RAG** ✅（手动粘 context，理解"检索增强"到底增强了什么）
3. **自动检索** ✅（文档 → embedding → 向量库 → 检索 → 自动填进 prompt）
4. **变成 Agent** ⬜（把检索包成 tool，让模型自己决定要不要查）
5. **套上 FastAPI** ⬜（暴露成接口）
6. **evaluation / Docker / README** ⬜

> 核心心法：**先证明引擎能转，再去造车。** 不要一上来就上框架封装；手搓一遍，出问题时才知道是检索、prompt、还是模型本身的问题。

---

## 1. 环境与准备

### 1.1 选了 Gemini 作为 provider（免费 + 一个 key 全包）

对比过三个零成本起步选项：

| 选项 | 模型质量 | 要信用卡 | 含 embedding | 适合 |
|---|---|---|---|---|
| **Gemini 免费层** ✅ | Flash（中上） | 否 | ✅ 免费 | 本项目最省事，一个 key 全包 |
| OpenRouter 免费 | 开源模型 | 否 | ❌ 只有对话 | 想试很多种模型 |
| Anthropic $5 试用 | Claude（最强） | 需手机验证 | ❌ | 想体验最好质量 |

**选 Gemini 的关键原因**：它免费层**连 embedding 也免费**，所以生成 + 向量化一个 key 全包，省去本地装 PyTorch 那一坨重依赖。

### 1.2 拿 Gemini API key

- 入口：`aistudio.google.com/app/apikey` → Google 账号登录 → Create API key
- 粘进 `.env`：`GOOGLE_API_KEY=AIza...`

⚠️ **重要区分**：**Google AI Pro 订阅 ≠ API 额度。** Pro 管的是网页/App 那侧（Gemini app、Deep Research、NotebookLM 等），**不含 Cloud Gemini API 用量额度**。代码里调 API 走的还是 API 自己的免费层。（同理：Claude Pro ≠ Anthropic API。）

### 1.3 用 Anaconda 建环境

```bash
conda create -n fin-rag python=3.11
conda activate fin-rag
```

**心法：conda 管环境和 Python，pip 装包。**

```bash
pip install langchain-google-genai python-dotenv langchain-chroma chromadb
```

注意：
- 一定先 `conda activate fin-rag` 再 `pip install`，别装进 base（看提示符是 `(fin-rag)` 还是 `(base)`）
- LangChain 生态更新快，包统一用 pip 装，别 conda/pip 混装同一个包

### 1.4 模型名去哪确认（很重要的习惯）

Google 淘汰模型很勤（例：Gemini 2.0 Flash 在 2026-06-01 被关停），老教程里的型号名常已失效。**型号名永远以官方为准：**

1. 官方 Models 页：`ai.google.dev/gemini-api/docs/models`（一字不差复制）
2. AI Studio Playground 的模型下拉框
3. 代码列出 key 实际能调的（最准）：
   ```python
   from google import genai
   client = genai.Client()
   for m in client.models.list():
       print(m.name)
   ```

**本项目当前用：**
- 生成模型：`gemini-3.1-flash-lite`
- embedding 模型：`gemini-embedding-001`

---

## 2. 第一步：跑通一次 LLM 调用

`hello_llm.py`：

### 这步学到的

1. `.invoke()` 是 LangChain 所有组件的统一入口——后面 agent、retriever、judge 全是它。
2. 返回的是一个 **message 对象**，不是裸字符串。
3. **Gemini 3.x 这代带"思考"**，`resp.content` 是一个**内容块列表**（每块是 `{'type':'text','text':...,'extras':{'signature':...}}`），文本要从块里取。
   - 最简单：`resp.text`（自动拼接所有文本块）
   - 或手动：`resp.content[0]["text"]`
   - 那个 `signature` 是推理链签名，多轮对话保持思考连贯用的，现在不用管。

### 踩过的坑

- **`API key required` 报错** → `.env` 没被读到。Windows 默认隐藏扩展名，容易把文件存成 `.env.txt`。
  - 诊断：`load_dotenv()` 返回 `True/False` 看有没有找到文件；`dir /a` 看真实文件名
  - 修：`ren .env.txt .env`，并用 `load_dotenv(dotenv_path=Path(__file__).parent / ".env")` 锁定路径
- `.env` 内容格式：`GOOGLE_API_KEY=AIza...`（等号、不加引号、不加 export、不留占位符）

---

## 3. 第二步：手动 RAG —— 理解"增强"到底是什么

不碰向量库、不写检索。同一个问题问两遍：一遍不给资料，一遍手动把资料塞进 prompt，对比差别。

`manual_rag.py` 

### 关键观察

- **没 context**：模型不知道这家虚构公司，只能泛泛讲流动比率怎么算、行业标准……**答不到点上**，最后反过来向你索要数据。
- **有 context**：算出 0.8、指出低于 1.0、还主动拎出"现金流为负"的风险点。

### 这步学到的核心：RAG 的三段式结构

```
[指令]  请只依据资料回答，没有就说"资料中没有提到"
[资料]  {从文档检索出来的内容}
[问题]  {用户的提问}
```

- **"增强"的本质**：不是让模型变聪明，而是把它的**推理能力接到你的私有数据上**。
- 那句**"只依据资料、没有就说不知道"是缰绳**——防幻觉的关键。后面 evaluation 里的 **faithfulness（忠实度）** 打分，量的就是模型有没有守住这根缰绳。
- 小实验：问一个资料里没有的问题（"CEO 是谁？"），模型会老实说"资料中没有提到"——**"该不知道就说不知道"比答对还重要。**

---

## 4. 第三步：自动检索（embedding + 向量库）

### 4.1 (3a) embedding 是什么 —— 把文字变成"可比距离"的向量

`embed_intro.py` 

**核心概念**：embedding = 把文字变成一串数字（向量），让"**意思相近**"变成"**数字相近**"。于是"找相关资料"这种模糊的事，变成精确的数学问题——**找距离最近的向量**。

**关键体会**：问题写"偿还短期债务的能力"，能命中写"短期偿债能力"的句子，**一个字不重合照样命中**。embedding 抓的是**意思**不是字面——这就是向量检索比关键词搜索强的地方。

### 4.2 (3b) 向量库 —— 把上面这件事预先做好、查得飞快

`build_and_search.py` 关键部分：

```python
from langchain_chroma import Chroma

# 建库：自动把每段 embed 并存入
db = Chroma.from_texts(texts, embedding=embeddings, metadatas=metadatas)

# 检索：返回最相关的 k 段
results = db.similarity_search("怎么判断一家公司偿还短期债务的能力？", k=2)
```

- `similarity_search(question, k=2)` 背地里就是：**把问题 embed → 和库里每个向量比相似度 → 返回最近的 k 个**。和 3a 手写的 `cosine` 排序同一回事，只是 Chroma 做、而且快得多。
- 两个小知识点（先知道）：
  1. 现在是**内存版**库，脚本结束就没了。要持久化加 `persist_directory="..."`，建一次查多次。
  2. 现在"一段 = 一个块"。真实长文档要先**切块（chunking）** 再 embed——后面的小优化。

### 4.3 (3c) 闭合圈 —— 完整的自动 RAG

`rag.py` 核心函数：

```python
def rag_answer(question: str) -> str:
    # 1) 检索（第三步）：自动找出相关段落 = 替代第二步手动粘资料
    docs = db.similarity_search(question, k=3)
    context = "\n".join(f"- {d.page_content}" for d in docs)

    # 2) 填进三段式 prompt（第二步的结构，缰绳还在）
    prompt = f"""请只依据下面【资料】回答问题。如果资料里没有相关信息，就直接说"资料中没有提到"，不要编造。

【资料】
{context}

【问题】
{question}
"""
    # 3) 模型作答（第一步的 .invoke）
    return llm.invoke(prompt).text
```

**这个函数 = 一个最小但完整的 RAG。** 三行注释精确对应三步所学：
1. **检索** `similarity_search` = 第三步（找资料自动化）
2. **三段式 prompt** = 第二步（防幻觉缰绳没丢）
3. **作答** `llm.invoke` = 第一步（一路用到现在）

> 全程没用任何 RAG 框架封装，自己手搓出能跑的 RAG。市面上 RAG 系统的内核就是这个，剩下全是工程化。

---

## 5. 我现在掌握的认知清单

-  `.invoke()` 是 LangChain 统一入口；返回 message 对象不是字符串；Gemini 的 `content` 是内容块列表，用 `.text` 取文本
-  RAG 三段式：**指令 + 资料 + 问题**
-  "增强" = 把模型推理能力接到私有数据上
-  "只依据资料、没有就说不知道" = 防幻觉的缰绳 = 忠实度评测的源头
-  embedding = 文字→向量，意思近→距离近；语义检索 > 关键词检索
-  向量库 = 预存 embedding + 快速相似度检索（`similarity_search`）
-  完整 RAG = 检索 → 填三段式 prompt → 作答

---

## 6. 下次从这里继续

**可选的小升级（让知识库更真）**：从文件夹读 `.md`/`.txt` → 切块（chunking）→ 建持久化向量库（`persist_directory`），替代现在写死在代码里的 5 段文字。

**第四步：把 RAG 变成会决策的 Agent**
- 把 `rag_answer` 的检索动作包成一个 **tool**
- 让模型**自己决定**"这个问题要不要查库"（比如"你好"就不用检索）
- 这是从"固定流程 RAG"到"会自主决策的 Agent"的关键一跳
- 用到 LangChain v1 的 `from langchain.agents import create_agent`（注意：旧的 `AgentExecutor` / `create_react_agent` 已废弃）

**再之后**：FastAPI 接口 → LLM-as-Judge 评测 → Docker → README → GitHub

---

## 附：今天创建的文件清单

| 文件 | 作用 |
|---|---|
| `.env` | 存 `GOOGLE_API_KEY`（需被 .gitignore 排除，别提交） |
| `hello_llm.py` | 第一步：跑通一次 LLM 调用 |
| `manual_rag.py` | 第二步：手动 RAG，对比有/无 context |
| `embed_intro.py` | 3a：embedding 与余弦相似度直觉 |
| `build_and_search.py` | 3b：Chroma 向量库 + similarity_search |
| `rag.py` | 3c：完整的自动 RAG |
