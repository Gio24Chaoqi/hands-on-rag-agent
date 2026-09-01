"""
第一步：把 docs/ 里的 PDF 读进来，切块，嵌入，持久化到 chroma_db_bailian/
只需要跑一次（或者新增 PDF 后重跑）。
"""

import os
import shutil
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from model_provider import EMBEDDING_MODEL, create_embeddings

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = os.getenv("DOCS_DIR", str(BASE_DIR / "docs"))
CHROMA_DIR = os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db_bailian"))
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
BATCH_SIZE = 10       # text-embedding-v4 每次最多发送 10 个 chunk


def clear_directory(path: Path):
    """清空目录内容但保留目录本身，兼容 Docker bind mount。"""
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def main():
    # 1. 加载 PDF
    print(f"正在加载 {DOCS_DIR}/ 下的 PDF...")
    loader = PyPDFDirectoryLoader(DOCS_DIR)
    docs = loader.load()
    print(f"  共加载 {len(docs)} 页")

    if not docs:
        print("没有找到 PDF，请把课件放到 docs/ 文件夹里再运行。")
        return

    # 2. 切块
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", ".", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"  切成 {len(chunks)} 个 chunk（大小={CHUNK_SIZE}，重叠={CHUNK_OVERLAP}）")

    # 3. 嵌入 + 持久化（分批，避免免费层限速）
    print("正在嵌入并写入向量库...")
    embeddings = create_embeddings()
    print(f"  Embedding 模型：{EMBEDDING_MODEL}")

    chroma_path = Path(CHROMA_DIR)
    if chroma_path.exists() and any(chroma_path.iterdir()):
        clear_directory(chroma_path)
        print(f"  已清空旧的 {CHROMA_DIR}/")

    total = len(chunks)
    vectorstore = None
    for i in range(0, total, BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=CHROMA_DIR,
            )
        else:
            vectorstore.add_documents(batch)

        done = min(i + BATCH_SIZE, total)
        print(f"  [{done}/{total}] 已嵌入")

    print(f"  向量库已保存到 {CHROMA_DIR}/，共 {vectorstore._collection.count()} 条向量")
    print("完成！现在可以运行 rag_persistent.py 来提问了。")


if __name__ == "__main__":
    main()
