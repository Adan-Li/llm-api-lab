"""
rag_mini.py — 最小 RAG demo（不引入向量库，numpy 手算余弦相似度）
演示五件事：
1. 离线索引：markdown 文档 → 按语义边界切 chunk（带 10-20% 重叠）→ embedding → 内存索引
2. 在线检索：问题 → embedding → 余弦相似度 top-k → 拼进 prompt → 生成回答
3. embedding 双通道：优先 DeepSeek 兼容接口，不可用自动退回本地 sentence-transformers
4. 可观测性：打印每个问题检索到的 top-k chunk 及相似度分数（检索质量肉眼可判）
5. "基于资料回答"prompt 模式：资料里没有就说不知道 —— RAG 是幻觉的工程兜底

运行：.venv\\Scripts\\python.exe rag_mini.py
注意：首次使用本地 embedding 时会从 HuggingFace 下载 bge-small-zh 模型（约 100MB），
     网络慢可先设镜像：set HF_ENDPOINT=https://hf-mirror.com
     模型下载过一次后，之后每次运行自动走离线模式读本地缓存，不再联网。
"""
import os
import re

import numpy as np
from openai import OpenAI

# 与 chat.py / tools_demo.py 同一套客户端
client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

MODEL = "deepseek-chat"
DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")

CHUNK_SIZE = 300        # chunk 目标长度（字符）。太大噪声多，太小语义碎 —— 切分是 RAG 最常见的效果瓶颈
MIN_CHUNK = 100         # 小于这个长度的 chunk 不单独成块（如文档标题），并入下一章节的 chunk
OVERLAP_RATIO = 0.15    # 重叠 15%（在 10-20% 区间内）：防止语义在切分边界被切断
TOP_K = 3               # 检索返回的 chunk 数

LOCAL_EMBED_MODEL = "BAAI/bge-small-zh-v1.5"  # 中文小模型，约 100MB，CPU 可跑
API_EMBED_MODEL = "deepseek-embedding"        # DeepSeek 兼容接口的模型名（若平台支持）


# ---------------------------------------------------------------------------
# 离线索引第一步：加载文档 + 按语义边界切 chunk
# ---------------------------------------------------------------------------
def load_documents(docs_dir):
    """加载目录下所有 markdown，返回 [(文件名, 全文), ...]"""
    docs = []
    for fname in sorted(os.listdir(docs_dir)):
        if fname.endswith(".md"):
            with open(os.path.join(docs_dir, fname), encoding="utf-8") as f:
                docs.append((fname, f.read()))
    return docs


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap_ratio=OVERLAP_RATIO):
    """
    按语义边界切分，返回 [(所属章节, chunk文本), ...]：
    1. 先按空行拆成段落块（我们的笔记里一个段落 = 一个知识点）
    2. markdown 标题是强边界：遇到标题先切一刀，并记录新章节名
    3. 贪心地把段落装进 chunk，塞满时把上一块尾巴（overlap 字符）接到下一块开头 ——
       重叠的意义：一个知识点若恰好被从中间切开，两个 chunk 各只有一半，
       重叠保证至少有一个 chunk 保留完整语义
    """
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]

    chunks = []
    current = ""
    section = ""  # 当前 chunk 所属的最近一个标题
    overlap = int(chunk_size * overlap_ratio)
    for block in blocks:
        first_line = block.splitlines()[0].strip()
        if first_line.startswith("#"):
            # 标题 = 章节边界：手上的 chunk 先封口，绝不跨章节拼接
            # 例外：手上的 chunk 太短（如只有文档标题），封口会产生噪声小 chunk，
            # 直接带进新章节继续拼
            if current and len(current) >= MIN_CHUNK:
                chunks.append((section, current))
                current = current[-overlap:] if overlap else ""
            section = first_line.lstrip("#").strip()
        candidate = current + "\n" + block if current else block
        if current and len(candidate) > chunk_size:
            chunks.append((section, current))
            current = current[-overlap:] + "\n" + block  # 尾巴重叠
        else:
            current = candidate
    if current:
        if chunks and len(current) < MIN_CHUNK:
            # 文档结尾的小尾巴不单独成块，并入上一个 chunk
            sec, prev = chunks[-1]
            chunks[-1] = (sec, prev + "\n" + current)
        else:
            chunks.append((section, current))
    return chunks


def build_index(docs):
    """文档 → chunk 列表。每个 chunk 开头注入【文档｜章节】元数据：
    既让 embedding 带上章节语义（检索更准），也让 LLM 拿到来源上下文（回答可溯源）——
    生产 RAG 的标准手法，成本只是一行字符串拼接"""
    chunks = []
    for fname, text in docs:
        for i, (section, piece) in enumerate(chunk_text(text)):
            chunks.append({
                "source": fname,
                "chunk_id": i,
                "text": f"【{fname}｜{section}】\n{piece}",
            })
    print(f"[索引] {len(docs)} 份文档 → {len(chunks)} 个 chunk"
          f"（目标 {CHUNK_SIZE} 字符/chunk，重叠 {int(OVERLAP_RATIO*100)}%）")
    return chunks


# ---------------------------------------------------------------------------
# 离线索引第二步：embedding（双通道，API 优先，本地兜底）
# ---------------------------------------------------------------------------
_api_embed_ok = None   # None=未探测；True/False=探测结果，只探测一次
_local_model = None    # 本地模型懒加载（加载要几秒，不用到就不加载）


def embed_texts(texts):
    """把一批文本变成向量矩阵，shape = (n_texts, dim)"""
    global _api_embed_ok, _local_model

    if _api_embed_ok is None:
        # 首次调用时探测一次：DeepSeek 是否提供兼容的 embedding 接口
        try:
            client.embeddings.create(model=API_EMBED_MODEL, input=["探测"])
            _api_embed_ok = True
            print(f"[embedding] 使用 API 接口（{API_EMBED_MODEL}）")
        except Exception as e:
            _api_embed_ok = False
            print(f"[embedding] API 接口不可用（{type(e).__name__}），"
                  f"退回本地模型 {LOCAL_EMBED_MODEL}")
            print("[embedding] 首次运行需下载模型，请稍候；"
                  "网络慢可先 set HF_ENDPOINT=https://hf-mirror.com")

    if _api_embed_ok:
        resp = client.embeddings.create(model=API_EMBED_MODEL, input=texts)
        return np.array([d.embedding for d in resp.data], dtype=np.float32)

    if _local_model is None:
        # 模型已在本地缓存 → 开离线模式，切断一切 Hub 网络探测。
        # 必须在 import sentence_transformers 之前设：HF_HUB_OFFLINE 在库加载时读取，
        # 事后改环境变量不生效。不开离线模式时，即使模型已缓存，加载器仍会尝试
        # 联网检查更新，网络不通时重试 5 轮后崩溃（实测踩坑）。
        cache_dir = os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface", "hub",
            "models--" + LOCAL_EMBED_MODEL.replace("/", "--"),
        )
        if os.path.isdir(cache_dir):
            os.environ["HF_HUB_OFFLINE"] = "1"
            print("[embedding] 检测到模型已在本地缓存，启用离线模式（不联网）")
        from sentence_transformers import SentenceTransformer
        _local_model = SentenceTransformer(LOCAL_EMBED_MODEL)
    return _local_model.encode(texts, convert_to_numpy=True)


# ---------------------------------------------------------------------------
# 在线检索：numpy 手算余弦相似度（教学实现，生产环境这步是向量库干的）
# 余弦相似度 = 点积 / (模长乘积)；先各自归一化，点积就是余弦
# ---------------------------------------------------------------------------
def cosine_topk(query_vec, doc_vecs, k):
    """返回 [(chunk 下标, 相似度分数), ...]，按分数从高到低取前 k 个"""
    q = query_vec / np.linalg.norm(query_vec)
    d = doc_vecs / np.linalg.norm(doc_vecs, axis=1, keepdims=True)
    scores = d @ q                       # 归一化后的点积 = 余弦相似度
    top = np.argsort(scores)[::-1][:k]   # 降序排序取前 k
    return [(int(i), float(scores[i])) for i in top]


# ---------------------------------------------------------------------------
# 生成：把检索结果拼进 prompt，"基于以下资料回答"模式
# 关键约束：资料里没有就明说不知道 —— 把幻觉的出口堵死
# ---------------------------------------------------------------------------
def answer_with_rag(question, chunks, doc_vecs):
    # 1. 问题也走同一个 embedding 通道（离线和在线必须用同一模型，否则向量不在同一语义空间）
    query_vec = embed_texts([question])[0]

    # 2. 相似度检索 top-k，并打印 —— 可观测性：答案对不对先看检索对不对
    topk = cosine_topk(query_vec, doc_vecs, TOP_K)
    print(f"\n[检索] top-{TOP_K} 命中：")
    context_parts = []
    for rank, (idx, score) in enumerate(topk, 1):
        c = chunks[idx]
        print(f"  #{rank} 相似度 {score:.3f}｜{c['source']} chunk{c['chunk_id']}")
        print(f"      {c['text'][:60].replace(chr(10), ' ')}...")
        context_parts.append(f"【资料{rank}｜来自 {c['source']}】\n{c['text']}")

    # 3. 拼 prompt：资料 + 强约束
    context = "\n\n".join(context_parts)
    prompt = (
        "基于以下资料回答问题。要求：\n"
        "1. 只使用资料中的信息，资料里没有的就明确说\"资料中没有相关内容\"，不要编造；\n"
        "2. 回答简洁，分点列出；\n"
        "3. 注明答案依据了哪份资料。\n\n"
        f"{context}\n\n"
        f"问题：{question}"
    )

    # 4. 生成（T=0：RAG 是事实性任务，不需要发散）
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content


def main():
    # ===== 离线索引（整个 RAG 的一半，在提问前就做完）=====
    print("=" * 60)
    print("离线索引阶段")
    print("=" * 60)
    chunks = build_index(load_documents(DOCS_DIR))
    doc_vecs = embed_texts([c["text"] for c in chunks])
    print(f"[索引] embedding 完成，向量矩阵 shape = {doc_vecs.shape}")

    # ===== 在线检索 + 生成 =====
    # 三个问题各命中一份语料：W1 笔记 / W2 OS 笔记 / W2 Agent 笔记
    questions = [
        "我 W1 学了什么？",
        "死锁的四个必要条件是什么？怎么破坏？",
        "Function Calling 的六步闭环是什么？",
    ]
    for question in questions:
        print("\n" + "=" * 60)
        print(f"提问：{question}")
        print("=" * 60)
        answer = answer_with_rag(question, chunks, doc_vecs)
        print(f"\n回答：\n{answer}")


if __name__ == "__main__":
    main()
