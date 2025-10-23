# coding: utf-8
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity

# ===================== 基础配置（按你的目录） =====================
BASE_DIR = r"D:/xianxing"
EXCEL_PATH = os.path.join(BASE_DIR, "xianxing.xlsx")
MODEL_PATH = r"D:/xianxing/bert-base-chinese"  # 关键：本地模型用正斜杠或双反斜杠

# 显性需求五类要素（用你给的）
DEMAND_TERMS = {
    "材料": ["废旧锂离子电池", "退役三元锂电材料"],
    "方法": ["正负极材料定向分离", "高值短流程转化", "湿法冶金", "三元回收"],
    "功效": ["处理能力", "正负极活性物分离率", "正负极活性物纯度", "再生石墨负极材料克容量恢复", "再生三元材料成本降低"],
    "产品": ["废旧锂电池正负极精准拆解装备备"],
    "应用": ["废旧三元锂离子电池回收"]
}

# 评分参数
THRESHOLD = 0.7   # 覆盖度阈值 θ
ALPHA = 0.5       # 综合得分权重 α
MAX_LEN = 512     # BERT 最大长度

# ===================== 加载模型 =====================
print("加载 BERT 模型中...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertModel.from_pretrained(MODEL_PATH).to(device)
model.eval()
hidden_size = model.config.hidden_size

# ===================== 编码函数 =====================
def get_text_embedding(text: str) -> np.ndarray:
    """对文本进行BERT编码，返回平均池化后的 [hidden_size] 向量；空文本返回全零向量。"""
    if not isinstance(text, str) or text.strip() == "":
        return np.zeros(hidden_size, dtype=np.float32)

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LEN
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        last_hidden = outputs.last_hidden_state  # [1, seq_len, hidden]
        emb = last_hidden.mean(dim=1).squeeze(0).detach().cpu().numpy().astype(np.float32)
    return emb

# ===================== ① 需求要素向量构建 =====================
print("构建需求要素向量...")
demand_vecs = {}
for key, terms in DEMAND_TERMS.items():
    term_vec_list = [get_text_embedding(t) for t in terms]
    # 防御：若该类恰好全是空，仍给出零向量
    if len(term_vec_list) == 0:
        demand_vecs[key] = np.zeros(hidden_size, dtype=np.float32)
    else:
        demand_vecs[key] = np.mean(term_vec_list, axis=0)

# ===================== ② 读取专利数据 =====================
if not os.path.exists(EXCEL_PATH):
    raise FileNotFoundError(f"找不到 Excel：{EXCEL_PATH}")

print("读取专利数据...")
df = pd.read_excel(EXCEL_PATH)

# 兼容列名：必须包含 patent_id 和 patent_content
expected_cols = {"patent_id", "patent_content"}
actual_cols = set(map(str, df.columns))
missing = expected_cols - actual_cols
if missing:
    raise KeyError(f"缺少必要列：{missing}；当前列名：{list(df.columns)}")

# 将内容转为字符串并填空
df["patent_content"] = df["patent_content"].astype(str).fillna("")

# ===================== ③ 编码专利文本 & ④ 计算评分 =====================
print("编码专利文本并计算匹配评分...")
results = []
keys_order = ["材料", "方法", "功效", "产品", "应用"]

for idx, row in tqdm(df.iterrows(), total=len(df), desc="处理专利"):
    pid = row["patent_id"]
    text = row["patent_content"]

    v_doc = get_text_embedding(text)
    sims = []
    cover_cnt = 0

    for key in keys_order:
        v_q = demand_vecs[key]
        # 防御：若需求向量全零，视为相似度0
        if np.allclose(v_q, 0) or np.allclose(v_doc, 0):
            sim = 0.0
        else:
            sim = float(cosine_similarity([v_q], [v_doc])[0][0])
        sims.append(sim)
        if sim > THRESHOLD:
            cover_cnt += 1

    accuracy = float(np.mean(sims))               # 内容准确度
    coverage = float(cover_cnt / 5.0)             # 要素覆盖度
    score = float(ALPHA * accuracy + (1 - ALPHA) * coverage)  # 综合得分

    results.append({
        "patent_id": pid,
        "Accuracy": accuracy,
        "Coverage": coverage,
        "Score": score,
        # 可选：五类要素的单项分，便于诊断
        "Sim_材料": sims[0],
        "Sim_方法": sims[1],
        "Sim_功效": sims[2],
        "Sim_产品": sims[3],
        "Sim_应用": sims[4],
    })

# ===================== ⑤ 输出结果（只输出评分，不做80%筛选） =====================
res_df = pd.DataFrame(results).sort_values("Score", ascending=False).reset_index(drop=True)
out_path = os.path.join(BASE_DIR, "patent_scores.xlsx")
res_df.to_excel(out_path, index=False)
print(f"\n评分完成，结果已保存：{out_path}")

# 终端快速查看 Top 10
print("\nTop 10 专利（按综合得分降序）：")
print(res_df.head(10)[["patent_id", "Accuracy", "Coverage", "Score"]])
