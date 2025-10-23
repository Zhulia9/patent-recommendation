# coding: utf-8
import os
import time
import json
import random
import re
import requests
import pandas as pd
from tqdm import tqdm

# ====================== 可配置参数 ======================
INPUT_PATH   = r"D:/xianxing/xianxingp.xlsx"                 # 你的输入文件
OUTPUT_PATH  = r"D:/xianxing/xianxingp_extracted.xlsx"       # 输出文件
SHEET_NAME   = 0

PATENT_ID_COL = "patent_id"
CONTENT_COL   = "content"

# DeepSeek API
API_URL  = "https://api.deepseek.com/chat/completions"
MODEL    = "deepseek-chat"
API_KEY  = "sk-2afbce9c3a014956a2d1eb864f426e65"

# 速率与健壮性
REQ_TIMEOUT   = 60
MAX_RETRY     = 3
SLEEP_BETWEEN = 0.6
SAVE_EVERY    = 100
START_INDEX   = 0

# 只跑前三条（想全量跑，把 END_INDEX=None）
END_INDEX = None

# 限制每条传给大模型的最大字符
MAX_CONTENT_CHARS = 3500

# ====================== 提示词（中文） ======================
SYSTEM_PROMPT = "你是专利要素抽取助手。只返回JSON，禁止任何多余文字。"

USER_PROMPT_TEMPLATE = """从“专利文本”中抽取四类要素（若无则空数组）并判定1~3个供给方案类型。

抽取规则（必须严格遵守）：
- 仅抽取“短语/名词短语”，每个不超过15个中文字符；
- 不要完整句子，不要带主谓结构、连词（如“将/通过/使得/从而/以及/可以/用于”等）；
- 同类最多返回6个，去重、去空；
- 严格按JSON输出，禁止输出```或其他说明。

要素定义：
1) 材料要素：物质基础实体（如正负极活性材料、导电剂、电解液、隔膜等）。
2) 方法要素：流程/工艺手段（如制备、组装、热处理、包覆、烧结等）。
3) 产品要素：功能载体（如BMS系统、电芯模组、电池包架构等）。
4) 应用要素：应用场景/部署环境（如电动汽车、便携设备、储能系统等）。

供给方案类型（S1~S15，返回1~3个）：
S1 新材料复合与改性；S2 功能材料替代与绿色原料设计；S3 过程简化与模块重构；
S4 智能控制与自动调节算法；S5 多场景耦合工艺优化；S6 精密参数调控与性能提升；
S7 节能降耗与效能管理技术；S8 功能集成与结构融合设计；S9 轻量化与柔性结构创新；
S10 故障诊断与安全控制方案；S11 跨场景适配与环境适应机制；S12 通用平台与标准化接口设计；
S13 应用迁移与多领域扩展；S14 服务功能增强与人机协同设计；S15 生命周期闭环管理与回收设计。

输出JSON（只允许运行以下结构）：
{{
  "materials": ["..."],      # 短语数组，可为空 []
  "methods": ["..."],        # 短语数组，可为空 []
  "products": ["..."],       # 短语数组，可为空 []
  "applications": ["..."],   # 短语数组，可为空 []
  "supply_types": ["Sx","Sy"]# 从S1~S15选1~3个，必须非空
}}

专利文本：
{content}
"""

# ====================== 兜底关键词 -> 方案类型 ======================
FALLBACK_RULES = [
    (r"(掺杂|复合|包覆|涂层|改性|合金)", ["S1"]),
    (r"(替代|环保|绿色|无毒|可再生|低成本)", ["S2"]),
    (r"(简化|去冗余|流程优化|模块化)", ["S3"]),
    (r"(传感|算法|控制|自适应|智能|反馈)", ["S4"]),
    (r"(多场|耦合|电磁|磁场|热场|力场)", ["S5"]),
    (r"(参数|温度|电压|精密|调控|设定)", ["S6"]),
    (r"(节能|降耗|能效|回收热|能量管理)", ["S7"]),
    (r"(集成|融合|一体化|多功能)", ["S8"]),
    (r"(轻量化|薄壁|空心|柔性|折叠)", ["S9"]),
    (r"(故障|安全|可靠|应急|诊断)", ["S10"]),
    (r"(适配|环境|高温|低温|高湿|恶劣)", ["S11"]),
    (r"(通用|标准|接口|平台|协议)", ["S12"]),
    (r"(迁移|跨领域|新场景|扩展)", ["S13"]),
    (r"(服务|人机|交互|远程|协同)", ["S14"]),
    (r"(回收|全生命周期|闭环|再生)", ["S15"]),
]

def fallback_supply_types(text):
    found = set()
    for patt, tags in FALLBACK_RULES:
        if re.search(patt, text, flags=re.I):
            found.update(tags)
        if len(found) >= 3:
            break
    return list(found)[:3] if found else ["S6"]

# ====================== 短语清洗/键名兼容 ======================
SPLIT_RE = re.compile(r"[、,，;；。/|\s]+")

def normalize_phrases(x, max_len=15, topk=6):
    """把字符串/列表清洗成短语数组：≤15字、最多6个、过滤句子/主谓结构。"""
    if isinstance(x, list):
        raw = x
    else:
        raw = SPLIT_RE.split(str(x or "").strip())

    keep, seen = [], set()
    for s in raw:
        s = (s or "").strip(" ，、;；。/|")
        if not s:
            continue
        # 过滤明显句子或主谓/连词
        if re.search(r"(将|并|通过|对.+进行|使得|从而|以便|达到|以及|能够|可以|用于|采用|包括)", s):
            continue
        if len(s) > max_len:
            continue
        if s in seen:
            continue
        seen.add(s)
        keep.append(s)
        if len(keep) >= topk:
            break
    return keep

def extract_first_json(text):
    if not text:
        return "{}"
    t = text.strip()
    # 去掉可能的代码围栏
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    if t.startswith("{") and t.endswith("}"):
        return t
    m = re.search(r"\{.*\}", t, flags=re.S)
    return m.group(0) if m else "{}"

def map_keys_cn_en(obj):
    """兼容中文/英文键：材料/方法/产品/应用 -> materials/methods/products/applications"""
    out = {}
    cn2en = {"材料":"materials","方法":"methods","产品":"products","应用":"applications"}
    # 先取英文
    for en in ["materials","methods","products","applications"]:
        out[en] = obj.get(en, [])
    # 若英文为空，再用中文兜底
    for cn, en in cn2en.items():
        if (not out[en]) and (cn in obj):
            out[en] = obj.get(cn, [])
    # 统一类型与清洗
    out["materials"]    = normalize_phrases(out.get("materials", []))
    out["methods"]      = normalize_phrases(out.get("methods", []))
    out["products"]     = normalize_phrases(out.get("products", []))
    out["applications"] = normalize_phrases(out.get("applications", []))
    return out

# ====================== API 调用与解析 ======================
def call_deepseek(content, retry=MAX_RETRY):
    """调用 DeepSeek 返回解析后的要素与方案类型"""
    if content and len(content) > MAX_CONTENT_CHARS:
        content = content[:MAX_CONTENT_CHARS]

    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": USER_PROMPT_TEMPLATE.format(content=content or "")},
    ]
    payload = {"model": MODEL, "messages": messages, "temperature": 0.0}

    for attempt in range(1, retry + 1):
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=REQ_TIMEOUT)
            if resp.status_code == 200:
                data = resp.json()
                raw = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                js = extract_first_json(raw)
                try:
                    obj = json.loads(js)
                except Exception:
                    js2 = extract_first_json(js)
                    obj = json.loads(js2) if js2 != "{}" else {}

                mapped = map_keys_cn_en(obj)

                allowed = {f"S{i}" for i in range(1,16)}
                styp = obj.get("supply_types", obj.get("专利供给方案类型", []))
                if isinstance(styp, str):
                    styp = SPLIT_RE.split(styp)
                styp = [s.strip() for s in (styp or []) if s and s.strip() in allowed]
                styp = list(dict.fromkeys(styp))[:3]
                if not styp:
                    styp = fallback_supply_types(content or "")

                return mapped["materials"], mapped["methods"], mapped["products"], mapped["applications"], styp
            else:
                time.sleep(0.8 * attempt)
        except Exception:
            time.sleep(0.8 * attempt)

    return [], [], [], [], fallback_supply_types(content or "")

# ====================== 主流程 ======================
def main():
    if API_KEY == "YOUR_DEEPSEEK_API_KEY":
        raise RuntimeError("请先设置环境变量 DEEPSEEK_API_KEY，或把 API_KEY 写入脚本。")

    df = pd.read_excel(INPUT_PATH, sheet_name=SHEET_NAME)
    if PATENT_ID_COL not in df.columns:
        raise KeyError(f"缺少列 {PATENT_ID_COL}")
    if CONTENT_COL not in df.columns:
        raise KeyError(f"缺少列 {CONTENT_COL}")

    out_cols = [PATENT_ID_COL, "材料", "方法", "产品", "应用", "专利供给方案类型"]
    results  = []

    rows = df.to_dict("records")
    total = len(rows) if END_INDEX is None else min(END_INDEX, len(rows))
    pbar = tqdm(total=total - START_INDEX, desc="抽取中")

    for i, row in enumerate(rows):
        if END_INDEX is not None and i >= END_INDEX:
            break
        if i < START_INDEX:
            continue

        pid = row.get(PATENT_ID_COL)
        content = str(row.get(CONTENT_COL) or "").strip()

        mats, meth, prod, apps, styp = call_deepseek(content)

        rec = {
            PATENT_ID_COL: pid,
            "材料": "；".join(mats) if mats else 0,
            "方法": "；".join(meth) if meth else 0,
            "产品": "；".join(prod) if prod else 0,
            "应用": "；".join(apps) if apps else 0,
            "专利供给方案类型": "；".join(styp) if styp else "S6",
        }
        results.append(rec)

        # 终端打印
        print("\n===== 专利序号:", pid, "=====")
        print("材料:", rec["材料"])
        print("方法:", rec["方法"])
        print("产品:", rec["产品"])
        print("应用:", rec["应用"])
        print("专利供给方案类型:", rec["专利供给方案类型"])

        pbar.update(1)
        time.sleep(SLEEP_BETWEEN + random.random() * 0.2)

    pbar.close()
    pd.DataFrame(results, columns=out_cols).to_excel(OUTPUT_PATH, index=False)
    print(f"\n✅ 已完成，结果已保存：{OUTPUT_PATH}")

if __name__ == "__main__":
    main()
