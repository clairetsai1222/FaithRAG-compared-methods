# [<title="使用Tokenizer对长文本进行基础分块">]
from modelscope import AutoTokenizer
# 假设已经加载了 tokenizer
# tokenizer = AutoTokenizer.from_pretrained(model_name)

def chunk_text_by_tokens(text, tokenizer, max_length, stride=0):
    """
    使用 tokenizer 将文本按 token 数量进行分块。

    Args:
        text (str): 待分块的长文本。
        tokenizer: 已加载的 tokenizer 实例。
        max_length (int): 每个块的最大 token 数。
        stride (int): 块之间的重叠 token 数（可选，用于某些需要上下文的任务）。

    Returns:
        list[str]: 分割后的文本块列表。
    """
    # 编码整个文本
    encoding = tokenizer(text, return_offsets_mapping=True)
    input_ids = encoding['input_ids']
    offset_mapping = encoding['offset_mapping']

    chunks = []
    start_idx = 0
    total_length = len(input_ids)

    while start_idx < total_length:
        # 计算结束索引，确保不超过最大长度且不超出列表范围
        end_idx = min(start_idx + max_length, total_length)
        # 获取对应的原始文本片段
        # 注意：offset_mapping 提供了 token 在原始文本中的字符位置
        char_start = offset_mapping[start_idx][0]
        # 如果 end_idx 是最后一个 token，则取其结束位置；否则取前一个token的结束位置以避免截断单词（简单处理）
        # 更精确的处理可能需要检查 tokenizer 的特殊符号或使用更复杂的逻辑
        char_end = offset_mapping[end_idx - 1][1] if end_idx > 0 else 0

        chunk_text = text[char_start:char_end]
        chunks.append(chunk_text)

        # 移动起始索引
        start_idx = end_idx - stride if stride > 0 else end_idx
        # 避免无限循环，确保索引前进
        if start_idx >= end_idx and end_idx < total_length:
             start_idx = end_idx

    return chunks



# --- 示例使用 ---
# 假设 
# model_name = f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/Qwen3-8B"
# tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)
# model_max_length = 30000 
# text_chunks = chunk_text_by_tokens(prompt, tokenizer, max_length=model_max_length) 
# print(f"The original text is split into {len(text_chunks)} chunks.")

# for i, chunk in enumerate(text_chunks):
#     print(f"Chunk {i+1}:\n{chunk}\n---")

# --- 注意 ---
# 分块后，您需要决定如何处理这些 chunks。
# 1. 独立处理每个 chunk (如您所问)：可以循环调用 `vllm_complete_if_cache`，但这如前所述有局限性。
# 2. 寻找支持长文本的解决方案或模型。