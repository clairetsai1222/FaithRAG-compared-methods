import os
import json
from tqdm import tqdm
import torch
from modelscope import AutoModelForCausalLM, AutoProcessor

# 1. Access large language models
model_name = f"/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/VideoLLaMA3-7B"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    trust_remote_code=True,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    local_files_only=True
)
processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True, local_files_only=True)

print("-----------------videollama3 loaded------------------")
collections = [
    # "0-fights-in-animal-kingdom",
    "7-daubechies-art-and-mathematics-lecture",
    "9-dspy-lecture",
    "11-primetime-emmy-awards",
    # "12-journey-through-china",
    "14-education-united-nations",
    # "16-ahp-superdecision",
]

for sub_category in collections:
    # 2. Get the list of video file names
    video_base_path = './lvlm_videos'
    video_file = f"{sub_category}_combined.mp4"
    video_path = os.path.join(video_base_path, video_file)

    # 3. get query in dataset.json file and build the conversation
    conversation = [
        {"role": "system", "content": "You are very good at video understanding."},
    ]
    
    # Add video to conversation
    video_message = {"type": "video", "video": {"video_path": video_path, "fps": 1, "max_frames": 128}}
    with open(f'/inspire/hdd/global_user/zhujialing-p-zhujialing/exactness/dataset.json', 'r') as f:
        longervideos = json.load(f)
    
    answer_folder = f'./longervideos/videollama3-answers/{sub_category}'
    os.makedirs(answer_folder, exist_ok=True)
    
    collection_id = sub_category.split('-')[0]
    querys = longervideos[collection_id][0]['questions']

    for i in tqdm(range(len(querys)), desc="Processing"):
        query_id = querys[i]['id']
        query = querys[i]['question']
        
        # Check if answer file already exists
        answer_file_path = os.path.join(answer_folder, f'answer_{query_id}.md')
        if os.path.exists(answer_file_path):
            print(f"Skipping query {query_id}: answer file already exists")
            continue
        
        print("Query: ", query)
        message = [video_message, {"type": "text", "text": query}]
        user_msg = {"role": "user", "content": message}
        conversation.append(user_msg)

        inputs = processor(conversation=conversation, return_tensors="pt")
        inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
        output_ids = model.generate(**inputs, max_new_tokens=128)
        response = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        print("Response:", response)

        # Remove the user query from conversation for next iteration
        conversation.pop()
        with open(answer_file_path, 'w') as f:
            f.write(response)