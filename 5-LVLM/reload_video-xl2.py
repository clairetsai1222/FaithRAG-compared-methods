import os
import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

# === Your original configuration ===
model_path = '/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/video-xl2'
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
local_siglip_path = "/inspire/hdd/project/robot-hardware/zhujialing-p-zhujialing/models/siglip-so400m-patch14-384"

# === Set offline mode ===
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

# ✅ FIX: Modify config BEFORE loading the model
print("🔧 Loading and modifying config...")
config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

# Replace vision tower path in config before model loading
if hasattr(config, 'vision_tower'):
    print(f"[CONFIG] Replacing vision_tower: {config.vision_tower} -> {local_siglip_path}")
    config.vision_tower = local_siglip_path

# Check for nested config structures
if hasattr(config, 'model_config') and hasattr(config.model_config, 'vision_tower'):
    print(f"[CONFIG] Replacing model_config.vision_tower: {config.model_config.vision_tower} -> {local_siglip_path}")
    config.model_config.vision_tower = local_siglip_path

# Check all attributes for any siglip references
for attr_name in dir(config):
    if not attr_name.startswith('_'):
        try:
            attr_value = getattr(config, attr_name)
            if isinstance(attr_value, str) and 'siglip' in attr_value.lower():
                print(f"[CONFIG] Replacing {attr_name}: {attr_value} -> {local_siglip_path}")
                setattr(config, attr_name, local_siglip_path)
        except Exception:
            continue

print("✅ Config modification complete")

# === Load tokenizer ===
print("📝 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_path, 
    trust_remote_code=True,
    local_files_only=True  # Force local loading
)

# === Load model with modified config ===
print("🤖 Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    config=config,  # Use the modified config
    trust_remote_code=True,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
    local_files_only=True,  # Force local loading
).to(device)

# ✅ Additional safety check: Replace any remaining siglip paths
def replace_siglip_paths_recursive(obj, new_path, visited=None):
    if visited is None:
        visited = set()
    
    # Avoid infinite recursion
    if id(obj) in visited:
        return
    visited.add(id(obj))
    
    if hasattr(obj, '__dict__'):
        for attr_name, attr_value in list(obj.__dict__.items()):
            try:
                if isinstance(attr_value, str) and 'siglip' in attr_value.lower():
                    print(f"[RECURSIVE] Replacing {type(obj).__name__}.{attr_name}: {attr_value} -> {new_path}")
                    setattr(obj, attr_name, new_path)
                elif hasattr(attr_value, '__dict__') and not isinstance(attr_value, (str, int, float, bool, list, dict, tuple)):
                    replace_siglip_paths_recursive(attr_value, new_path, visited)
            except Exception:
                continue

print("🔍 Performing recursive siglip path replacement...")
replace_siglip_paths_recursive(model, local_siglip_path)

# ✅ Manual vision tower loading verification
print("👁️ Checking vision tower...")
if hasattr(model, 'get_vision_tower'):
    try:
        vision_tower = model.get_vision_tower()
        if vision_tower is not None:
            # --- 修改开始 ---
            if not vision_tower.is_loaded: # 假设模型有 is_loaded 属性来判断是否已加载
                print("⏳ Loading vision tower from local path...")
                vision_tower.load_model() # 加载视觉塔模型权重
                print("✅ Vision tower loaded successfully!")
            
            # 关键修改：在 load_model() 之后，强制将整个 vision_tower 模型移动到 device
            # 这确保了所有子模块和参数都在正确的设备上
            print(f"🚚 Moving vision tower to {device}...")
            vision_tower.to(device=device, dtype=torch.float16) # 显式指定 dtype 以匹配主模型
            print(f"✅ Vision tower moved to {device}")
        else:
            print("⚠️ Vision tower is None - this might be normal for some model configurations")
    except Exception as e:
        print(f"⚠️ Vision tower loading encountered an issue: {e}")
        print("Continuing anyway - the model might still work...")

model.eval()
print("🎉 Model initialization complete!")

# Configure generation parameters
gen_kwargs = {
    "do_sample": False, 
    "temperature": 0.01, 
    "top_p": 0.001, 
    "num_beams": 1, 
    "use_cache": True, 
    "max_new_tokens": 128
}

# Configure model settings
model.config.enable_chunk_prefill = True
prefill_config = {
    'chunk_prefill_mode': 'streaming',
    'chunk_size': 4,
    'step_size': 1,
    'offload': True,
    'chunk_size_for_vision_tower': 24,
}
model.config.prefill_config = prefill_config

# Video processing parameters
max_num_frames = 1300
sample_fps = None  # uniform sampling
max_sample_fps = None

print("-----------------Video-XL-2 loaded------------------")

def check_answer_exists(answer_file_path):
    """
    Check if answer file exists and is not empty
    
    Args:
        answer_file_path (str): Path to the answer file
    
    Returns:
        bool: True if file exists and has content, False otherwise
    """
    if not os.path.exists(answer_file_path):
        return False
    
    try:
        with open(answer_file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            return len(content) > 0
    except Exception as e:
        print(f"⚠️ Error reading {answer_file_path}: {e}")
        return False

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
    # Reset peak memory stats for each collection
    torch.cuda.reset_peak_memory_stats()
    
    # Get the list of video file names
    video_base_path = './lvlm_videos'
    video_file = f"{sub_category}_combined.mp4"
    video_path = os.path.join(video_base_path, video_file)
    
    # Check if video file exists
    if not os.path.exists(video_path):
        print(f"⚠️ Video file not found: {video_path}")
        continue
    
    # Get query in dataset.json file
    dataset_path = '/inspire/hdd/global_user/zhujialing-p-zhujialing/exactness/dataset.json'
    if not os.path.exists(dataset_path):
        print(f"⚠️ Dataset file not found: {dataset_path}")
        continue
        
    with open(dataset_path, 'r') as f:
        longervideos = json.load(f)
    
    answer_folder = f'./longervideos/video-xl2-answers/{sub_category}'
    os.makedirs(answer_folder, exist_ok=True)
    
    collection_id = sub_category.split('-')[0]
    
    if collection_id not in longervideos:
        print(f"⚠️ Collection ID {collection_id} not found in dataset")
        continue
        
    querys = longervideos[collection_id][0]['questions']

    # Count total and skipped queries for progress tracking
    total_queries = len(querys)
    skipped_count = 0
    processed_count = 0

    for i in tqdm(range(len(querys)), desc=f"Processing {sub_category}"):
        query_id = querys[i]['id']
        query = querys[i]['question']
        
        # Check if answer already exists
        answer_file = os.path.join(answer_folder, f'answer_{query_id}.md')
        
        if check_answer_exists(answer_file):
            print(f"⏭️ Skipping query {query_id}: Answer already exists")
            skipped_count += 1
            continue
        
        print(f"🔄 Processing query {query_id}: {query}")
        
        try:
            # Use Video-XL-2 chat method with inference mode
            with torch.inference_mode():
                response = model.chat(
                    video_path, 
                    tokenizer, 
                    query, 
                    chat_history=None, 
                    return_history=False,
                    max_num_frames=max_num_frames, 
                    sample_fps=sample_fps, 
                    max_sample_fps=max_sample_fps, 
                    generation_config=gen_kwargs
                )
            
            print(f"Response: {response}")
            
            # Save the response
            with open(answer_file, 'w', encoding='utf-8') as f:
                f.write(response)
            print(f"✅ Saved to {answer_file}")
            processed_count += 1
            
        except Exception as e:
            print(f"❌ Error processing query {query_id}: {e}")
            # Save error info
            error_file = os.path.join(answer_folder, f'error_{query_id}.txt')
            with open(error_file, 'w', encoding='utf-8') as f:
                f.write(f"Error: {str(e)}\nQuery: {query}")
            continue
    
    # Print summary for this collection
    print(f"\n📊 Summary for {sub_category}:")
    print(f"   Total queries: {total_queries}")
    print(f"   Skipped (already exists): {skipped_count}")
    print(f"   Newly processed: {processed_count}")
    
    # Print memory usage for this collection
    peak_memory_allocated = torch.cuda.max_memory_allocated()
    print(f"   Peak Memory: {peak_memory_allocated / (1024**3):.2f} GB\n")

print("All collections processed successfully!")