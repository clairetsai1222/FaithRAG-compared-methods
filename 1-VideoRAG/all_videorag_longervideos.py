import os
import json
import logging
import warnings
import multiprocessing
import sys

warnings.filterwarnings("ignore")
logging.getLogger("httpx").setLevel(logging.WARNING)

from videorag._llm import *
from videorag.videorag import VideoRAG, QueryParam

# List of collections to process
collections = [
    "0-fights-in-animal-kingdom",
    "1-nature-scenes",
    "2-climate-week-at-columbia-engineering",
    "3-black-myth-wukong",
    "4-rag-lecture",
    "5-ai-agent-lecture",
    "6-daubechies-wavelet-lecture",
    "7-daubechies-art-and-mathematics-lecture",
    "8-tech-ceo-lecture",
    "9-dspy-lecture",
    "10-trading-for-beginners",
    "11-primetime-emmy-awards",
    "12-journey-through-china",
    "13-fia-awards",
    "14-education-united-nations",
    "15-game-awards",
    "16-ahp-superdecision",
    "17-decision-making-science",
    "18-elon-musk",
    "19-jeff-bezos",
    "20-12-days-of-openai",
    "21-autogen"
]

def process_collection(sub_category):
    """Process a single collection: insert videos and query them."""
    print(f"\nStarting processing for collection: {sub_category}")
    
    # Set up paths and VideoRAG instance
    video_base_path = f'/inspire/hdd/global_user/zhujialing-p-zhujialing/longervideos/{sub_category}/videos/'
    video_files = sorted(os.listdir(video_base_path))
    video_paths = [os.path.join(video_base_path, f) for f in video_files]
    
    # Insertion phase
    videorag = VideoRAG(llm=longervideos_llm_config, working_dir=f"./longervideos/videorag-workdir/{sub_category}")
    videorag.insert_video(video_path_list=video_paths)
    print(f"Video insertion completed for {sub_category}")
    
    # Inference phase
    videorag = VideoRAG(llm=longervideos_llm_config, working_dir=f"./longervideos/videorag-workdir/{sub_category}")
    videorag.load_caption_model(debug=False)
    
    answer_folder = f'./longervideos/videorag-answers/{sub_category}'
    os.makedirs(answer_folder, exist_ok=True)
    
    # Load queries
    with open(f'/inspire/hdd/global_user/zhujialing-p-zhujialing/longervideos/dataset.json', 'r') as f:
        longervideos = json.load(f)
    
    collection_id = sub_category.split('-')[0]
    querys = longervideos[collection_id][0]['questions']
    
    # Process each query
    for i in range(len(querys)):
        query_id = querys[i]['id']
        query = querys[i]['question']
        param = QueryParam(mode="videorag")
        param.wo_reference = True
        print(f"Processing query {query_id} for {sub_category}: {query}")
        
        response = videorag.query(query=query, param=param)
        print(response)
        with open(os.path.join(answer_folder, f'answer_{query_id}.md'), 'w') as f:
            f.write(response)
    print(f"Completed processing for collection: {sub_category}")

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    
    # Process each collection sequentially
    for sub_category in collections:
        process_collection(sub_category)