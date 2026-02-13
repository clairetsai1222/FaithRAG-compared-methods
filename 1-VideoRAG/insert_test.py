import os
import logging
import warnings
import multiprocessing

warnings.filterwarnings("ignore")
logging.getLogger("httpx").setLevel(logging.WARNING)

from videorag._llm import longervideos_llm_config
from videorag import VideoRAG, QueryParam


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')

    # Please enter your video file path in this list; there is no limit on the length.
    # Here is an example; you can use your own videos instead.
    video_paths = [
        './quick_start/video_clips/test_clip2.mkv',
        './quick_start/video_clips/test_clip3.mp4',
    ]
    videorag = VideoRAG(llm=longervideos_llm_config, working_dir=f"./quick_start/videorag-workdir")
    videorag.insert_video(video_path_list=video_paths)