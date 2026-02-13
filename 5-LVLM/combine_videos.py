import os
import json
import logging

# Try to import moviepy with proper error handling
try:
    from moviepy.editor import VideoFileClip, concatenate_videoclips
except ImportError as e:
    print(f"Error: MoviePy is not installed. Please install it using: pip install moviepy")
    print(f"Import error: {e}")
    exit(1)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration
collections = [
    # "0-fights-in-animal-kingdom",
    "7-daubechies-art-and-mathematics-lecture",
    "9-dspy-lecture",
    "11-primetime-emmy-awards",
    # "12-journey-through-china",
    "14-education-united-nations",
    # "16-ahp-superdecision",
]


# Output directory for combined videos
output_base_path = './lvlm_videos/'

# Create output directory if it doesn't exist
os.makedirs(output_base_path, exist_ok=True)

def get_video_info(video_path):
    """Get basic info about a video file"""
    try:
        with VideoFileClip(video_path) as clip:
            return {
                'duration': clip.duration,
                'fps': clip.fps,
                'size': clip.size
            }
    except Exception as e:
        logger.error(f"Error reading video {video_path}: {e}")
        return None

def process_collection(sub_category):
    """Process a single collection by combining all videos"""
    logger.info(f"Processing collection: {sub_category}")
    
    # 1. Get the list of video file names
    video_base_path = f'/inspire/hdd/global_user/zhujialing-p-zhujialing/exactness/{sub_category}/'
    
    if not os.path.exists(video_base_path):
        logger.error(f"Video directory does not exist: {video_base_path}")
        return False
    
    video_files = sorted(os.listdir(video_base_path))
    
    # Filter for common video file extensions
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']
    video_files = [f for f in video_files if any(f.lower().endswith(ext) for ext in video_extensions)]
    
    if not video_files:
        logger.warning(f"No video files found in {video_base_path}")
        return False
    
    video_paths = [os.path.join(video_base_path, f) for f in video_files]
    logger.info(f"Found {len(video_paths)} video files")
    
    # 2. Load and validate video clips
    clips = []
    failed_videos = []
    
    for i, video_path in enumerate(video_paths):
        logger.info(f"Loading video {i+1}/{len(video_paths)}: {os.path.basename(video_path)}")
        
        try:
            # Load video with improved audio buffer handling
            clip = VideoFileClip(video_path)
            
            # Basic validation
            if clip.duration is None or clip.duration <= 0:
                logger.warning(f"Invalid duration for {video_path}, skipping")
                clip.close()
                failed_videos.append(video_path)
                continue
            
            # Handle audio issues more robustly
            if clip.audio is not None:
                try:
                    # Test audio reading with smaller buffer to catch issues early
                    test_duration = min(0.5, clip.duration)
                    _ = clip.audio.subclip(0, test_duration)
                    
                    # Create a safer audio track by trimming to exact video duration
                    safe_audio = clip.audio.subclip(0, clip.duration - 0.1)  # Trim 0.1s to avoid boundary issues
                    processed_clip = clip.set_audio(safe_audio)
                    
                except Exception as audio_error:
                    logger.warning(f"Audio buffer issue in {os.path.basename(video_path)}: {audio_error}")
                    logger.info("Using video without audio to avoid buffer errors")
                    processed_clip = clip.without_audio()
            else:
                # No audio, use as is
                processed_clip = clip
                
            clips.append(processed_clip)
            
        except Exception as e:
            logger.error(f"Failed to load {video_path}: {e}")
            failed_videos.append(video_path)
            continue
    
    if not clips:
        logger.error(f"No valid video clips found for collection {sub_category}")
        return False
    
    logger.info(f"Successfully loaded {len(clips)} clips, {len(failed_videos)} failed")
    
    # 3. Combine videos
    try:
        logger.info("Combining videos...")
        
        # Use method="compose" and handle audio carefully
        final_video = concatenate_videoclips(clips, method="compose")
        
        # 4. Save the combined video
        output_filename = f"{sub_category}_combined.mp4"
        output_path = os.path.join(output_base_path, output_filename)
        
        logger.info(f"Saving combined video to: {output_path}")
        
        # Use more robust encoding settings to handle audio buffer issues
        final_video.write_videofile(
            output_path,
            codec='libx264',
            audio_codec='aac',
            temp_audiofile='temp-audio.m4a',
            remove_temp=True,
            verbose=False,
            logger=None,  # Suppress moviepy's verbose output
            # Improved parameters to handle audio buffer issues
            audio_bufsize=8000,  # Larger buffer size
            audio_nbytes=2,      # Smaller audio byte chunks
            fps=24,              # Fixed fps to avoid timing issues
            bitrate="2000k"      # Fixed bitrate for consistency
        )
        
        # 5. Clean up
        final_video.close()
        for clip in clips:
            clip.close()
            
        # 6. Log summary
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
            logger.info(f"Successfully created {output_filename} ({file_size:.1f} MB)")
            
            # Log failed videos if any
            if failed_videos:
                logger.warning(f"Failed to include {len(failed_videos)} videos:")
                for failed in failed_videos:
                    logger.warning(f"  - {os.path.basename(failed)}")
            
            return True
        else:
            logger.error(f"Failed to create output file: {output_path}")
            return False
            
    except Exception as e:
        logger.error(f"Error combining videos for {sub_category}: {e}")
        
        # Clean up clips in case of error
        try:
            for clip in clips:
                clip.close()
        except:
            pass
            
        return False

def main():
    """Main function to process all collections"""
    logger.info("Starting video combination process")
    
    successful = []
    failed = []
    
    for sub_category in collections:
        try:
            if process_collection(sub_category):
                successful.append(sub_category)
            else:
                failed.append(sub_category)
        except Exception as e:
            logger.error(f"Unexpected error processing {sub_category}: {e}")
            failed.append(sub_category)
    
    # Final summary
    logger.info("=" * 50)
    logger.info("PROCESSING COMPLETE")
    logger.info(f"Successful: {len(successful)} collections")
    for success in successful:
        logger.info(f"  ✓ {success}")
    
    if failed:
        logger.info(f"Failed: {len(failed)} collections")
        for fail in failed:
            logger.info(f"  ✗ {fail}")
    
    logger.info(f"Combined videos saved to: {output_base_path}")

if __name__ == "__main__":
    main()