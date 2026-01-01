"""
Quick script to run ADAS system with YouTube video
Usage: python run_youtube.py <youtube_url> [options]
"""

import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from download_youtube_video import download_youtube_video
from main import ADASSystem, OUTPUT_PATH


def main():
    """
    Quick launcher for YouTube videos
    """
    if len(sys.argv) < 2:
        print("Usage: python run_youtube.py <youtube_url> [options]")
        print("\nOptions:")
        print("  --save              Save output video")
        print("  --duration <mins>   Duration in minutes (default: 10)")
        print("  --speed <x>         Playback speed (default: 2.0 = 2x)")
        print("\nExample:")
        print("  python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI")
        print("  python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI --save")
        print("  python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI --duration 10 --speed 2.0")
        sys.exit(1)
    
    youtube_url = sys.argv[1]
    save_output = "--save" in sys.argv
    
    # Parse options
    duration_minutes = 10  # Default: first 10 minutes
    speed = 2.0  # Default: 2x speed
    
    if "--duration" in sys.argv:
        idx = sys.argv.index("--duration")
        if idx + 1 < len(sys.argv):
            try:
                duration_minutes = float(sys.argv[idx + 1])
            except ValueError:
                print("Error: --duration must be a number")
                sys.exit(1)
    
    if "--speed" in sys.argv:
        idx = sys.argv.index("--speed")
        if idx + 1 < len(sys.argv):
            try:
                speed = float(sys.argv[idx + 1])
            except ValueError:
                print("Error: --speed must be a number")
                sys.exit(1)
    
    duration_seconds = int(duration_minutes * 60)
    
    print("=" * 60)
    print("ADAS System - YouTube Video Processor")
    print("=" * 60)
    print(f"URL: {youtube_url}")
    print(f"Duration: First {duration_minutes} minutes")
    print(f"Speed: {speed}x")
    print()
    
    # Download and process video
    print("Step 1: Downloading and processing video...")
    video_path = download_youtube_video(youtube_url, output_dir="data",
                                       duration=duration_seconds,
                                       speed=speed)
    
    if video_path is None:
        print("Failed to download video. Exiting.")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("Step 2: Processing video with ADAS system...")
    print("=" * 60)
    print()
    
    # Initialize and run ADAS system
    adas = ADASSystem(video_path=video_path, output_path=OUTPUT_PATH)
    adas.process_video(display=True, save_output=save_output)
    
    print("\n" + "=" * 60)
    print("Processing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

