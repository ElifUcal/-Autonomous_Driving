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
        print("  --start <mm:ss|sec> Start time (default: 0)")
        print("  --duration <mins>   Duration in minutes (default: 10)")
        print("  --speed <x>         Playback speed (default: 2.0 = 2x)")
        print("  --quality <fmt>     yt-dlp format string (default: best[height<=720])")
        print("  --config <preset>   Config preset: balanced|accuracy_high|speed_high (default: balanced)")
        print("\nExample:")
        print("  python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI")
        print("  python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI --save --config balanced")
        print("  python run_youtube.py https://www.youtube.com/watch?v=7HaJArMDKgI --duration 10 --speed 2.0")
        print("  python run_youtube.py https://www.youtube.com/watch?v=C911U_Fo-QU --start 17:00 --duration 7 --speed 2.0")
        sys.exit(1)
    
    youtube_url = sys.argv[1]
    save_output = "--save" in sys.argv
    
    # Parse options
    duration_minutes = 10  # Default: first 10 minutes
    speed = 2.0  # Default: 2x speed
    # Default quality: cap to 720p to avoid multi-GB downloads for 4K HLS videos
    quality = "best[height<=720]"
    start_time_seconds = 0
    config_preset = "balanced"  # Default config

    def _parse_start_time(value: str) -> int:
        """
        Accepts:
        - seconds: "1020"
        - mm:ss: "17:00"
        - hh:mm:ss: "01:02:03"
        """
        v = value.strip()
        if ":" not in v:
            return int(float(v))
        parts = v.split(":")
        parts = [int(p) for p in parts]
        if len(parts) == 2:
            mm, ss = parts
            return mm * 60 + ss
        if len(parts) == 3:
            hh, mm, ss = parts
            return hh * 3600 + mm * 60 + ss
        raise ValueError("Invalid start time format")

    if "--start" in sys.argv:
        idx = sys.argv.index("--start")
        if idx + 1 < len(sys.argv):
            try:
                start_time_seconds = _parse_start_time(sys.argv[idx + 1])
            except Exception:
                print("Error: --start must be seconds (e.g. 1020) or mm:ss (e.g. 17:00) or hh:mm:ss")
                sys.exit(1)
    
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

    if "--quality" in sys.argv:
        idx = sys.argv.index("--quality")
        if idx + 1 < len(sys.argv):
            quality = sys.argv[idx + 1]
    
    if "--config" in sys.argv:
        idx = sys.argv.index("--config")
        if idx + 1 < len(sys.argv):
            config_preset = sys.argv[idx + 1]
    
    duration_seconds = int(duration_minutes * 60)
    
    print("=" * 60)
    print("ADAS System - YouTube Video Processor")
    print("=" * 60)
    print(f"URL: {youtube_url}")
    print(f"Start: {start_time_seconds}s")
    print(f"Duration: First {duration_minutes} minutes")
    print(f"Speed: {speed}x")
    print(f"Quality: {quality}")
    print(f"Config: {config_preset}")
    print()
    
    # Download and process video
    print("Step 1: Downloading and processing video...")
    video_path = download_youtube_video(youtube_url, output_dir="data",
                                       quality=quality,
                                       start_time=start_time_seconds,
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
    adas = ADASSystem(video_path=video_path, output_path=OUTPUT_PATH, config_preset=config_preset)
    adas.process_video(display=True, save_output=save_output)
    
    print("\n" + "=" * 60)
    print("Processing complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

