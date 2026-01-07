"""
YouTube Video Downloader Script
Downloads YouTube videos for ADAS system processing
"""

import json
import os
import sys
import time
from pathlib import Path


def download_youtube_video(
    url,
    output_dir="data",
    quality="best",
    start_time=0,
    duration=None,
    speed=1.0,
):
    """
    Download YouTube video using yt-dlp and optionally process it
    
    Args:
        url: YouTube video URL
        output_dir: Directory to save video
        quality: Video quality ('best', 'worst', or specific format)
        start_time: Start time in seconds (for trimming, default: 0)
        duration: Duration in seconds (for trimming, None = full video)
        speed: Playback speed multiplier (1.0 = normal, 2.0 = 2x speed)
        
    Returns:
        Path to downloaded video file
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Simple cache: if we already produced the processed file for the same params, reuse it.
    # This prevents re-downloading multi-GB videos on every run.
    final_path = os.path.join(output_dir, "youtube_video.mp4")
    meta_path = os.path.join(output_dir, "youtube_video.meta.json")
    wanted_meta = {
        "url": url,
        "quality": quality,
        "start_time": int(start_time),
        "duration": None if duration is None else int(duration),
        "speed": float(speed),
    }
    if os.path.exists(final_path) and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if existing == wanted_meta:
                print(f"✓ Using cached processed video: {final_path}")
                return final_path
        except Exception:
            # Ignore cache read errors and continue normally
            pass
    
    # Check if yt-dlp is installed
    try:
        import yt_dlp
    except ImportError:
        print("Error: yt-dlp is not installed!")
        print("Please install it using: pip install yt-dlp")
        return None
    
    # Get list of files before download (with modification times)
    if os.path.exists(output_dir):
        existing_files = {f: os.path.getmtime(os.path.join(output_dir, f)) 
                         for f in os.listdir(output_dir) 
                         if os.path.isfile(os.path.join(output_dir, f))}
    else:
        existing_files = {}
    
    # Configure yt-dlp options (download full video once; we trim/speed via ffmpeg afterward).
    # NOTE: Many YouTube videos are HLS; the "best" format can be huge (multi-GB).
    ydl_opts = {
        'format': quality,
        'outtmpl': os.path.join(output_dir, '%(title)s.%(ext)s'),
        'noplaylist': True,
        'quiet': False,
        'no_warnings': False,
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # Get video info first
            print(f"Fetching video information from: {url}")
            info = ydl.extract_info(url, download=False)
            video_title = info.get('title', 'video')
            video_ext = info.get('ext', 'mp4')
            
            print(f"Downloading: {video_title}")
            print(f"Quality: {quality}")
            
            # Download video
            ydl.download([url])
            
            # Wait a moment for file system to sync
            time.sleep(1)
            
            # Find the newly downloaded file by comparing modification times
            video_extensions = ['.mp4', '.mkv', '.webm', '.m4v', '.ts']
            downloaded_file = None
            
            if os.path.exists(output_dir):
                current_files = {f: os.path.getmtime(os.path.join(output_dir, f))
                               for f in os.listdir(output_dir)
                               if os.path.isfile(os.path.join(output_dir, f))}
                
                # Find files that are new or recently modified
                new_or_modified = []
                for filename, mtime in current_files.items():
                    if filename in existing_files:
                        # File existed but was modified (re-downloaded)
                        if mtime > existing_files[filename] + 5:  # 5 second threshold
                            if any(filename.lower().endswith(ext) for ext in video_extensions):
                                new_or_modified.append((filename, mtime))
                    else:
                        # Brand new file
                        if any(filename.lower().endswith(ext) for ext in video_extensions):
                            new_or_modified.append((filename, mtime))
                
                if new_or_modified:
                    # Get the most recently modified/new file
                    newest_file = max(new_or_modified, key=lambda x: x[1])
                    downloaded_file = os.path.join(output_dir, newest_file[0])
                else:
                    # Fallback: find the newest video file in directory
                    all_video_files = [(f, os.path.getmtime(os.path.join(output_dir, f)))
                                     for f in os.listdir(output_dir)
                                     if any(f.lower().endswith(ext) for ext in video_extensions)
                                     and os.path.isfile(os.path.join(output_dir, f))]
                    
                    if all_video_files:
                        newest_file = max(all_video_files, key=lambda x: x[1])
                        downloaded_file = os.path.join(output_dir, newest_file[0])
            
            if downloaded_file:
                # Rename to temporary name if processing is needed
                temp_path = downloaded_file
                if speed != 1.0 or duration is not None:
                    # Keep original with different name
                    temp_path = os.path.join(output_dir, "youtube_video_temp.mp4")
                    _, ext = os.path.splitext(downloaded_file)
                    temp_path = os.path.join(output_dir, f"youtube_video_temp{ext}")
                    
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    os.rename(downloaded_file, temp_path)
                    downloaded_file = temp_path
                
                # Process video if needed (trim and/or speed up)
                if speed != 1.0 or duration is not None:
                    print("\nProcessing video (trim and/or speed adjustment)...")
                    # Add project root to path for imports
                    project_root = os.path.dirname(os.path.abspath(__file__))
                    if project_root not in sys.path:
                        sys.path.insert(0, project_root)
                    from utils.video_processor import process_video

                    success = process_video(
                        downloaded_file,
                        final_path,
                        start_time=start_time,
                        duration=duration,
                        speed=speed,
                    )
                    
                    if success:
                        # Remove temporary file
                        if os.path.exists(downloaded_file) and downloaded_file != final_path:
                            os.remove(downloaded_file)
                        downloaded_file = final_path
                    else:
                        print("Warning: Video processing failed, using original file")
                        # Rename temp to final
                        if downloaded_file != final_path:
                            if os.path.exists(final_path):
                                os.remove(final_path)
                            os.rename(downloaded_file, final_path)
                            downloaded_file = final_path
                else:
                    # Just rename to standard name
                    standard_path = os.path.join(output_dir, "youtube_video.mp4")
                    if downloaded_file != standard_path:
                        _, ext = os.path.splitext(downloaded_file)
                        standard_path = os.path.join(output_dir, f"youtube_video{ext}")
                        
                        if os.path.exists(standard_path):
                            os.remove(standard_path)
                        os.rename(downloaded_file, standard_path)
                        downloaded_file = standard_path
                
                # Write meta for caching
                if downloaded_file == final_path:
                    try:
                        with open(meta_path, "w", encoding="utf-8") as f:
                            json.dump(wanted_meta, f, ensure_ascii=False, indent=2)
                    except Exception:
                        pass

                print(f"\n✓ Video downloaded and processed successfully!")
                print(f"  Saved to: {downloaded_file}")
                return downloaded_file
            else:
                print("Warning: Could not find downloaded file")
                print(f"Files in {output_dir}: {os.listdir(output_dir) if os.path.exists(output_dir) else 'Directory does not exist'}")
                return None
                
    except Exception as e:
        print(f"Error downloading video: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Check your internet connection")
        print("2. Verify the YouTube URL is correct")
        print("3. Try updating yt-dlp: pip install --upgrade yt-dlp")
        return None


def main():
    """
    Main function for command-line usage
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Download YouTube video for ADAS system'
    )
    parser.add_argument(
        'url',
        type=str,
        help='YouTube video URL'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data',
        help='Output directory (default: data)'
    )
    parser.add_argument(
        '--quality',
        type=str,
        default='best',
        choices=['best', 'worst', '720p', '480p', '360p'],
        help='Video quality (default: best)'
    )
    parser.add_argument(
        '--start-time',
        type=int,
        default=0,
        help='Start time in seconds (default: 0)'
    )
    parser.add_argument(
        '--duration',
        type=int,
        default=None,
        help='Duration in seconds (default: full video)'
    )
    parser.add_argument(
        '--speed',
        type=float,
        default=1.0,
        help='Playback speed multiplier (1.0 = normal, 2.0 = 2x speed, default: 1.0)'
    )
    
    args = parser.parse_args()
    
    # Map quality options
    quality_map = {
        'best': 'best',
        'worst': 'worst',
        '720p': 'best[height<=720]',
        '480p': 'best[height<=480]',
        '360p': 'best[height<=360]'
    }
    
    quality = quality_map.get(args.quality, 'best')
    
    print("=" * 60)
    print("YouTube Video Downloader for ADAS System")
    print("=" * 60)
    print()
    
    video_path = download_youtube_video(args.url, args.output, quality,
                                       start_time=args.start_time,
                                       duration=args.duration,
                                       speed=args.speed)
    
    if video_path:
        print()
        print("=" * 60)
        print("Next steps:")
        print("=" * 60)
        print(f"Run ADAS system with: python main.py --video {video_path}")
        print("=" * 60)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()

