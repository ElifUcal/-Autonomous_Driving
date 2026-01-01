"""
Video processing utilities for cropping and speed adjustment
"""

import os
import subprocess
import sys


def check_ffmpeg():
    """
    Check if ffmpeg is installed
    
    Returns:
        bool: True if ffmpeg is available
    """
    try:
        subprocess.run(['ffmpeg', '-version'], 
                      capture_output=True, 
                      check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def process_video(input_path, output_path, start_time=0, duration=None, speed=1.0):
    """
    Process video: crop and adjust speed using ffmpeg
    
    Args:
        input_path: Path to input video file
        output_path: Path to output video file
        start_time: Start time in seconds (default: 0)
        duration: Duration in seconds (None = until end)
        speed: Playback speed multiplier (1.0 = normal, 2.0 = 2x speed)
        
    Returns:
        bool: True if successful, False otherwise
    """
    if not os.path.exists(input_path):
        print(f"Error: Input video not found: {input_path}")
        return False
    
    if not check_ffmpeg():
        print("Error: ffmpeg is not installed!")
        print("Please install ffmpeg:")
        print("  macOS: brew install ffmpeg")
        print("  Ubuntu/Debian: sudo apt install ffmpeg")
        print("  Windows: Download from https://ffmpeg.org/download.html")
        return False
    
    # Convert start_time to HH:MM:SS format
    start_hours = int(start_time // 3600)
    start_minutes = int((start_time % 3600) // 60)
    start_seconds = int(start_time % 60)
    start_str = f"{start_hours:02d}:{start_minutes:02d}:{start_seconds:02d}"
    
    # Build ffmpeg command
    cmd = ['ffmpeg', '-i', input_path, '-ss', start_str]
    
    # Add duration if specified
    if duration is not None:
        duration_hours = int(duration // 3600)
        duration_minutes = int((duration % 3600) // 60)
        duration_seconds = int(duration % 60)
        duration_str = f"{duration_hours:02d}:{duration_minutes:02d}:{duration_seconds:02d}"
        cmd.extend(['-t', duration_str])
    
    # Add speed filter
    if speed != 1.0:
        # Video speed: setpts=1/speed*PTS
        # Audio speed: atempo=speed (for audio, max 2.0, so we might need multiple filters)
        video_filter = f"setpts={1.0/speed}*PTS"
        
        # Handle audio speed (atempo max is 2.0, so for speeds > 2.0, we chain filters)
        if speed <= 2.0:
            audio_filter = f"atempo={speed}"
        else:
            # For speeds > 2.0, chain multiple atempo filters
            audio_filter = "atempo=2.0"
            for _ in range(int(speed // 2.0)):
                audio_filter += ",atempo=2.0"
            if speed % 2.0 > 0:
                audio_filter += f",atempo={speed % 2.0}"
        
        cmd.extend(['-filter:v', video_filter, '-filter:a', audio_filter])
    
    # Output file
    cmd.extend(['-c:v', 'libx264', '-c:a', 'aac', '-y', output_path])
    
    try:
        print(f"Processing video: {input_path}")
        print(f"  Start time: {start_str}")
        if duration:
            print(f"  Duration: {duration_str}")
        print(f"  Speed: {speed}x")
        print(f"  Output: {output_path}")
        print()
        
        result = subprocess.run(cmd, 
                              capture_output=True, 
                              text=True,
                              check=True)
        
        print("✓ Video processed successfully!")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"Error processing video: {e}")
        if e.stderr:
            print(f"ffmpeg error: {e.stderr}")
        return False


def trim_and_speedup(input_path, output_path, duration_minutes=10, speed=2.0):
    """
    Convenience function to trim first N minutes and speed up
    
    Args:
        input_path: Path to input video
        output_path: Path to output video
        duration_minutes: Duration in minutes (default: 10)
        speed: Speed multiplier (default: 2.0 = 2x speed)
        
    Returns:
        bool: True if successful
    """
    duration_seconds = duration_minutes * 60
    return process_video(input_path, output_path, 
                        start_time=0, 
                        duration=duration_seconds, 
                        speed=speed)

