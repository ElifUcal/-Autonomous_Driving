"""
Main Pipeline for Autonomous Vehicle Vision and Driving Support System
Integrates all three modules: Lane Detection, Traffic Sign Detection, and Object Detection
"""

import cv2
import numpy as np
import time
import os
import sys
import re

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Lane detection removed - focusing on object/traffic light/sign detection only
from modules.traffic_sign_detection import TrafficSignDetector
from modules.object_detection import ObjectDetector
from modules.decision_engine import DecisionEngine
from utils.visualization import draw_hud
from config import VIDEO_PATH, OUTPUT_PATH

# V2 imports (optional, config-based)
try:
    from src.config.load_config import load_preset
    USE_V2_CONFIGS = True
except ImportError:
    USE_V2_CONFIGS = False


class ADASSystem:
    """
    Advanced Driver Assistance System (ADAS)
    Main pipeline that integrates all modules
    """
    
    def __init__(self, video_path=None, output_path=None, config_preset="balanced"):
        """
        Initialize ADAS System
        
        Args:
            video_path: Path to input video file
            output_path: Path to save output video
            config_preset: Config preset to load (balanced, accuracy_high, speed_high)
        """
        self.video_path = video_path or VIDEO_PATH
        self.output_path = output_path or OUTPUT_PATH
        
        # Load config
        self.config = None
        if USE_V2_CONFIGS:
            try:
                self.config = load_preset(config_preset)
                print(f"✓ Loaded config preset: {config_preset}")
            except Exception as e:
                print(f"Warning: Could not load config preset: {e}")
                print("Falling back to default config...")
        
        # Initialize modules (NO LANE DETECTION - simplified ADAS)
        print("\nInitializing ADAS System (Object/Traffic Light/Sign Detection)...")
        print("Loading modules...")
        
        self.traffic_sign_detector = TrafficSignDetector()
        print("✓ Traffic Sign Detection Module loaded")
        
        self.object_detector = ObjectDetector()
        print("✓ Object Detection Module loaded")
        
        self.decision_engine = DecisionEngine()
        print("✓ Decision Engine loaded")
        
        print("\nADAS System initialized successfully!\n")
    
    def process_video(self, display=True, save_output=False):
        """
        Process video file frame by frame
        
        Args:
            display: Whether to display frames in real-time
            save_output: Whether to save output video
        """
        # Open video file
        if not os.path.exists(self.video_path):
            print(f"Error: Video file not found: {self.video_path}")
            print("\nPlease provide a video file or use webcam mode.")
            print("You can download test videos from:")
            print("- KITTI Dataset: http://www.cvlibs.net/datasets/kitti/")
            print("- Udacity Self-Driving Car Dataset")
            return
        
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video file: {self.video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video Info:")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total Frames: {total_frames}")
        print(f"  Duration: {total_frames/fps:.2f} seconds\n")
        
        # Setup video writer if saving output
        out = None
        if save_output:
            os.makedirs(self.output_path, exist_ok=True)
            output_file = os.path.join(self.output_path, "output_video.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
            print(f"Output will be saved to: {output_file}\n")
        
        # Processing loop
        frame_count = 0
        start_time = time.time()
        fps_history = []
        
        print("Starting video processing...")
        print("Press 'q' to quit, 'p' to pause\n")
        
        paused = False
        
        try:
            while True:
                if not paused:
                    ret, frame = cap.read()
                    if not ret:
                        print("\nEnd of video reached.")
                        break
                    
                    frame_count += 1
                    
                    # Calculate FPS
                    current_time = time.time()
                    elapsed = current_time - start_time
                    current_fps = frame_count / elapsed if elapsed > 0 else 0
                    fps_history.append(current_fps)
                    if len(fps_history) > 30:
                        fps_history.pop(0)
                    avg_fps = np.mean(fps_history) if fps_history else 0
                    
                    # Process frame through all modules (with FPS for HUD)
                    processed_frame = self.process_frame_with_fps(frame, avg_fps)
                    
                    # Display frame number (bottom right)
                    cv2.putText(processed_frame, f"Frame: {frame_count}/{total_frames}",
                               (width - 200, height - 20), cv2.FONT_HERSHEY_SIMPLEX,
                               0.6, (255, 255, 255), 2)
                    
                    # Save frame if needed
                    if save_output and out is not None:
                        out.write(processed_frame)
                    
                    # Display frame
                    if display:
                        cv2.imshow('ADAS System - Autonomous Vehicle Vision', processed_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('p'):
                    paused = not paused
                    print(f"{'Paused' if paused else 'Resumed'}")
                elif key == ord(' '):  # Spacebar to step forward when paused
                    if paused:
                        ret, frame = cap.read()
                        if ret:
                            frame_count += 1
                            processed_frame = self.process_frame(frame)
                            if display:
                                cv2.imshow('ADAS System - Autonomous Vehicle Vision', processed_frame)
            
        except KeyboardInterrupt:
            print("\nProcessing interrupted by user.")
        
        finally:
            # Cleanup
            cap.release()
            if out is not None:
                out.release()
            cv2.destroyAllWindows()
            
            # Print statistics
            total_time = time.time() - start_time
            print(f"\n{'='*50}")
            print(f"Processing Complete!")
            print(f"  Frames processed: {frame_count}")
            print(f"  Total time: {total_time:.2f} seconds")
            print(f"  Average FPS: {frame_count/total_time:.2f}")
            print(f"{'='*50}")
    
    def process_frame(self, frame):
        """
        Process a single frame through all modules (NO LANE DETECTION)
        
        Args:
            frame: Input BGR frame
            
        Returns:
            processed_frame: Frame with all annotations and HUD
        """
        processed_frame = frame.copy()

        # Module 1: Traffic Sign / Light Detection
        processed_frame, sign_info = self.traffic_sign_detector.process_frame(processed_frame)

        # Module 2: Object Detection
        processed_frame, detection_info = self.object_detector.process_frame(processed_frame)
        
        # Decision Engine: Combine all information and generate warnings (NO lane_info)
        warnings, info = self.decision_engine.process(None, sign_info, detection_info)

        # Draw HUD (updated for simplified ADAS)
        processed_frame = draw_hud(processed_frame, warnings, info, fps=None)
        
        return processed_frame
    
    def process_frame_with_fps(self, frame, fps):
        """
        Process frame with FPS for HUD display
        
        Args:
            frame: Input frame
            fps: Current FPS value
            
        Returns:
            processed_frame: Frame with annotations
        """
        processed_frame = frame.copy()

        # Module 1: Traffic Sign / Light Detection
        processed_frame, sign_info = self.traffic_sign_detector.process_frame(processed_frame)

        # Module 2: Object Detection
        processed_frame, detection_info = self.object_detector.process_frame(processed_frame)
        
        # Decision Engine: Combine all information and generate warnings (NO lane_info)
        warnings, info = self.decision_engine.process(None, sign_info, detection_info)

        # Draw HUD with FPS
        processed_frame = draw_hud(processed_frame, warnings, info, fps=fps)
        
        return processed_frame
    
    def process_webcam(self, camera_id=0):
        """
        Process live webcam feed
        
        Args:
            camera_id: Camera device ID (default: 0)
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_id}")
            return
        
        print("Webcam mode activated.")
        print("Press 'q' to quit\n")
        
        frame_count = 0
        start_time = time.time()
        fps_history = []
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame from camera")
                    break
                
                frame_count += 1
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Calculate FPS
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed if elapsed > 0 else 0
                fps_history.append(current_fps)
                if len(fps_history) > 30:
                    fps_history.pop(0)
                avg_fps = np.mean(fps_history) if fps_history else 0
                
                # Display
                cv2.imshow('ADAS System - Webcam Mode', processed_frame)
                
                # Handle keyboard input
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        except KeyboardInterrupt:
            print("\nWebcam processing interrupted.")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            
            total_time = time.time() - start_time
            print(f"\nProcessed {frame_count} frames in {total_time:.2f} seconds")
            print(f"Average FPS: {frame_count/total_time:.2f}")


def main():
    """
    Main entry point
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Autonomous Vehicle Vision and Driving Support System'
    )
    parser.add_argument(
        '--video',
        type=str,
        default=None,
        help='Path to input video file or YouTube URL'
    )
    parser.add_argument(
        '--youtube',
        type=str,
        default=None,
        help='YouTube video URL (alternative to --video)'
    )
    parser.add_argument(
        '--webcam',
        action='store_true',
        help='Use webcam instead of video file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output directory for processed video'
    )
    parser.add_argument(
        '--save',
        action='store_true',
        help='Save output video'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='balanced',
        help='Config preset: balanced|accuracy_high|speed_high (default: balanced)'
    )
    
    args = parser.parse_args()
    
    # Check if YouTube URL is provided
    youtube_url = args.youtube or args.video
    
    # Detect if input is a YouTube URL
    youtube_pattern = r'(?:https?://)?(?:www\.)?(?:youtube\.com/watch\?v=|youtu\.be/)([a-zA-Z0-9_-]+)'
    
    video_path = None
    if youtube_url and re.match(youtube_pattern, youtube_url):
        print("YouTube URL detected. Downloading video...")
        from download_youtube_video import download_youtube_video
        video_path = download_youtube_video(youtube_url, output_dir="data")
        if video_path is None:
            print("Failed to download video. Exiting.")
            sys.exit(1)
    else:
        video_path = args.video if args.video else VIDEO_PATH
    
    output_path = args.output if args.output else OUTPUT_PATH
    
    adas = ADASSystem(video_path=video_path, output_path=output_path, config_preset=args.config)
    
    # Process based on mode
    if args.webcam:
        adas.process_webcam()
    else:
        adas.process_video(display=True, save_output=args.save)


if __name__ == "__main__":
    main()

