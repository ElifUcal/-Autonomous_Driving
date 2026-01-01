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

from modules.lane_detection import LaneDetector
from modules.traffic_sign_detection import TrafficSignDetector
from modules.object_detection import ObjectDetector
from modules.decision_engine import DecisionEngine
from utils.visualization import draw_hud
from config import VIDEO_PATH, OUTPUT_PATH


class ADASSystem:
    """
    Advanced Driver Assistance System (ADAS)
    Main pipeline that integrates all modules
    """
    
    def __init__(self, video_path=None, output_path=None):
        """
        Initialize ADAS System
        
        Args:
            video_path: Path to input video file
            output_path: Path to save output video
        """
        self.video_path = video_path or VIDEO_PATH
        self.output_path = output_path or OUTPUT_PATH
        
        # Initialize all modules
        print("Initializing ADAS System...")
        print("Loading modules...")
        
        self.lane_detector = LaneDetector()
        print("✓ Lane Detection Module loaded")
        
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
                    
                    # Process frame through all modules
                    processed_frame = self.process_frame(frame)
                    
                    # Calculate FPS
                    current_time = time.time()
                    elapsed = current_time - start_time
                    current_fps = frame_count / elapsed if elapsed > 0 else 0
                    fps_history.append(current_fps)
                    if len(fps_history) > 30:
                        fps_history.pop(0)
                    avg_fps = np.mean(fps_history) if fps_history else 0
                    
                    # Display frame number
                    cv2.putText(processed_frame, f"Frame: {frame_count}/{total_frames}",
                               (10, height - 20), cv2.FONT_HERSHEY_SIMPLEX,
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
        Process a single frame through all modules
        
        Args:
            frame: Input BGR frame
            
        Returns:
            processed_frame: Frame with all annotations and HUD
        """
        # Module 1: Lane Detection
        lane_frame, lane_info = self.lane_detector.process_frame(frame.copy())
        
        # Module 2: Traffic Sign Detection
        sign_frame, sign_info = self.traffic_sign_detector.process_frame(frame.copy())
        
        # Module 3: Object Detection
        detection_frame, detection_info = self.object_detector.process_frame(frame.copy())
        
        # Combine all visualizations
        processed_frame = frame.copy()
        
        # Overlay lane detection (semi-transparent)
        if lane_frame is not None:
            lane_mask = np.any(lane_frame != frame, axis=2)
            processed_frame[lane_mask] = lane_frame[lane_mask]
        
        # Overlay traffic sign detections
        if sign_frame is not None:
            # Merge traffic sign annotations
            sign_mask = np.any(sign_frame != frame, axis=2)
            processed_frame[sign_mask] = sign_frame[sign_mask]
        
        # Overlay object detections
        if detection_frame is not None:
            # Merge object detection annotations
            det_mask = np.any(detection_frame != frame, axis=2)
            processed_frame[det_mask] = detection_frame[det_mask]
        
        # Decision Engine: Combine all information and generate warnings
        warnings, info = self.decision_engine.process(lane_info, sign_info, detection_info)
        
        # Draw HUD
        processed_frame = draw_hud(processed_frame, warnings, info)
        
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
    
    adas = ADASSystem(video_path=video_path, output_path=output_path)
    
    # Process based on mode
    if args.webcam:
        adas.process_webcam()
    else:
        adas.process_video(display=True, save_output=args.save)


if __name__ == "__main__":
    main()

