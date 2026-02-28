import cv2
import os
import uuid

def extract_frames(video_path, output_dir, sample_interval=5, frames_to_keep=2):
    if not os.path.exists(video_path):
        print(f"Error: Video {video_path} not found.")
        return

    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    
    frame_idx = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        group_idx = frame_idx % sample_interval
        if group_idx < frames_to_keep:
            uid = uuid.uuid4().hex
            save_path = os.path.join(output_dir, f"{uid}.jpg")
            cv2.imwrite(save_path, frame)
            saved_count += 1
            
        frame_idx += 1
        
    cap.release()
    print(f"Extracted {saved_count} frames from {os.path.basename(video_path)}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    video1 = os.path.join(base_dir, "videos", "video1.mp4")
    video2 = os.path.join(base_dir, "videos", "video2.mp4")
    out_dir = os.path.join(base_dir, "dataset", "Images")
    
    extract_frames(video1, out_dir)
    extract_frames(video2, out_dir)
    print("Frame extraction complete.")
