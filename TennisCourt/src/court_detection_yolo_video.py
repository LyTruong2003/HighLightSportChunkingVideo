import argparse
import os
import cv2
import time
import torch
from court_resnet50 import *
from ultralytics import YOLO
from postprocessing.refine import refine_kps
from postprocessing.straight_line import adjust_keypoints
from postprocessing.homography import *

def draw_results(image, keypoints):
    # Draw line between keypoints to get court: 0-1; 2-3; 0-2; 1-3; 4-5; 6-7; 8-9; 10-11; 12-13
    cv2.line(image, (int(keypoints[0][0]), int(keypoints[0][1])), (int(keypoints[1][0]), int(keypoints[1][1])), (0, 255, 255), 2)
    cv2.line(image, (int(keypoints[2][0]), int(keypoints[2][1])), (int(keypoints[3][0]), int(keypoints[3][1])), (0, 255, 255), 2)
    cv2.line(image, (int(keypoints[0][0]), int(keypoints[0][1])), (int(keypoints[2][0]), int(keypoints[2][1])), (0, 255, 255), 2)
    cv2.line(image, (int(keypoints[1][0]), int(keypoints[1][1])), (int(keypoints[3][0]), int(keypoints[3][1])), (0, 255, 255), 2)
    cv2.line(image, (int(keypoints[4][0]), int(keypoints[4][1])), (int(keypoints[5][0]), int(keypoints[5][1])), (0, 255, 255), 2)
    cv2.line(image, (int(keypoints[6][0]), int(keypoints[6][1])), (int(keypoints[7][0]), int(keypoints[7][1])), (0, 255, 255), 2)
    cv2.line(image, (int(keypoints[8][0]), int(keypoints[8][1])), (int(keypoints[9][0]), int(keypoints[9][1])), (0, 255, 255), 2)
    cv2.line(image, (int(keypoints[10][0]), int(keypoints[10][1])), (int(keypoints[11][0]), int(keypoints[11][1])), (0, 255, 255), 2)
    cv2.line(image, (int(keypoints[12][0]), int(keypoints[12][1])), (int(keypoints[13][0]), int(keypoints[13][1])), (0, 255, 255), 2)

    # Draw keypoints
    for i, (x, y) in enumerate(keypoints):
        cv2.circle(image, (int(x), int(y)), 5, (0, 255, 0), -1)
        cv2.putText(image, str(i), (int(x)+10, int(y)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
    return image

def main():
    parser = argparse.ArgumentParser(description="Court keypoint detection inference on video")
    parser.add_argument("--model_keypoints_path", type=str, default="C:\\Users\\Admin\\Downloads\\Badminton\\A_TennisCourtDetectionOffical\\models\\court_keypoints_detection_yolo8n_pose.pt", help="Path to model .pth file")
    parser.add_argument("--video_path", type=str, default="C:\\Users\\Admin\\Downloads\\Badminton\\A_TennisCourtDetectionOffical\\images\\test_video_14m.avi", help="Path to input video")
    parser.add_argument("--image_input_size", type=int, default=896, help="Model input size (default: 896)")
    parser.add_argument("--skip_frames", type=int, default=15, help="Number of frames to skip between detections (default: 15)")
    parser.add_argument("--output_path", type=str, default="C:\\Users\\Admin\\Downloads\\Badminton\\A_TennisCourtDetectionOffical\\outputs\\tennis_test_video_14m_output.avi", help="Path to output video")
    parser.add_argument('--use_refine_kps', action='store_true', help='whether to use refine kps postprocessing')
    parser.add_argument('--use_straight_line', action='store_true', help='whether to use straight line postprocessing')
    parser.add_argument('--use_homography', action='store_true', help='whether to use homography postprocessing')
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"Using device: {device}")

    NUM_KEYPOINTS = 14

    # build model
    model_detect = YOLO(args.model_keypoints_path)

    if not os.path.exists(args.video_path):
        raise FileNotFoundError(f"Video not found: {args.video_path}")

    cap = cv2.VideoCapture(args.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(args.output_path, fourcc, fps, (w, h))

    last_coords = None
    frame_id = 0

    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % args.skip_frames == 0:  # detect mỗi skip_frames frame
            results = model_detect.predict(source=frame, conf=0.5, imgsz=args.image_input_size, save=False, verbose=False)
            boxes, keypoints, confs = [], [], []
            for r in results:
                boxes = r.boxes.xyxy.cpu().numpy()
                keypoints = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else []
                confs = r.boxes.conf.cpu().numpy()

            if len(boxes) > 0:
                box_court = boxes[0]
                coords = keypoints[0] if len(keypoints) > 0 else [(0,0)]*NUM_KEYPOINTS

                # refine + adjust nếu có
                for _ in range(2):
                    if args.use_refine_kps:
                        for i, (x, y) in enumerate(coords):
                            if i in [8, 9, 12]:
                                refined_x, refined_y = refine_kps(frame, x, y, i, crop_size=25)
                            else:
                                refined_x, refined_y = refine_kps(frame, x, y, i, crop_size=40)
                            coords[i] = (refined_x, refined_y)
                    if args.use_straight_line:
                        coords = adjust_keypoints(coords)

                if args.use_homography:
                    matrix_trans = get_trans_matrix_reversed(coords)
                    if matrix_trans is not None:
                        coords = cv2.perspectiveTransform(refer_kps, matrix_trans)
                        coords = [tuple(map(float, pt)) for pt in coords.reshape(-1, 2)]

                last_coords = coords
            else:
                print(f"Frame {frame_id}: No court detected, using last_coords.")
                last_coords = None
        
        # nếu không detect thì dùng last_coords
        if last_coords is not None:
            frame = draw_results(frame, last_coords)

        out.write(frame)
        frame_id += 1

    cap.release()
    out.release()

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"\nProcessing finished. Total time: {elapsed_time:.2f} seconds")
    print(f"Output video saved to: {args.output_path}")

if __name__ == '__main__':
    main()
