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

def draw_results(image, keypoints, output_path):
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

    cv2.imwrite(output_path, image)

def main():
    parser = argparse.ArgumentParser(description="Court keypoint detection inference")
    parser.add_argument("--model_keypoints_path", type=str, default="C:\\Users\\Admin\\Downloads\\Badminton\\A_TennisCourtDetectionOffical\\models\\court_keypoints_detection_yolo8n_pose.pt", help="Path to model .pth file")
    parser.add_argument("--image_path", type=str, default="C:\\Users\\Admin\\Downloads\\Badminton\\A_TennisCourtDetectionOffical\\images\\tennis_2.jpg", help="Path to input image")
    parser.add_argument("--image_input_size", type=int, default=896, help="Model input size (default: 896)")
    parser.add_argument("--output_path", type=str, default="C:\\Users\\Admin\\Downloads\\Badminton\\A_TennisCourtDetectionOffical\\outputs\\tennis_2_output_yolo_straight.jpg", help="Path to output image")
    parser.add_argument('--use_refine_kps', action='store_true', help='whether to use refine kps postprocessing')
    parser.add_argument('--use_straight_line', action='store_true', help='whether to use straight line postprocessing')
    parser.add_argument('--use_homography', action='store_true', help='whether to use homography postprocessing')
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"Using device: {device}")

    NUM_KEYPOINTS = 14

    # build model (do not download pretrained weights by default)
    model_detect = YOLO(args.model_keypoints_path)

    if not os.path.exists(args.image_path):
        raise FileNotFoundError(f"Image not found: {args.image_path}")
    image = cv2.imread(args.image_path)

    start_time = time.time()

    results = model_detect.predict(source=image, conf=0.5, imgsz=896, save=False, verbose=False)
    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()    # [x1, y1, x2, y2]
        keypoints = r.keypoints.xy.cpu().numpy() if r.keypoints is not None else []
        kp_confs = r.keypoints.conf.cpu().numpy() if r.keypoints is not None else []
        confs = r.boxes.conf.cpu().numpy()

    if len(boxes) == 0:
        print("No court detected in the image.")
        cv2.putText(image, "No court detected", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imwrite(args.output_path, image)

        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"\nInference time: {elapsed_time:.2f} seconds")

        return
    
    else:
        box_court = boxes[0]
        confidence = confs[0]
        coords = keypoints[0] if len(keypoints) > 0 else [(0,0)]*NUM_KEYPOINTS
        print(f"\nDetected court bounding box: {box_court}, confidence: {confidence}")
        print(f"\nDetected court keypoints: {coords}")

        for _ in range(2):
            if args.use_refine_kps:
                for i, (x, y) in enumerate(coords):
                    if i in [8, 9, 12]:
                        refined_x, refined_y = refine_kps(image, x, y, i, crop_size=25)
                        coords[i] = (refined_x, refined_y)
                    else:
                        refined_x, refined_y = refine_kps(image, x, y, i, crop_size=40)
                        coords[i] = (refined_x, refined_y)

            if args.use_straight_line:
                coords = adjust_keypoints(coords)

            if args.use_homography:
                matrix_trans = get_trans_matrix_reversed(coords)
                if matrix_trans is not None:
                    coords = cv2.perspectiveTransform(refer_kps, matrix_trans)
                    coords = [tuple(map(float, pt)) for pt in coords.reshape(-1, 2)]

        # Draw bbox - confidence and 14 keypoints, then save images
        cv2.rectangle(image, (int(box_court[0] - 15), int(box_court[1] - 5)), (int(box_court[2] + 15), int(box_court[3] + 5)), (0, 0, 255), 2)
        output_path = args.output_path
        draw_results(image, coords, output_path)
        print(f"\nOutput image saved to: {output_path}")

        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"\nInference time: {elapsed_time:.2f} seconds")


if __name__ == '__main__':
    main()
