import torch
import time
import numpy as np
import torch.nn as nn
import cv2
from scipy.spatial import distance

def train(model, train_loader, optimizer, device, epoch, max_iters=200):
    start_time = time.time()
    losses = []
    criterion = nn.CrossEntropyLoss()
    for iter_id, batch in enumerate(train_loader):
        optimizer.zero_grad()
        model.train()
        out = model(batch[0].float().to(device))
        gt = torch.tensor(batch[1], dtype=torch.long, device=device)
        # print(f"out shape: {out.shape}, gt shape: {gt.shape}")
        # print(f"out sample: {out}")
        # print(f"gt sample: {gt}")
        loss = criterion(out, gt)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        end_time = time.time()
        duration = time.strftime("%H:%M:%S", time.gmtime(end_time - start_time))
        print('train | epoch = {}, iter = [{}|{}], loss = {}, time = {}'.format(epoch, iter_id, max_iters,
                                                                                round(loss.item(), 6), duration))
        losses.append(loss.item())
        
        if iter_id > max_iters - 1:
            break
        
    return np.mean(losses)

def validate(model, val_loader, device, epoch, min_dist=5):
    losses = []
    tp = [0, 0, 0, 0]
    fp = [0, 0, 0, 0]
    tn = [0, 0, 0, 0]
    fn = [0, 0, 0, 0]
    criterion = nn.CrossEntropyLoss()
    model.eval()
    for iter_id, batch in enumerate(val_loader):
        with torch.no_grad():
            out = model(batch[0].float().to(device))
            gt = torch.tensor(batch[1], dtype=torch.long, device=device)
            loss = criterion(out, gt)
            losses.append(loss.item())
            # metrics
            output = out.argmax(dim=1).detach().cpu().numpy()
            for i in range(len(output)):
                x_pred, y_pred = postprocess(output[i])
                x_gt = batch[2][i]
                y_gt = batch[3][i]
                vis = batch[4][i]
                if x_pred:
                    if vis != 0:
                        dst = distance.euclidean((x_pred, y_pred), (x_gt, y_gt))
                        if dst < min_dist:
                            tp[vis] += 1
                        else:
                            fp[vis] += 1
                    else:        
                        fp[vis] += 1
                if not x_pred:
                    if vis != 0:
                        fn[vis] += 1
                    else:
                        tn[vis] += 1
            print('val | epoch = {}, iter = [{}|{}], loss = {}, tp = {}, tn = {}, fp = {}, fn = {} --> Precision = {}, Recall = {}, F1 = {}, Accuracy = {}'.format(
                                                                                                            epoch,
                                                                                                            iter_id,
                                                                                                            len(val_loader),
                                                                                                            round(np.mean(losses), 6),
                                                                                                            sum(tp),
                                                                                                            sum(tn),
                                                                                                            sum(fp),
                                                                                                            sum(fn),
                                                                                                            round(sum(tp) / (sum(tp) + sum(fp) + 1e-15), 6),
                                                                                                            round(sum(tp) / (sum(tp) + sum(fn) + 1e-15), 6),
                                                                                                            round(2 * sum(tp) / (2 * sum(tp) + sum(fp) + sum(fn) + 1e-15), 6),
                                                                                                            round((sum(tp) + sum(tn)) / (sum(tp) + sum(tn) + sum(fp) + sum(fn) + 1e-15), 6)))
    eps = 1e-15
    precision = sum(tp) / (sum(tp) + sum(fp) + eps)
    vc1 = tp[1] + fp[1] + tn[1] + fn[1]
    vc2 = tp[2] + fp[2] + tn[2] + fn[2]
    vc3 = tp[3] + fp[3] + tn[3] + fn[3]
    recall = sum(tp) / (vc1 + vc2 + vc3 + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    print('precision = {}'.format(precision))
    print('recall = {}'.format(recall))
    print('f1 = {}'.format(f1))

    return np.mean(losses), precision, recall, f1, tp, tn, fp, fn

import numpy as np
import torch
from scipy.spatial import distance
from torch import nn

def validate_fixed(model, val_loader, device, epoch, min_dist=5, vis_classes=4, verbose=True):
    """
    Returns: (mean_loss, precision_micro, recall_micro, f1_micro, tp, tn, fp, fn)
    - vis_classes: số lượng giá trị vis (ví dụ 4 cho vis in {0,1,2,3})
    """
    eps = 1e-15
    tp = np.zeros(vis_classes, dtype=np.int64)
    fp = np.zeros(vis_classes, dtype=np.int64)
    tn = np.zeros(vis_classes, dtype=np.int64)
    fn = np.zeros(vis_classes, dtype=np.int64)

    losses = []
    criterion = nn.CrossEntropyLoss()
    model.eval()

    def is_detected(x):
        # trả về True nếu x không phải None và không phải NaN
        if x is None:
            return False
        try:
            # xử lý trường hợp x là numpy float('nan') hoặc float
            return not (isinstance(x, float) and np.isnan(x))
        except Exception:
            return True  # fallback: coi là detected nếu không thể kiểm tra

    with torch.no_grad():
        for iter_id, batch in enumerate(val_loader):
            # Giữ cấu trúc input giống input gốc; có thể điều chỉnh collate_fn để trả tensors sẵn
            inputs = batch[0].float().to(device)
            labels = torch.tensor(batch[1], dtype=torch.long, device=device)

            out = model(inputs)
            loss = criterion(out, labels)
            losses.append(loss.item())

            preds = out.argmax(dim=1).cpu().numpy()

            # Lặp qua samples trong batch
            for i, p in enumerate(preds):
                x_pred, y_pred = postprocess(p)    # giả sử trả (x_pred, y_pred) hoặc (None, None)
                x_gt = batch[2][i]
                y_gt = batch[3][i]
                vis = int(batch[4][i])  # đảm bảo int

                # validate vis
                if vis < 0 or vis >= vis_classes:
                    # bỏ qua hoặc mở rộng mảng nếu muốn; ở đây ta bỏ qua sample bất thường
                    continue

                detected = is_detected(x_pred)

                if detected:
                    # Nếu có GT hợp lệ và vis != 0 -> so khoảng cách
                    if vis != 0 and (x_gt is not None) and not (isinstance(x_gt, float) and np.isnan(x_gt)):
                        try:
                            dst = distance.euclidean((x_pred, y_pred), (x_gt, y_gt))
                        except Exception:
                            # nếu lỗi (dữ liệu lạ) -> tính là FP (bảo thủ)
                            fp[vis] += 1
                            continue

                        if dst < min_dist:
                            tp[vis] += 1
                        else:
                            fp[vis] += 1
                    else:
                        # predicted nhưng GT không visible (vis==0) hoặc GT thiếu -> FP
                        fp[vis] += 1
                else:
                    # không predict
                    if vis != 0:
                        fn[vis] += 1   # thực dương nhưng missed
                    else:
                        tn[vis] += 1   # thực âm và không detect -> true negative

    # tổng hợp micro-metrics (consistent definitions)
    sum_tp = int(tp.sum())
    sum_fp = int(fp.sum())
    sum_fn = int(fn.sum())
    sum_tn = int(tn.sum())

    precision_micro = sum_tp / (sum_tp + sum_fp + eps)
    recall_micro = sum_tp / (sum_tp + sum_fn + eps)   # TP / (TP + FN)
    f1_micro = 2 * precision_micro * recall_micro / (precision_micro + recall_micro + eps)
    accuracy = (sum_tp + sum_tn) / (sum_tp + sum_tn + sum_fp + sum_fn + eps)

    if verbose:
        print(f"val | epoch={epoch} mean_loss={round(np.mean(losses),6)} "
              f"TP={sum_tp} TN={sum_tn} FP={sum_fp} FN={sum_fn} "
              f"Precision={precision_micro:.6f} Recall={recall_micro:.6f} F1={f1_micro:.6f} Acc={accuracy:.6f}")

        # in per-class metrics (tùy chọn)
        for v in range(vis_classes):
            p = tp[v] / (tp[v] + fp[v] + eps)
            r = tp[v] / (tp[v] + fn[v] + eps)
            f1 = 2 * p * r / (p + r + eps)
            print(f" vis={v}: TP={tp[v]} FP={fp[v]} FN={fn[v]} TN={tn[v]} -> P={p:.4f} R={r:.4f} F1={f1:.4f}")

    return np.mean(losses), precision_micro, recall_micro, f1_micro, tp.tolist(), tn.tolist(), fp.tolist(), fn.tolist()

import pandas as pd
import numpy as np
from scipy.spatial import distance
import os

def validate_from_csv(grouth_truth_csv_path, predict_csv_path, min_dist=5):
    # Đọc file CSV
    gt_df = pd.read_csv(grouth_truth_csv_path)
    pred_df = pd.read_csv(predict_csv_path)

    # Bỏ qua 2 file đầu trong ground truth
    gt_df = gt_df.iloc[2:].reset_index(drop=True)

    # Ghép ground-truth và predict theo file name
    merged = pd.merge(gt_df, pred_df, on="file name", how="left")

    tp = [0, 0, 0, 0]
    fp = [0, 0, 0, 0]
    tn = [0, 0, 0, 0]
    fn = [0, 0, 0, 0]

    for _, row in merged.iterrows():
        x_pred, y_pred = row["x"], row["y"]
        x_gt, y_gt = row["x-coordinate"], row["y-coordinate"]
        vis = row["visibility"]

        has_pred = not (pd.isna(x_pred) or pd.isna(y_pred))

        if has_pred:
            if vis != 0:
                dst = distance.euclidean((x_pred, y_pred), (x_gt, y_gt))
                if dst < min_dist:
                    tp[vis] += 1
                else:
                    fp[vis] += 1
            else:
                fp[vis] += 1
        else:
            if vis != 0:
                fn[vis] += 1
            else:
                tn[vis] += 1

    eps = 1e-15
    precision = sum(tp) / (sum(tp) + sum(fp) + eps)
    recall = sum(tp) / (sum(tp) + sum(fn) + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    accuracy = (sum(tp) + sum(tn)) / (sum(tp) + sum(tn) + sum(fp) + sum(fn) + eps)

    print(f"TP = {sum(tp)}, TN = {sum(tn)}, FP = {sum(fp)}, FN = {sum(fn)}")
    print(f"Precision = {precision:.6f}, Recall = {recall:.6f}, F1 = {f1:.6f}, Accuracy = {accuracy:.6f}")

    return precision, recall, f1, accuracy, tp, tn, fp, fn

def validate_from_csv_visual(
    grouth_truth_csv_path,
    predict_csv_path,
    folder_images_path,
    folder_fp_fn_path,
    min_dist=5
):
    os.makedirs(folder_fp_fn_path, exist_ok=True)

    # Đọc file CSV
    gt_df = pd.read_csv(grouth_truth_csv_path)
    pred_df = pd.read_csv(predict_csv_path)

    # Bỏ qua 2 file đầu trong ground truth
    gt_df = gt_df.iloc[2:].reset_index(drop=True)

    # Ghép ground-truth và predict theo file_name
    merged = pd.merge(gt_df, pred_df, on="file name", how="left")

    tp = [0, 0, 0, 0]
    fp = [0, 0, 0, 0]
    tn = [0, 0, 0, 0]
    fn = [0, 0, 0, 0]

    for _, row in merged.iterrows():
        file_name = row["file name"]
        x_pred, y_pred = row["x"], row["y"]
        x_gt, y_gt = row["x-coordinate"], row["y-coordinate"]
        vis = row["visibility"]

        has_pred = not (pd.isna(x_pred) or pd.isna(y_pred))

        case_type = None  # lưu lại loại lỗi để vẽ ảnh

        if has_pred:
            if vis != 0:
                dst = distance.euclidean((x_pred, y_pred), (x_gt, y_gt))
                if dst < min_dist:
                    tp[vis] += 1
                else:
                    fp[vis] += 1
                    case_type = "FP"
            else:
                fp[vis] += 1
                case_type = "FP"
        else:
            if vis != 0:
                fn[vis] += 1
                case_type = "FN"
            else:
                tn[vis] += 1

        # Lưu ảnh nếu là FP hoặc FN
        if case_type in ["FP", "FN"]:
            img_path = os.path.join(folder_images_path, file_name)
            if os.path.exists(img_path):
                img = cv2.imread(img_path)

                # Vẽ ground-truth (xanh lá)
                if not pd.isna(x_gt) and not pd.isna(y_gt):
                    cv2.circle(img, (int(x_gt), int(y_gt)), 1, (0, 255, 0), -1)

                # Vẽ predict (đỏ)
                if has_pred:
                    cv2.circle(img, (int(x_pred), int(y_pred)), 1, (0, 0, 255), -1)

                save_path = os.path.join(folder_fp_fn_path, f"{case_type}_{file_name}")
                cv2.imwrite(save_path, img)

    eps = 1e-15
    precision = sum(tp) / (sum(tp) + sum(fp) + eps)
    recall = sum(tp) / (sum(tp) + sum(fn) + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    accuracy = (sum(tp) + sum(tn)) / (sum(tp) + sum(tn) + sum(fp) + sum(fn) + eps)

    print(f"TP = {sum(tp)}, TN = {sum(tn)}, FP = {sum(fp)}, FN = {sum(fn)}")
    print(f"Precision = {precision:.6f}, Recall = {recall:.6f}, F1 = {f1:.6f}, Accuracy = {accuracy:.6f}")

    return precision, recall, f1, accuracy, tp, tn, fp, fn


def postprocess(feature_map, scale=2):
    feature_map *= 255
    feature_map = feature_map.reshape((360, 640))
    feature_map = feature_map.astype(np.uint8)
    ret, heatmap = cv2.threshold(feature_map, 127, 255, cv2.THRESH_BINARY)
    circles = cv2.HoughCircles(heatmap, cv2.HOUGH_GRADIENT, dp=1, minDist=1, param1=50, param2=2, minRadius=2,
                               maxRadius=7)
    x,y = None, None
    if circles is not None:
        if len(circles) == 1:
            x = circles[0][0][0]*scale
            y = circles[0][0][1]*scale
    return x, y

if __name__ == '__main__':
    precision, recall, f1, accuracy, tp, tn, fp, fn = validate_from_csv_visual(
        "F:\\Badminton\\A_TrackingTennisBallOffical\\datasets\\test\\video\\game1\\Clip1\\Label.csv",
        "F:\\Badminton\\A_TrackingTennisBallOffical\\videos\\csv\\ball_tracks_clip1_game1_retrain.csv",
        "F:\\Badminton\\A_TrackingTennisBallOffical\\datasets\\test\\video\\game1\\Clip1",
        "F:\\Badminton\\A_TrackingTennisBallOffical\\videos\\plot_fp_fn\\ball_tracks_clip1_game1_retrain",
        min_dist=5
    )
    print(f"Precision: {precision}, Recall: {recall}, F1: {f1}, Accuracy: {accuracy}")

