import numpy as np

def line_from_points(points):
    """
    Fit đường thẳng qua một nhóm điểm bằng SVD
    Trả về (point_on_line, direction_vector)
    """
    pts = np.array(points)
    mean = np.mean(pts, axis=0)
    _, _, vh = np.linalg.svd(pts - mean)
    direction = vh[0]
    return mean, direction


def project_point_to_line(point, line_point, direction):
    """
    Chiếu 1 điểm xuống 1 đường thẳng
    """
    p = np.array(point)
    a = np.array(line_point)
    d = np.array(direction) / np.linalg.norm(direction)
    t = np.dot(p - a, d)
    return a + t * d


def intersection_of_lines(p1, d1, p2, d2):
    """
    Tìm giao điểm gần đúng của 2 đường thẳng trong 2D
    p1, d1: 1 điểm & vector chỉ phương của line1
    p2, d2: 1 điểm & vector chỉ phương của line2
    """
    A = np.array([d1, -d2]).T
    b = np.array(p2) - np.array(p1)
    if np.linalg.matrix_rank(A) < 2:  # song song hoặc gần song song
        return (p1 + p2) / 2
    t = np.linalg.lstsq(A, b, rcond=None)[0][0]
    return p1 + t * d1


def adjust_keypoints(kps_list):
    """
    Điều chỉnh tọa độ 14 keypoints để thỏa các nhóm thẳng hàng,
    các nhóm chỉ định phải nằm ngang, và (12,13) phải nằm dọc.
    """
    # Các nhóm phải thẳng hàng
    constraints = [
        [4, 8, 10, 5],
        [6, 9, 11, 7],
        [0, 4, 6, 1],
        [2, 5, 7, 3],
        [8, 12, 9],
        [10, 13, 11],
        [12, 13]  # thêm constraint riêng cho cặp này
    ]

    # Các nhóm phải nằm ngang
    horizontal_groups = {2, 3, 4, 5}  
    # tức là constraints[2], constraints[3], constraints[4], constraints[5]

    # Nhóm phải nằm dọc (vertical)
    vertical_groups = {6}  # tức là constraint[6] = [12,13]

    kps = np.array(kps_list, dtype=float)

    # Fit đường thẳng cho mỗi constraint
    line_map = []
    for i, group in enumerate(constraints):
        mean, direction = line_from_points(kps[group])
        if i in horizontal_groups:
            direction = np.array([1.0, 0.0])  # ép nằm ngang
        if i in vertical_groups:
            direction = np.array([0.0, 1.0])  # ép nằm dọc
        line_map.append([group, mean, direction])

    # Mapping keypoint → nhóm
    kp_groups = {i: [] for i in range(len(kps))}
    for line_idx, (group, mean, direction) in enumerate(line_map):
        for idx in group:
            kp_groups[idx].append(line_idx)

    # Tính lại vị trí keypoints
    new_kps = []
    for idx in range(len(kps)):
        groups = kp_groups[idx]
        if len(groups) == 1:
            group, mean, direction = line_map[groups[0]]
            new_kps.append(tuple(project_point_to_line(kps[idx], mean, direction)))
        elif len(groups) == 2:
            _, mean1, dir1 = line_map[groups[0]]
            _, mean2, dir2 = line_map[groups[1]]
            new_kps.append(tuple(intersection_of_lines(mean1, dir1, mean2, dir2)))
        else:
            new_kps.append(tuple(kps[idx]))  # không bị ràng buộc

    return new_kps
