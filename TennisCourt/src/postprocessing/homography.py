from postprocessing.court_reference import CourtReference
import numpy as np
import cv2
from scipy.spatial import distance

court_ref = CourtReference()
refer_kps = np.array(court_ref.key_points, dtype=np.float32).reshape((-1, 1, 2))

court_conf_ind = {}
for i in range(len(court_ref.court_conf)):
    conf = court_ref.court_conf[i+1]
    inds = []
    for j in range(4):
        inds.append(court_ref.key_points.index(conf[j]))
    court_conf_ind[i+1] = inds

def get_trans_matrix(points, number_of_points=14):
    matrix_trans = None
    dist_max = np.Inf
    for conf_ind in range(1, len(court_ref.court_conf) + 1):
        conf = court_ref.court_conf[conf_ind]

        inds = court_conf_ind[conf_ind]
        inters = [points[inds[0]], points[inds[1]], points[inds[2]], points[inds[3]]]
        if not any([None in x for x in inters]):
            matrix, _ = cv2.findHomography(np.float32(conf), np.float32(inters), method=0)
            trans_kps = cv2.perspectiveTransform(refer_kps, matrix)
            dists = []
            for i in range(number_of_points):
                if i not in inds and points[i][0] is not None:
                    p1 = np.array(points[i]).ravel()
                    p2 = np.array(trans_kps[i]).ravel()
                    dists.append(distance.euclidean(p1, p2))
            dist_median = np.mean(dists)
            if dist_median < dist_max:
                matrix_trans = matrix
                dist_max = dist_median
    return matrix_trans 

def get_trans_matrix_reversed(points, number_of_points=14):
    matrix_trans = None
    dist_max = np.Inf
    inters_best = []
    conf_best = []
    for conf_ind in range(1, len(court_ref.court_conf) + 1):
        conf = court_ref.court_conf[conf_ind]

        inds = court_conf_ind[conf_ind]
        inters = [points[inds[0]], points[inds[1]], points[inds[2]], points[inds[3]]]
        if not any([None in x for x in inters]):
            matrix, _ = cv2.findHomography(np.float32(inters), np.float32(conf), method=0)
            try:
                matrix = np.array(matrix, dtype=np.float32).reshape(3, 3)
            except Exception as e:
                print(f"Error reshaping matrix: {e}")
                continue
            points_for_trans = np.array(points, dtype=np.float32).reshape(-1, 1, 2)
            trans_kps = cv2.perspectiveTransform(points_for_trans, matrix)
            dists = []
            for i in range(number_of_points):
                if i not in inds and refer_kps[i][0] is not None:
                    p1 = np.array(refer_kps[i]).ravel()
                    p2 = np.array(trans_kps[i]).ravel()
                    dists.append(distance.euclidean(p1, p2))
            dist_median = np.mean(dists)
            if dist_median < dist_max:
                inters_best = inters
                conf_best = conf
                dist_max = dist_median

    if inters_best and conf_best:
        matrix_trans, _ = cv2.findHomography(np.float32(conf_best), np.float32(inters_best), method=0)

    return matrix_trans

