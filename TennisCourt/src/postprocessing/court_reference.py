import cv2
import numpy as np
import matplotlib.pyplot as plt

class CourtReference:
    """
    Court reference model
    """
    def __init__(self):
        self.baseline_top = ((286, 561), (1379, 561)) # keypoints[0] and keypoints[1]
        self.baseline_bottom = ((286, 2935), (1379, 2935)) # keypoints[2] and keypoints[3]
        self.net = ((286, 1748), (1379, 1748)) 
        self.left_court_line = ((286, 561), (286, 2935))  
        self.right_court_line = ((1379, 561), (1379, 2935))
        self.left_inner_line = ((423, 561), (423, 2935)) # keypoints[4] and keypoints[5]
        self.right_inner_line = ((1242, 561), (1242, 2935)) # keypoints[6] and keypoints[7]
        self.middle_line = ((832, 1110), (832, 2386)) # keypoints[12] and keypoints[13]
        self.top_inner_line = ((423, 1110), (1242, 1110)) # keypoints[8] and keypoints[9]
        self.bottom_inner_line = ((423, 2386), (1242, 2386)) # keypoints[10] and keypoints[11]
        self.top_extra_part = (832.5, 580)
        self.bottom_extra_part = (832.5, 2910)
        
        self.key_points = [*self.baseline_top, *self.baseline_bottom, 
                          *self.left_inner_line, *self.right_inner_line,
                          *self.top_inner_line, *self.bottom_inner_line,
                          *self.middle_line]
        
        self.border_points = [*self.baseline_top, *self.baseline_bottom[::-1]]

        self.line_width = 1
        self.court_width = 1117
        self.court_height = 2408
        self.top_bottom_border = 549
        self.right_left_border = 274
        self.court_total_width = self.court_width + self.right_left_border * 2
        self.court_total_height = self.court_height + self.top_bottom_border * 2

        self.court_conf = {1: [*self.baseline_top, *self.baseline_bottom],
                           2: [self.left_inner_line[0], self.right_inner_line[0], self.left_inner_line[1],
                               self.right_inner_line[1]],
                           3: [self.left_inner_line[0], self.right_court_line[0], self.left_inner_line[1],
                               self.right_court_line[1]],
                           4: [self.left_court_line[0], self.right_inner_line[0], self.left_court_line[1],
                               self.right_inner_line[1]],
                           5: [*self.top_inner_line, *self.bottom_inner_line],
                           6: [*self.top_inner_line, self.left_inner_line[1], self.right_inner_line[1]],
                           7: [self.left_inner_line[0], self.right_inner_line[0], *self.bottom_inner_line],
                           8: [self.right_inner_line[0], self.right_court_line[0], self.right_inner_line[1],
                               self.right_court_line[1]],
                           9: [self.left_court_line[0], self.left_inner_line[0], self.left_court_line[1],
                               self.left_inner_line[1]],
                           10: [self.top_inner_line[0], self.middle_line[0], self.bottom_inner_line[0],
                                self.middle_line[1]],
                           11: [self.middle_line[0], self.top_inner_line[1], self.middle_line[1],
                                self.bottom_inner_line[1]],
                           12: [*self.bottom_inner_line, self.left_inner_line[1], self.right_inner_line[1]]}

        # self.court = cv2.cvtColor(cv2.imread('court_configurations/court_reference.png'), cv2.COLOR_BGR2GRAY)

    def build_court_reference(self):
        """
        Create court reference image using the lines positions
        """
        court = np.zeros((self.court_height + 2 * self.top_bottom_border, self.court_width + 2 * self.right_left_border), dtype=np.uint8)
        cv2.line(court, *self.baseline_top, 1, self.line_width)
        cv2.line(court, *self.baseline_bottom, 1, self.line_width)
        cv2.line(court, *self.net, 1, self.line_width)
        cv2.line(court, *self.top_inner_line, 1, self.line_width)
        cv2.line(court, *self.bottom_inner_line, 1, self.line_width)
        cv2.line(court, *self.left_court_line, 1, self.line_width)
        cv2.line(court, *self.right_court_line, 1, self.line_width)
        cv2.line(court, *self.left_inner_line, 1, self.line_width)
        cv2.line(court, *self.right_inner_line, 1, self.line_width)
        cv2.line(court, *self.middle_line, 1, self.line_width)
        court = cv2.dilate(court, np.ones((5, 5), dtype=np.uint8))
        plt.imsave('C://Users//Admin//Downloads//Badminton//github_repo//TennisCourtDetector//output//court_in_fact.png', court, cmap='gray')
        self.court = court
        return court
    
    # Draw keypoints on the court reference image
    def draw_keypoints_transformed(self, keypoints):
        court = np.zeros((self.court_height + 2 * self.top_bottom_border, self.court_width + 2 * self.right_left_border), dtype=np.uint8)
        for i, point in enumerate(keypoints):
            x, y = point
            if x is not None and y is not None:
                # x += self.right_left_border
                # y += self.top_bottom_border
                cv2.circle(court, (int(x), int(y)), 10, (255, 255, 255), 10)
                cv2.putText(court, str(i), (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)  
        # Vẽ các đường biên của sân nối các keypoints: 0-1; 2-3; 0-2; 1-3; 4-5; 6-7; 8-9; 10-11; 12-13
        cv2.line(court, (int(keypoints[0][0]), int(keypoints[0][1])), (int(keypoints[1][0]), int(keypoints[1][1])), (255, 255, 255), 5)
        cv2.line(court, (int(keypoints[2][0]), int(keypoints[2][1])), (int(keypoints[3][0]), int(keypoints[3][1])), (255, 255, 255), 5)
        cv2.line(court, (int(keypoints[0][0]), int(keypoints[0][1])), (int(keypoints[2][0]), int(keypoints[2][1])), (255, 255, 255), 5)
        cv2.line(court, (int(keypoints[1][0]), int(keypoints[1][1])), (int(keypoints[3][0]), int(keypoints[3][1])), (255, 255, 255), 5)
        cv2.line(court, (int(keypoints[4][0]), int(keypoints[4][1])), (int(keypoints[5][0]), int(keypoints[5][1])), (255, 255, 255), 5)
        cv2.line(court, (int(keypoints[6][0]), int(keypoints[6][1])), (int(keypoints[7][0]), int(keypoints[7][1])), (255, 255, 255), 5)
        cv2.line(court, (int(keypoints[8][0]), int(keypoints[8][1])), (int(keypoints[9][0]), int(keypoints[9][1])), (255, 255, 255), 5)
        cv2.line(court, (int(keypoints[10][0]), int(keypoints[10][1])), (int(keypoints[11][0]), int(keypoints[11][1])), (255, 255, 255), 5)
        cv2.line(court, (int(keypoints[12][0]), int(keypoints[12][1])), (int(keypoints[13][0]), int(keypoints[13][1])), (255, 255, 255), 5)    

        # Tạo keypoints lưới: keypoints_net_left (trung điểm của keypoints 0 và 2), keypoints_net_right (trung điểm của keypoints 1 và 3)
        keypoints_net_left = ((keypoints[0][0] + keypoints[2][0]) // 2, (keypoints[0][1] + keypoints[2][1]) // 2)
        keypoints_net_right = ((keypoints[1][0] + keypoints[3][0]) // 2, (keypoints[1][1] + keypoints[3][1]) // 2)
        cv2.circle(court, (int(keypoints_net_left[0]), int(keypoints_net_left[1])), 10, (255, 255, 255), 10)
        cv2.circle(court, (int(keypoints_net_right[0]), int(keypoints_net_right[1])), 10, (255, 255, 255), 10)
        cv2.putText(court, 'Net', (int(keypoints_net_left[0]) + 10, int(keypoints_net_left[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
        cv2.putText(court, 'Net', (int(keypoints_net_right[0]) + 10, int(keypoints_net_right[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2)
        cv2.line(court, (int(keypoints_net_left[0]), int(keypoints_net_left[1])), (int(keypoints_net_right[0]), int(keypoints_net_right[1])), (255, 255, 255), 5)

        return court

    def get_important_lines(self):
        """
        Returns all lines of the court
        """
        lines = [*self.baseline_top, *self.baseline_bottom, *self.net, *self.left_court_line, *self.right_court_line,
                 *self.left_inner_line, *self.right_inner_line, *self.middle_line,
                 *self.top_inner_line, *self.bottom_inner_line]
        return lines

    def get_extra_parts(self):
        parts = [self.top_extra_part, self.bottom_extra_part]
        return parts

    def save_all_court_configurations(self):
        """
        Create all configurations of 4 points on court reference
        """
        for i, conf in self.court_conf.items():
            c = cv2.cvtColor(255 - self.court, cv2.COLOR_GRAY2BGR)
            for p in conf:
                c = cv2.circle(c, p, 15, (0, 0, 255), 30)
            cv2.imwrite(f'court_configurations/court_conf_{i}.png', c)

    def get_court_mask(self, mask_type=0):
        """
        Get mask of the court
        """
        mask = np.ones_like(self.court)
        if mask_type == 1:  # Bottom half court
            # mask[:self.net[0][1] - 1000, :] = 0
            mask[:self.net[0][1], :] = 0
        elif mask_type == 2:  # Top half court
            mask[self.net[0][1]:, :] = 0
        elif mask_type == 3: # court without margins
            mask[:self.baseline_top[0][1], :] = 0
            mask[self.baseline_bottom[0][1]:, :] = 0
            mask[:, :self.left_court_line[0][0]] = 0
            mask[:, self.right_court_line[0][0]:] = 0
        return mask


if __name__ == '__main__':
    c = CourtReference()
    c.build_court_reference()
    
    
    