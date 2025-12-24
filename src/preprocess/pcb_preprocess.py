import cv2
import numpy as np
import yaml
import os

class Preprocessor:
    """
    Handles PCB extraction (deskew + crop) and background removal (green mask -> binary mask).
    Configurable via color_ranges (list of (lower,upper) HSV pairs) loaded from YAML.
    """
    def __init__(self, color_yaml="color_threshold.yaml"):
        self.color_yaml = color_yaml
        self.color_ranges = self._load_color_thresholds(color_yaml)

    def _load_color_thresholds(self, path):
        if not os.path.exists(path):
            # defaults
            return [
                (np.array([15, 30, 20], dtype=np.uint8), np.array([99, 255, 255], dtype=np.uint8)),
                (np.array([20, 50, 40], dtype=np.uint8), np.array([45, 255, 255], dtype=np.uint8)),
                (np.array([20, 10, 170], dtype=np.uint8), np.array([95, 130, 255], dtype=np.uint8)),
            ]
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
        ranges = []
        for r in cfg.get("ranges", []):
            lower = np.array(r["lower"], dtype=np.uint8)
            upper = np.array(r["upper"], dtype=np.uint8)
            ranges.append((lower, upper))
        return ranges

    def extract_and_deskew_pcb(self, img_bgr, visualize=False):
        """
        Input: full image in BGR.
        Output: cropped & deskewed PCB in BGR.
        """
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        lower = (10, 10, 10); upper = (255, 255, 255)
        pcb_mask = cv2.inRange(hsv, lower, upper)

        cnts, _ = cv2.findContours(pcb_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            raise RuntimeError("No contours found when extracting PCB.")
        pcb_contour = max(cnts, key=cv2.contourArea)

        pcb_only_mask = np.zeros_like(pcb_mask)
        cv2.drawContours(pcb_only_mask, [pcb_contour], -1, 255, -1)

        x, y, w, h = cv2.boundingRect(pcb_contour)
        pcb_crop_bgr = cv2.bitwise_and(img_bgr[y:y+h, x:x+w],
                                       img_bgr[y:y+h, x:x+w],
                                       mask=pcb_only_mask[y:y+h, x:x+w])

        pcb_contour_shifted = pcb_contour.copy()
        pcb_contour_shifted[:, 0, 0] = pcb_contour_shifted[:, 0, 0] - x
        pcb_contour_shifted[:, 0, 1] = pcb_contour_shifted[:, 0, 1] - y

        rect = cv2.minAreaRect(pcb_contour_shifted)
        angle = rect[-1]
        if angle < -45:
            angle += 90

        (h_crop, w_crop) = pcb_crop_bgr.shape[:2]
        center = (w_crop // 2, h_crop // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        pcb_rotated_bgr = cv2.warpAffine(pcb_crop_bgr, M, (w_crop, h_crop),
                                         flags=cv2.INTER_CUBIC,
                                         borderMode=cv2.BORDER_REPLICATE)

        pcb_mask_rotated = cv2.warpAffine(pcb_only_mask[y:y+h, x:x+w], M, (w_crop, h_crop),
                                          flags=cv2.INTER_NEAREST,
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        ys, xs = np.where(pcb_mask_rotated > 0)
        if ys.size == 0 or xs.size == 0:
            pcb_final_crop_bgr = pcb_rotated_bgr
        else:
            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()
            pcb_final_crop_bgr = pcb_rotated_bgr[y_min:y_max, x_min:x_max]

        self.last_pcb = pcb_final_crop_bgr
        return pcb_final_crop_bgr

    def pcb_mask_and_threshold(self, pcb_img_bgr=None, visualize=False):
        """
        Input: pcb_img_bgr (if None, use last_pcb)
        Return: binary mask (0/255) foreground = non-green
        """
        if pcb_img_bgr is None:
            pcb_img_bgr = getattr(self, "last_pcb", None)
            if pcb_img_bgr is None:
                raise RuntimeError("No pcb image provided and no previous pcb available.")

        hsv = cv2.cvtColor(pcb_img_bgr, cv2.COLOR_BGR2HSV)
        masks = []
        for lower, upper in self.color_ranges:
            masks.append(cv2.inRange(hsv, lower, upper))
        mask_green = masks[0]
        for m in masks[1:]:
            mask_green = cv2.bitwise_or(mask_green, m)

        mask = cv2.bitwise_not(mask_green)

        k = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)

        cnts, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < 10:
                cv2.drawContours(mask, [c], -1, 0, -1)

        self.last_mask = mask
        return mask