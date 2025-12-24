import cv2
import numpy as np
import yaml
import os
from math import pi

class CandidateDetector:
    """
    Candidate detector class wrapping detection parameters and methods.
    Config may be loaded from bbox.yaml or provided as kwargs.
    """
    def __init__(self, bbox_yaml="bbox.yaml", **overrides):
        self.bbox_yaml = bbox_yaml
        self.cfg = self._load_bbox_config(bbox_yaml)
        # apply overrides
        self.cfg.update(overrides or {})
        # cache last results
        self.last_components = None
        self.last_vis = None
        self.last_mask = None

    def _load_bbox_config(self, path):
        if not os.path.exists(path):
            return {}
        with open(path, "r") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg

    @staticmethod
    def compute_edge_density(crop_gray):
        edges = cv2.Canny(crop_gray, 50, 150)
        return edges.sum() / 255.0 / max(1, crop_gray.size)

    @staticmethod
    def _iou(a, b):
        xa,ya,wa,ha = a; xb,yb,wb,hb = b
        xa2,ya2 = xa+wa, ya+ha
        xb2,yb2 = xb+wb, yb+hb
        xi1, yi1 = max(xa, xb), max(ya, yb)
        xi2, yi2 = min(xa2, xb2), min(ya2, yb2)
        wi = max(0, xi2 - xi1); hi = max(0, yi2 - yi1)
        inter = wi * hi
        union = wa*ha + wb*hb - inter
        return inter / union if union > 0 else 0

    def _nms_keep(self, cands, iou_thresh=0.3):
        cands = sorted(cands, key=lambda x: x.get('score', 0.0), reverse=True)
        keep = []
        for c in cands:
            overl = False
            for k in keep:
                if self._iou(c['bbox'], k['bbox']) > iou_thresh:
                    overl = True
                    break
            if not overl:
                keep.append(c)
        return keep

    def detect(self, pcb_bgr, pcb_th=None, visualize=True, **kwargs):
        """
        Run detection. Extra params override cfg.
        Returns: (components, vis_img, pcb_th_used)
        """
        # merge params: function defaults <- yaml cfg <- kwargs
        params = dict(
            min_area=800,
            max_area=None,
            min_height=20,
            aspect_ratio_min=0.3,
            aspect_ratio_max=6.0,
            solidity_min=0.2,
            extent_min=0.15,
            edge_density_min=0.005,
            color_std_min=10.0,
            merge_iou_thresh=0.25,
        )
        params.update(self.cfg)
        params.update(kwargs)

        img = pcb_bgr.copy()
        h_img, w_img = img.shape[:2]
        max_area = params["max_area"] or (h_img * w_img * 0.9)

        if pcb_th is None:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lower1 = np.array([35, 60, 30]); upper1 = np.array([85, 255, 255])
            lower2 = np.array([20, 50, 40]); upper2 = np.array([45, 255, 255])
            lower3 = np.array([20, 10, 160]); upper3 = np.array([85, 120, 255])
            m1 = cv2.inRange(hsv, lower1, upper1)
            m2 = cv2.inRange(hsv, lower2, upper2)
            m3 = cv2.inRange(hsv, lower3, upper3)
            mask_green = cv2.bitwise_or(m1, cv2.bitwise_or(m2, m3))
            mask = cv2.bitwise_not(mask_green)
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
            gray = cv2.cvtColor(cv2.bitwise_and(img, img, mask=mask), cv2.COLOR_BGR2GRAY)
            pcb_th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                           cv2.THRESH_BINARY_INV, 35, 10)
        else:
            pcb_th = pcb_th.copy()

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
        pcb_th = cv2.morphologyEx(pcb_th, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(pcb_th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < params["min_area"] or area > max_area:
                continue

            x,y,w,h = cv2.boundingRect(cnt)
            if h < params["min_height"]:
                continue

            ar = float(w) / float(h) if h>0 else 0
            if ar < params["aspect_ratio_min"] or ar > params["aspect_ratio_max"]:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull) if len(hull) >= 3 else 0
            solidity = float(area) / hull_area if hull_area > 0 else 0
            extent = float(area) / (w*h) if (w*h) > 0 else 0
            perim = cv2.arcLength(cnt, True)
            circularity = 4*pi*area/(perim*perim) if perim > 0 else 0

            pad = 4
            x0 = max(0, x-pad); y0 = max(0, y-pad)
            x1 = min(w_img, x+w+pad); y1 = min(h_img, y+h+pad)
            crop = img[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            edge_density = self.compute_edge_density(crop_gray)
            mean_color = crop.mean(axis=(0,1))
            color_std = crop.std(axis=(0,1)).mean()

            score = 0.0
            score += 0.7 * (min(1.0, (color_std / (params["color_std_min"] + 1e-9))))
            score += 0.5 * (min(1.0, edge_density / (params["edge_density_min"] + 1e-9)))
            score += 0.3 * (min(1.0, (solidity / (params["solidity_min"] + 1e-9))))
            score += 0.2 * min(1.0, extent / (params["extent_min"] + 1e-9))
            score += 0.1 * min(1.0, circularity / 0.1)

            if solidity < params["solidity_min"]:
                continue
            if extent < params["extent_min"]:
                continue
            if edge_density < params["edge_density_min"] and color_std < params["color_std_min"]:
                continue

            rot_rect = cv2.minAreaRect(cnt)
            box = cv2.boxPoints(rot_rect).astype(int)
            M = cv2.moments(cnt)
            if M['m00'] != 0:
                cx = int(M['m10']/M['m00']); cy = int(M['m01']/M['m00'])
            else:
                cx,cy = x + w//2, y + h//2

            candidates.append({
                'bbox': (x,y,w,h),
                'rot_rect': rot_rect,
                'box_pts': box,
                'area': area,
                'solidity': solidity,
                'extent': extent,
                'circularity': circularity,
                'edge_density': edge_density,
                'color_std': color_std,
                'centroid': (cx,cy),
                'score': float(score)
            })

        kept = self._nms_keep(candidates, iou_thresh=params["merge_iou_thresh"])

        vis = img.copy()
        if visualize:
            for i,c in enumerate(kept):
                box = c['box_pts']
                cv2.drawContours(vis, [box], 0, (0,255,0), 2)
                x,y,w,h = c['bbox']
                cv2.rectangle(vis, (x,y), (x+w, y+h), (255,0,0), 1)
                cx,cy = c['centroid']
                cv2.putText(vis, f"{i}:{int(c['score']*100)}", (x, y-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
                txt = f"A{int(c['area'])} S{c['solidity']:.2f} E{c['edge_density']:.3f}"
                cv2.putText(vis, txt, (x, y+h+12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,0), 1)

        self.last_components = kept
        self.last_vis = vis
        self.last_mask = pcb_th
        return kept, vis, pcb_th

    def save_component_crops(self, pcb_bgr, components=None, out_dir="component_crops", pad=8):
        os.makedirs(out_dir, exist_ok=True)
        saved = []
        if components is None:
            components = self.last_components or []
        h_img, w_img = pcb_bgr.shape[:2]
        for i,c in enumerate(components):
            x,y,w,h = c['bbox']
            x0 = max(0, x-pad); y0 = max(0, y-pad)
            x1 = min(w_img, x+w+pad); y1 = min(h_img, y+h+pad)
            crop = pcb_bgr[y0:y1, x0:x1]
            fname = os.path.join(out_dir, f"comp_{i:03d}_a{int(c['area'])}.png")
            cv2.imwrite(fname, crop)
            saved.append({'path': fname, 'bbox': c['bbox'], 'area': c['area'], 'score': c['score']})
        return saved