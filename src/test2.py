import cv2
import numpy as np
import matplotlib.pyplot as plt
import imutils
from imutils import contours, perspective   
import math
from math import pi
import os

def ensure_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
def extract_and_deskew_pcb(img, visualize=False):
    """
    Input:
        img: input image (BGR)
        visualize: nếu True sẽ hiển thị các bước trung gian
    Output:
        pcb_final_crop: PCB đã cắt và xoay thẳng góc, chỉ giữ phần PCB
    """
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # --- Step 1: Chuyển sang HSV và tạo mask PCB ---
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = (10, 10, 10)
    upper = (255, 255, 255)
    pcb_mask = cv2.inRange(hsv, lower, upper)

    # Tìm contour lớn nhất (giả sử là PCB)
    contours, _ = cv2.findContours(pcb_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pcb_contour = max(contours, key=cv2.contourArea)

    # --- Step 2: Tạo mask PCB lớn nhất ---
    pcb_only_mask = np.zeros_like(pcb_mask)
    cv2.drawContours(pcb_only_mask, [pcb_contour], -1, 255, -1)

    # --- Step 3: Cắt bounding box PCB tạm thời ---
    x, y, w, h = cv2.boundingRect(pcb_contour)
    pcb_crop = cv2.bitwise_and(img_rgb[y:y+h, x:x+w], 
                               img_rgb[y:y+h, x:x+w], mask=pcb_only_mask[y:y+h, x:x+w])

    # --- Step 4: Deskew PCB bằng minAreaRect ---
    rect = cv2.minAreaRect(pcb_contour)
    angle = rect[-1]
    if angle < -45:
        angle += 90

    # Center và ma trận xoay
    (h_crop, w_crop) = pcb_crop.shape[:2]
    center = (w_crop // 2, h_crop // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    pcb_rotated_rgb = cv2.warpAffine(pcb_crop, M, (w_crop, h_crop),
                                     flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)

    # --- Deskew mask ---
    pcb_mask_rotated = cv2.warpAffine(pcb_only_mask[y:y+h, x:x+w], M, (w_crop, h_crop),
                                      flags=cv2.INTER_NEAREST,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # --- Crop chỉ phần PCB thực sự ---
    ys, xs = np.where(pcb_mask_rotated > 0)
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    pcb_final_crop = pcb_rotated_rgb[y_min:y_max, x_min:x_max]

    if visualize:
        plt.figure(figsize=(15,5))
        plt.subplot(1,3,1)
        plt.imshow(pcb_crop)
        plt.title("Cropped PCB (tạm)")
        plt.axis("off")

        plt.subplot(1,3,2)
        plt.imshow(pcb_rotated_rgb)
        plt.title("Deskewed PCB")
        plt.axis("off")

        plt.subplot(1,3,3)
        plt.imshow(pcb_final_crop)
        plt.title("Deskewed PCB Final")
        plt.axis("off")
        plt.show()

    return pcb_final_crop

def pcb_mask_and_threshold(pcb_img, visualize=False):
    hsv = cv2.cvtColor(pcb_img, cv2.COLOR_BGR2HSV)
    # lọc bỏ nền xanh pcb:
    # strong green
    lower1 = np.array([15, 30, 20])
    upper1 = np.array([99, 255, 255])
    m1 = cv2.inRange(hsv, lower1, upper1)

    # yellowish-green
    lower2 = np.array([35, 55, 45])
    upper2 = np.array([25, 255, 255])
    m2 = cv2.inRange(hsv, lower2, upper2)

    #pale/near-white green (low saturation, bright)
    lower3 = np.array([20, 10, 170])
    upper3 = np.array([95, 130, 255])
    m3 = cv2.inRange(hsv, lower3, upper3)
    mask1 = cv2.bitwise_or(m1, cv2.bitwise_or(m2, m3))
    mask = cv2.bitwise_not(mask1)

    # làm sạch mask
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    pcb_img = cv2.bitwise_and(pcb_img, pcb_img, mask=mask)
    
    # chuyển sang ảnh xám và ngưỡng
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) < 10:  # threshold nhỏ để loại noise
            cv2.drawContours(mask, [c], -1, 0, -1)

    if visualize:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8,4))
        plt.subplot(1,2,1); plt.title("mask"); plt.imshow(mask, cmap='gray'); plt.axis('off')
        plt.subplot(1,2,2); plt.title("masked img"); plt.imshow(cv2.cvtColor(cv2.bitwise_and(pcb_img, pcb_img, mask=mask), cv2.COLOR_BGR2RGB)); plt.axis('off')
        plt.show()
        

    return mask

def ensure_bgr_from_rgb_if_needed(img):
    """Nếu ảnh có nhiều khả năng là RGB (từ matplotlib), chuyển về BGR.
    Nếu ảnh đã BGR thì trả lại nguyên."""
    # heuristic: assume if mean red channel noticeably different than blue -> possibly RGB
    if img is None:
        return None
    if img.shape[2] == 3:
        # no robust auto-detect — caller should know; keep safe: assume RGB if values look like 0-255 normal
        # We'll not auto-convert to avoid double-conversion; caller should call cv2.cvtColor(...) if needed.
        return img
    return img

def compute_edge_density(crop_gray):
    edges = cv2.Canny(crop_gray, 50, 150)
    return edges.sum() / 255.0 / max(1, crop_gray.size)

def iou(a, b):
    xa,ya,wa,ha = a; xb,yb,wb,hb = b
    xa2,ya2 = xa+wa, ya+ha
    xb2,yb2 = xb+wb, yb+hb
    xi1, yi1 = max(xa, xb), max(ya, yb)
    xi2, yi2 = min(xa2, xb2), min(ya2, yb2)
    wi = max(0, xi2 - xi1); hi = max(0, yi2 - yi1)
    inter = wi * hi
    union = wa*ha + wb*hb - inter
    return inter / union if union > 0 else 0

def nms_keep(cands, iou_thresh=0.3):
    cands = sorted(cands, key=lambda x: x['score'], reverse=True)
    keep = []
    for c in cands:
        overl = False
        for k in keep:
            if iou(c['bbox'], k['bbox']) > iou_thresh:
                overl = True
                break
        if not overl:
            keep.append(c)
    return keep

def detect_components_large(pcb_bgr,
                            pcb_th=None,
                            visualize=True,
                            min_area=800,
                            max_area=None,
                            min_height=20,
                            aspect_ratio_min=0.3,
                            aspect_ratio_max=6.0,
                            solidity_min=0.2,
                            extent_min=0.15,
                            edge_density_min=0.005,
                            color_std_min=10.0,
                            merge_iou_thresh=0.25):
    """
    Phát hiện component lớn/“cao” trên PCB bằng contour + feature filtering.
    Trả về danh sách components (bbox, rot_rect, features) và ảnh visual.
    """
    img = pcb_bgr.copy()
    h_img, w_img = img.shape[:2]
    if max_area is None:
        max_area = h_img * w_img * 0.9

    # If no threshold provided, build a mask that removes green PCB background (as before)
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

    # Slight close to join parts of the same component
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    pcb_th = cv2.morphologyEx(pcb_th, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(pcb_th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        x,y,w,h = cv2.boundingRect(cnt)
        if h < min_height:
            continue

        ar = float(w) / float(h) if h>0 else 0
        if ar < aspect_ratio_min or ar > aspect_ratio_max:
            # Tuy nhiên, với một số component rất dài, bạn có thể tăng aspect_ratio_max
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull) if len(hull) >= 3 else 0
        solidity = float(area) / hull_area if hull_area > 0 else 0
        extent = float(area) / (w*h) if (w*h) > 0 else 0
        perim = cv2.arcLength(cnt, True)
        circularity = 4*pi*area/(perim*perim) if perim > 0 else 0

        # crop tight region to compute edge density, mean color and color std
        pad = 4
        x0 = max(0, x-pad); y0 = max(0, y-pad)
        x1 = min(w_img, x+w+pad); y1 = min(h_img, y+h+pad)
        crop = img[y0:y1, x0:x1]
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edge_density = compute_edge_density(crop_gray)
        mean_color = crop.mean(axis=(0,1))  # BGR mean
        color_std = crop.std(axis=(0,1)).mean()

        # heuristics to separate printed small text/pads vs real 3D component:
        # - real components often have higher color variance, higher edge density, larger solidity/extent possibly.
        # We'll compute a simple score combining features and filter by thresholds too.
        score = 0.0
        # add normalized contributions (weights can be tuned)
        score += 0.7 * (min(1.0, (color_std / (color_std_min + 1e-9))))
        score += 0.5 * (min(1.0, edge_density / (edge_density_min + 1e-9)))
        score += 0.3 * (min(1.0, (solidity / (solidity_min + 1e-9))))
        # extent and circularity add small bonus
        score += 0.2 * min(1.0, extent / (extent_min + 1e-9))
        score += 0.1 * min(1.0, circularity / 0.1)

        # Basic threshold filters
        if solidity < solidity_min:
            continue
        if extent < extent_min:
            # small strokes or text often have very low extent
            continue
        if edge_density < edge_density_min and color_std < color_std_min:
            # both too smooth/low texture -> likely not a bulky component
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
            'score': score
        })

    # NMS by score to remove overlapping detections
    kept = nms_keep(candidates, iou_thresh=merge_iou_thresh)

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
            # small overlay of features
            txt = f"A{int(c['area'])} S{c['solidity']:.2f} E{c['edge_density']:.3f}"
            cv2.putText(vis, txt, (x, y+h+12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,0), 1)

    return kept, vis, pcb_th

def save_component_crops(pcb_bgr, components, out_dir="component_crops", pad=8):
    os.makedirs(out_dir, exist_ok=True)
    saved = []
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

# Example usage:
impath = r"C:\workspace\XLA\dataset\test\img\VID202106071444271-60_jpg.rf.69d51f8b107b294f457137899bc4f45b.jpg"
img = cv2.imread(impath)    
pcb_crop_rgb = extract_and_deskew_pcb(img, visualize=True)   # trả RGB theo code bạn gửi
pcb_final = pcb_mask_and_threshold(pcb_crop_rgb, visualize=True)  # lấy threshold của PCB

components, vis_img, pcb_th = detect_components_large(
    pcb_bgr=ensure_bgr(pcb_crop_rgb),   # chuyển sang BGR để xử lý
    pcb_th=pcb_final,
    visualize=True)

cv2.imshow("Detected Components", vis_img)
cv2.waitKey(0)


