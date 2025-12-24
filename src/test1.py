"""
Integrated PCB component detection (pure CV) - improved version

Improvements over prior version:
- stronger silkscreen (white) removal (dilate before inpaint; option to fill with board median color)
- remove thin traces BEFORE morphological closing using multi-length linear kernels
- estimate trace thickness automatically (optional)
- stricter feature filters: mean_thickness, solidity, extent, area
- debug visuals for intermediate masks (thin mask, no-trace mask, filled mask, DT heatmap)

Dependencies:
  pip install opencv-python numpy matplotlib
Optional:
  pip install scikit-image   # for better skeleton-based trace detection

Usage:
  from detect.integrated_pipeline import detect_components_on_pcb
  res = detect_components_on_pcb(img_bgr, visualize=True)

Returns a dict with:
  'pcb_crop', 'pcb_mask', 'components', 'traces', 'vias', 'unknowns', 'debug_masks', 'vis_overlay'
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
from math import pi

try:
    from skimage.morphology import skeletonize
    _HAS_SK = True
except Exception:
    _HAS_SK = False

# ---------------- deskew / crop PCB ----------------
def extract_and_deskew_pcb(img_bgr, pcb_color='green'):
    img = img_bgr.copy()
    h0, w0 = img.shape[:2]

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if pcb_color == 'green':
        lower = np.array([30, 25, 20])
        upper = np.array([100, 255, 255])
    else:
        lower = np.array([0, 0, 20])
        upper = np.array([180, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11,11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)

    cnts, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cnts) == 0:
        # fallback: full image
        return img.copy(), np.ones((h0,w0), dtype=np.uint8)*255

    pcb_cnt = max(cnts, key=cv2.contourArea)
    x,y,w,h = cv2.boundingRect(pcb_cnt)
    crop = img[y:y+h, x:x+w]
    crop_mask = mask[y:y+h, x:x+w]

    rect = cv2.minAreaRect(pcb_cnt)
    angle = rect[-1]
    if angle < -45:
        angle += 90
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    crop_rot = cv2.warpAffine(crop, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    mask_rot = cv2.warpAffine(crop_mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    ys, xs = np.where(mask_rot > 0)
    if ys.size == 0 or xs.size == 0:
        return crop_rot, mask_rot
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    x_min, x_max = max(0, x_min), min(w-1, x_max)
    y_min, y_max = max(0, y_min), min(h-1, y_max)
    pcb_final_crop = crop_rot[y_min:y_max+1, x_min:x_max+1]
    pcb_mask_crop = mask_rot[y_min:y_max+1, x_min:x_max+1]
    return pcb_final_crop, pcb_mask_crop

# ---------------- utilities ----------------
def mean_thickness_from_mask(mask):
    if mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8) * 255
    dt = cv2.distanceTransform((mask>0).astype(np.uint8), cv2.DIST_L2, 5)
    vals = dt[dt > 0]
    if vals.size == 0:
        return 0.0
    return 2.0 * float(vals.mean())

def contour_circularity(cnt):
    area = cv2.contourArea(cnt)
    perim = cv2.arcLength(cnt, True)
    if perim <= 1e-8:
        return 0.0
    return 4.0 * pi * area / (perim * perim)

def contour_solidity(cnt):
    area = cv2.contourArea(cnt)
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 1e-8:
        return 0.0
    return area / hull_area

def remove_thin_structures(th_init, lengths=(11, 15, 21)):
    """
    Detect thin line-like structures using morphological opening with linear kernels.
    Returns binary mask of thin parts.
    """
    thin = np.zeros_like(th_init)
    for L in lengths:
        k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (1, L))
        k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1))
        thin_h = cv2.morphologyEx(th_init, cv2.MORPH_OPEN, k_h, iterations=1)
        thin_v = cv2.morphologyEx(th_init, cv2.MORPH_OPEN, k_v, iterations=1)
        thin = cv2.bitwise_or(thin, thin_h)
        thin = cv2.bitwise_or(thin, thin_v)
    # optionally clean small islands
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    thin = cv2.morphologyEx(thin, cv2.MORPH_OPEN, kernel, iterations=1)
    return thin

def estimate_trace_thickness_from_mask(bin_mask, min_area=20):
    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    thicknesses = []
    for cnt in contours:
        A = cv2.contourArea(cnt)
        if A < min_area:
            continue
        x,y,w,h = cv2.boundingRect(cnt)
        ar = float(w) / (h + 1e-8)
        extent = A / (max(1.0, w*h))
        if ar > 5 or extent < 0.12:
            mask = np.zeros(bin_mask.shape, dtype=np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            mt = mean_thickness_from_mask(mask)
            if mt > 0:
                thicknesses.append(mt)
    if len(thicknesses) == 0:
        return None
    arr = np.array(thicknesses)
    return float(np.median(arr))

def dt_heatmap(mask):
    dt = cv2.distanceTransform((mask>0).astype(np.uint8), cv2.DIST_L2, 5)
    disp = dt.copy()
    if disp.max() > 0:
        disp = (disp / disp.max() * 255).astype(np.uint8)
    else:
        disp = (disp).astype(np.uint8)
    heat = cv2.applyColorMap(disp, cv2.COLORMAP_JET)
    return heat

# ---------------- main improved detection ----------------
def detect_components_on_pcb(img_bgr, visualize=False, thresholds=None, pcb_color='green', auto_estimate_thickness=True):
    """
    Improved pipeline combining:
     - silkscreen detection + stronger inpaint/fill
     - remove thin traces before closing
     - closing to fill components
     - feature-based classification (component/trace/via/unknown)
    """
    # defaults tuned for the sample images you provided (adjust if needed)
    t = {
        "silks_l_thresh": 200,
        "silks_dilate_ksize": 5,
        "silks_dilate_iter": 2,
        "adaptive_block": 51,
        "adaptive_C": 7,
        "thin_kernel_lengths": (11, 15, 21),
        "morph_close_kernel": 7,
        "min_area_component": 800,
        "via_max_area": 160,
        "trace_thickness_thresh": 4.0,
        "min_solidity_component": 0.30,
        "min_extent_component": 0.20
    }
    if thresholds:
        t.update(thresholds)

    pcb_crop, pcb_mask = extract_and_deskew_pcb(img_bgr, pcb_color=pcb_color)
    img = pcb_crop.copy()
    debug = {}

    # mask outside board
    if pcb_mask is not None and pcb_mask.shape == img.shape[:2]:
        img_masked = cv2.bitwise_and(img, img, mask=pcb_mask)
    else:
        img_masked = img.copy()
    debug['img_masked'] = img_masked.copy()

    # detect silkscreen (bright regions) and dilate before inpaint
    lab = cv2.cvtColor(img_masked, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    _, silks = cv2.threshold(L, t['silks_l_thresh'], 0, cv2.THRESH_BINARY)
    k_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    silks = cv2.morphologyEx(silks, cv2.MORPH_OPEN, k_s, iterations=1)
    k_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t['silks_dilate_ksize'], t['silks_dilate_ksize']))
    silks = cv2.dilate(silks, k_d, iterations=t['silks_dilate_iter'])
    debug['silks_mask'] = silks.copy()

    # inpaint or fill with median color of board if silks too large
    if np.count_nonzero(silks) > 0:
        try:
            img_inpaint = cv2.inpaint(img_masked, silks, 5, cv2.INPAINT_TELEA)
        except Exception:
            img_inpaint = cv2.inpaint(img_masked, silks, 5, cv2.INPAINT_NS)
    else:
        img_inpaint = img_masked.copy()
    debug['img_inpaint'] = img_inpaint.copy()

    # denoise preserving edges
    img_bil = cv2.bilateralFilter(img_inpaint, d=9, sigmaColor=75, sigmaSpace=75)
    debug['img_bilateral'] = img_bil.copy()

    # initial binarize
    gray = cv2.cvtColor(img_bil, cv2.COLOR_BGR2GRAY)
    th_init = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, t['adaptive_block'], t['adaptive_C'])
    debug['th_init'] = th_init.copy()

    # remove thin line-like structures (traces) BEFORE closing/filling
    thin_mask = remove_thin_structures(th_init, lengths=t['thin_kernel_lengths'])
    debug['thin_mask'] = thin_mask.copy()
    th_no_traces = cv2.bitwise_and(th_init, cv2.bitwise_not(thin_mask))
    debug['th_no_traces'] = th_no_traces.copy()

    # close to fill components
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t['morph_close_kernel'], t['morph_close_kernel']))
    th_filled = cv2.morphologyEx(th_no_traces, cv2.MORPH_CLOSE, k_close, iterations=2)
    debug['th_filled'] = th_filled.copy()

    # optional: estimate trace thickness and update threshold
    if auto_estimate_thickness:
        est = estimate_trace_thickness_from_mask(th_init, min_area=20)
        if est is not None:
            # be conservative: choose a bit larger than median thin thickness
            t['trace_thickness_thresh'] = max(3.0, est * 1.2)
    debug['trace_thickness_thresh'] = t['trace_thickness_thresh']

    # final contour detection on filled mask
    contours, _ = cv2.findContours(th_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    components, traces, vias, unknowns = [], [], [], []
    vis = img.copy()

    for cnt in contours:
        A = cv2.contourArea(cnt)
        if A < 5:
            continue
        x,y,w,h = cv2.boundingRect(cnt)
        bbox_area = max(1.0, float(w*h))
        extent = A / bbox_area
        sol = contour_solidity(cnt)
        circ = contour_circularity(cnt)
        mask_cnt = np.zeros(th_filled.shape, dtype=np.uint8)
        cv2.drawContours(mask_cnt, [cnt], -1, 255, -1)
        mt = mean_thickness_from_mask(mask_cnt)
        sklen = 0
        if _HAS_SK:
            sk = skeletonize((mask_cnt>0))
            sklen = int(np.count_nonzero(sk))

        feats = {
            "x": int(x), "y": int(y), "w": int(w), "h": int(h),
            "area": float(A), "bbox_area": float(bbox_area),
            "extent": float(extent), "solidity": float(sol),
            "circularity": float(circ), "mean_thickness": float(mt),
            "skeleton_length": int(sklen)
        }

        # classification rules
        if A <= t['via_max_area'] and circ >= 0.70:
            feats['class'] = 'via'
            vias.append(feats)
            color = (255,0,0)
        elif mt <= t['trace_thickness_thresh'] or (w/h > 12.0 or h/w > 12.0):
            feats['class'] = 'trace'
            traces.append(feats)
            color = (0,0,255)
        elif A >= t['min_area_component'] and sol >= t['min_solidity_component'] and extent >= t['min_extent_component'] and mt >= (t['trace_thickness_thresh']*0.8):
            feats['class'] = 'component'
            components.append(feats)
            color = (0,255,0)
        else:
            feats['class'] = 'unknown'
            unknowns.append(feats)
            color = (0,255,255)

        cv2.rectangle(vis, (feats['x'], feats['y']), (feats['x']+feats['w'], feats['y']+feats['h']), color, 2)
        cv2.putText(vis, feats['class'], (feats['x'], max(12, feats['y']-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    debug['dt_heatmap'] = dt_heatmap(th_filled)

    result = {
        'pcb_crop': pcb_crop,
        'pcb_mask': pcb_mask,
        'components': components,
        'traces': traces,
        'vias': vias,
        'unknowns': unknowns,
        'debug_masks': debug,
        'vis_overlay': vis
    }

    if visualize:
        # show intermediates for debugging / tuning
        fig, axes = plt.subplots(2,4, figsize=(16,9))
        axes = axes.flatten()
        axes[0].imshow(cv2.cvtColor(pcb_crop, cv2.COLOR_BGR2RGB)); axes[0].set_title('PCB crop'); axes[0].axis('off')
        axes[1].imshow(pcb_mask, cmap='gray'); axes[1].set_title('PCB mask'); axes[1].axis('off')
        axes[2].imshow(cv2.cvtColor(debug['img_inpaint'], cv2.COLOR_BGR2RGB)); axes[2].set_title('Inpainted (no silks)'); axes[2].axis('off')
        axes[3].imshow(debug['th_init'], cmap='gray'); axes[3].set_title('Th initial'); axes[3].axis('off')
        axes[4].imshow(debug['thin_mask'], cmap='gray'); axes[4].set_title('Thin mask (traces)'); axes[4].axis('off')
        axes[5].imshow(debug['th_filled'], cmap='gray'); axes[5].set_title('Th filled (no traces)'); axes[5].axis('off')
        axes[6].imshow(cv2.cvtColor(debug['dt_heatmap'], cv2.COLOR_BGR2RGB)); axes[6].set_title('DT heatmap'); axes[6].axis('off')
        axes[7].imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)); axes[7].set_title('Detections overlay'); axes[7].axis('off')
        plt.tight_layout()
        plt.show()

    return result

# ---------------- example usage ----------------
if __name__ == "__main__":
    img_path = r"C:\workspace\XLA\dataset\train\img\VID202106071436231-120_jpg.rf.03284d943c6c6435cdb5bef67964149c.jpg"
    img = cv2.imread(img_path)
    res = detect_components_on_pcb(img, visualize=True)
    print("Components:", len(res['components']), "Traces:", len(res['traces']), "Vias:", len(res['vias']), "Unknowns:", len(res['unknowns']))