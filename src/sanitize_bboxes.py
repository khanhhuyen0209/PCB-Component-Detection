def sanitize_bbox(exterior, w, h):
    (x1, y1), (x2, y2) = exterior
    x_min = max(0, min(x1, x2))
    y_min = max(0, min(y1, y2))
    x_max = min(w, max(x1, x2))
    y_max = min(h, max(y1, y2))
    return x_min, y_min, x_max, y_max
