# PCB-Component-Detection
Dataset: 
train/val/test
+ train => học rule dựa trên các thông kê đặc trưng của từng nhãn
+ val => thử + thay đổi tham số
 (trong đó ann_norm: GT đã chuẩn hóa nhãn, img là ảnh đầu vào, crops là ảnh từng components cắt theo GT để đánh giá kqua)
+ test => chốt acc

config: Các tham số mô hình
+ labels.yaml: chuẩn hóa label
+ color_ranges: lọc nền cho ảnh pcb đã xử lý
+ bbox.yaml: chọn các bbox (candidate) phù hợp
+ threshold.yaml: phân loại các linh kiện
  
notebooks/feature_analysis.ipynb: phân tích dữ liệu bộ train => điều chỉnh các tham số (rule)

scripts: (ko qtrong, xử lý bộ dữ liệu)
+ build_crops.py: crop ảnh
+ data_stats.py: thống kê dữ liệu bộ train
+ normalize_labels: chuẩn hóa nhãn (group cap1-4 => capacitor)
  
src/eval: đánh giá kết quả
src/features: (bỏ qua)
src/preprocess:
+ pcb_preprocess.py:
     1. contour + lọc background trắng/đen
     2. xoay thẳng ảnh xử lý trường hợp lệch góc
     3. cắt lại ảnh sau deskew khít với viền pcb
+ candidates.py:
     1. lọc màu + contour loại nhiễu => để lại component
     2. phát hiện các candidate và vẽ bbox (chưa tune tham số)
src/rules/rule_engine.py: rule phân loại các component học từ bộ train (chưa tune)
src/inference: main1.py 
