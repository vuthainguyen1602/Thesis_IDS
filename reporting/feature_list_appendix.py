"""Write the thesis appendix listing the 77 features and the SHAP Top-30.

Sources (all committed):
  jetson/model/anomaly_feature_columns.json  -- the 77 non-leaky numeric features,
                                               in dataset column order (the gate
                                               uses all of them)
  results/ml_06_feature_selection_shap/shap_feature_importance.csv
                                             -- mean |SHAP| ranking; the first 30
                                               rows are the deployed feature set
                                               (jetson/model/feature_columns.json)
Output: thesis/chapters/appendix_features.tex
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
feats = json.load(open(os.path.join(ROOT, "jetson/model/anomaly_feature_columns.json")))
shap = list(csv.DictReader(open(os.path.join(
    ROOT, "results/ml_06_feature_selection_shap/shap_feature_importance.csv"))))
top30 = [r["feature"] for r in shap[:30]]
deployed = json.load(open(os.path.join(ROOT, "jetson/model/feature_columns.json")))
assert len(feats) == 77 and len(set(feats)) == 77
assert top30 == deployed, "SHAP Top-30 differs from the deployed feature list"
rank = {f: i + 1 for i, f in enumerate(top30)}


def tt(name):
    return "\\texttt{" + name.replace("_", "\\_") + "}"


def cell(i):
    if i >= len(feats):
        return "& &"
    f = feats[i]
    return f"{i + 1} & {tt(f)} & {rank.get(f, '')}"


half = (len(feats) + 1) // 2
rows = [f"{cell(i)} & {cell(i + half)} \\\\" for i in range(half)]

out = [r"""\chapter[\texorpdfstring{\MakeUppercase{Danh sách đặc trưng}}{Danh sách đặc trưng}]{Danh sách đặc trưng}
\label{app:features}
\begingroup\sloppy
Luận văn dùng bản \textbf{MachineLearningCSV} của CICIDS2017: 8 tệp \texttt{*.pcap\_ISCX.csv}, mỗi tệp gồm 78 cột đặc trưng số và 1 cột nhãn (\texttt{Label}). Bản này không có các cột định danh luồng (\texttt{Flow ID}, địa chỉ IP nguồn/đích, cổng nguồn, \texttt{Protocol}, \texttt{Timestamp}). Các cột đó chỉ có trong bản \textbf{GeneratedLabelledFlows} (TrafficLabelling). Sau khi loại cột rò rỉ \texttt{destination\_port}, còn đúng 77 đặc trưng số, liệt kê ở Bảng~\ref{tab:app_features} theo thứ tự cột trong tệp, với tên đã chuẩn hóa (chữ thường, khoảng trắng thay bằng dấu gạch dưới). Tệp gốc có hai cột cùng tên \texttt{Fwd Header Length}, nên Spark tự thêm hậu tố theo vị trí cột (\texttt{fwd\_header\_length34} và \texttt{fwd\_header\_length55}), và cả hai được giữ lại. Cổng lọc autoencoder dùng toàn bộ 77 đặc trưng này. Cột ``SHAP'' ghi hạng của đặc trưng trong SHAP Top-30 (để trống nếu không thuộc Top-30).\par\endgroup

\begingroup
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{longtable}{@{}r l c @{\hspace{8pt}} r l c@{}}
\caption{Danh sách 77 đặc trưng số sau khi loại \texttt{destination\_port}}\label{tab:app_features}\\
\toprule
\textbf{STT} & \textbf{Đặc trưng} & \textbf{SHAP} & \textbf{STT} & \textbf{Đặc trưng} & \textbf{SHAP} \\ \midrule
\endfirsthead
\toprule
\textbf{STT} & \textbf{Đặc trưng} & \textbf{SHAP} & \textbf{STT} & \textbf{Đặc trưng} & \textbf{SHAP} \\ \midrule
\endhead
"""]
out += rows
out.append(r"""\bottomrule
\end{longtable}
\endgroup

Bảng~\ref{tab:app_shap30} liệt kê 30 đặc trưng của tập SHAP Top-30 theo thứ tự giá trị trung bình tuyệt đối SHAP giảm dần, tính trên mô hình \ac{xgb} huấn luyện với 77 đặc trưng (Chương~\ref{c:thucnghiemdanhgia}). Đây cũng chính là vector đầu vào của bộ phân loại Random Forest triển khai trên Jetson~\#2.

\begingroup
\footnotesize
\begin{longtable}{@{}r l r@{}}
\caption{Tập SHAP Top-30 (xếp theo trung bình $|$SHAP$|$ giảm dần)}\label{tab:app_shap30}\\
\toprule
\textbf{Hạng} & \textbf{Đặc trưng} & \textbf{Trung bình $|$SHAP$|$} \\ \midrule
\endfirsthead
\toprule
\textbf{Hạng} & \textbf{Đặc trưng} & \textbf{Trung bình $|$SHAP$|$} \\ \midrule
\endhead
""")


def fmt(v):
    return f"{float(v):.4f}".replace(".", "{,}")


for i, r in enumerate(shap[:30]):
    out.append(f"{i + 1} & {tt(r['feature'])} & {fmt(r['shap_importance'])} \\\\")
out.append("\\bottomrule\n\\end{longtable}\n\\endgroup\n")

path = os.path.join(ROOT, "thesis", "chapters", "appendix_features.tex")
open(path, "w", encoding="utf8").write("\n".join(out))
print("wrote", path)
