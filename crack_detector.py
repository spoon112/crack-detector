# -*- coding: utf-8 -*-
"""
水泥裂缝识别工具（YOLOv8s-seg / ONNX 推理）
--------------------------------------------------
功能：
  * 单张图片识别
  * 批量文件夹识别
  * 输出：裂缝标注图（框 + 半透明掩膜）、二值掩膜图、results.csv 汇总表

运行：
  python crack_detector.py                 # 启动图形界面
  python crack_detector.py --image a.jpg    # 命令行单图识别
  python crack_detector.py --folder imgs    # 命令行批量识别

依赖：onnxruntime, opencv-python, numpy, pillow（tkinter 为 Python 自带）
"""

import os
import sys
import csv
import time
import argparse
import threading
from pathlib import Path

import numpy as np
import cv2

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
CLASS_NAMES = ["crack"]          # 单类别（模型为 crack-seg，num_classes=1）
INPUT_SIZE = 640                 # YOLOv8 默认输入尺寸
MASK_DIM = 32                    # 分割掩膜系数维度
BOX_COLOR = (0, 0, 255)          # 框颜色（BGR 红）
MASK_COLOR = (0, 0, 255)         # 掩膜颜色（BGR 红）
ALPHA = 0.40                     # 掩膜透明度
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------------------
# Unicode 路径安全的图片读写
# （OpenCV 在 Windows 上对中文路径的 imread/imwrite 会乱码或失败，
#   统一改用 numpy + imdecode/imencode 绕开）
# ---------------------------------------------------------------------------
def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite_unicode(path, img, params=None):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        return False
    try:
        buf.tofile(path)
    except OSError:
        return False
    return True


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def resolve_model_path(prefer=None):
    """查找 best.onnx：优先命令行/同目录，其次 PyInstaller 解包目录。"""
    here = os.path.dirname(os.path.abspath(__file__))
    frozen_dir = getattr(sys, "_MEIPASS", None)
    exe_dir = os.path.dirname(os.path.abspath(sys.executable)) if getattr(sys, "frozen", False) else None
    candidates = []
    if prefer:
        candidates.append(prefer)
    for base in (exe_dir, here, frozen_dir):
        if base:
            candidates.append(os.path.join(base, "best.onnx"))
    candidates.append("best.onnx")
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def resolve_output_dir(prefer=None):
    """输出目录：默认在可执行文件/源文件同级 output 目录。"""
    if prefer:
        return prefer
    if getattr(sys, "frozen", False):
        base = os.path.dirname(os.path.abspath(sys.executable))
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "output")


def letterbox(img, new_shape=INPUT_SIZE, color=(114, 114, 114)):
    """等比缩放并填充到 new_shape×new_shape，返回 (图, 缩放比, (左填充, 上填充))。"""
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_w, new_h = max(1, int(round(w * r))), max(1, int(round(h * r)))
    dw = (new_shape - new_w) / 2.0
    dh = (new_shape - new_h) / 2.0
    if (w, h) != (new_w, new_h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def preprocess(img):
    """BGR 原图 -> 归一化 NCHW 输入张量。"""
    img_lb, r, pad = letterbox(img, INPUT_SIZE)
    blob = img_lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(blob), r, pad


def nms(boxes, scores, iou_thres):
    """纯 numpy NMS。boxes: [N,4] xyxy，返回保留下标列表。"""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-16)
        order = rest[iou <= iou_thres]
    return keep


# ---------------------------------------------------------------------------
# ONNX 输出解析与分割后处理
# ---------------------------------------------------------------------------
def split_outputs(outputs):
    """从 ONNX 输出里取出检测张量与 mask 原型张量。

    返回:
        det:   [N, C] 检测结果（C = 4 + nc + 32）
        proto: [32, ph, pw] 掩膜原型（可能为 None）
    """
    det, proto = None, None
    for o in outputs:
        a = np.asarray(o)
        if a.ndim == 4:                       # [1, 32, ph, pw]
            proto = a[0] if a.shape[0] == 1 else a
        elif a.ndim == 3:                     # [1, C, N] 或 [1, N, C]
            b = a[0] if a.shape[0] == 1 else a
            if b.shape[0] < b.shape[1]:       # [C, N] -> 转 [N, C]
                c, d2 = b.shape[0], b.T
            else:
                c, d2 = b.shape[1], b
            if 5 <= c <= 512 and det is None:
                det = d2
    return det, proto


def build_masks(proto, mask_coeffs, boxes_orig, r, pad, orig_shape):
    """依据 mask 原型与系数重建每根裂缝的原图尺寸二值掩膜。"""
    n = len(boxes_orig)
    if proto is None or n == 0 or mask_coeffs.shape[0] == 0:
        return [None] * n
    c, ph, pw = proto.shape
    protos_flat = proto.reshape(c, -1).astype(np.float32)
    logits = mask_coeffs.astype(np.float32) @ protos_flat          # [N, ph*pw]
    probs = 1.0 / (1.0 + np.exp(-logits))                          # sigmoid
    masks_prob = probs.reshape(n, ph, pw)
    h, w = orig_shape[:2]
    pad_x, pad_y = pad
    scale = float(INPUT_SIZE) / float(ph)                          # 640 / 160 = 4
    out = []
    for i in range(n):
        x1, y1, x2, y2 = boxes_orig[i]
        if x2 <= x1 or y2 <= y1:
            out.append(None)
            continue
        # 原图坐标 -> letterbox 坐标 -> 原型坐标
        lx1, ly1 = x1 * r + pad_x, y1 * r + pad_y
        lx2, ly2 = x2 * r + pad_x, y2 * r + pad_y
        px1 = max(0, min(int(np.floor(lx1 / scale)), pw - 1))
        py1 = max(0, min(int(np.floor(ly1 / scale)), ph - 1))
        px2 = max(px1 + 1, min(int(np.ceil(lx2 / scale)), pw))
        py2 = max(py1 + 1, min(int(np.ceil(ly2 / scale)), ph))
        crop = masks_prob[i, py1:py2, px1:px2]
        bw = max(1, int(round(x2 - x1)))
        bh = max(1, int(round(y2 - y1)))
        if crop.size == 0:
            out.append(None)
            continue
        crop = cv2.resize(crop, (bw, bh), interpolation=cv2.INTER_LINEAR)
        binary = (crop > 0.5).astype(np.uint8)
        full = np.zeros((h, w), dtype=np.uint8)
        ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
        ix2, iy2 = min(w, ix1 + bw), min(h, iy1 + bh)
        if ix2 > ix1 and iy2 > iy1:
            full[iy1:iy2, ix1:ix2] = binary[:iy2 - iy1, :ix2 - ix1]
        out.append(full)
    return out


def postprocess(det, proto, r, pad, orig_shape, conf_thres=0.25, iou_thres=0.45):
    """检测输出 -> 原图坐标下的框 / 分数 / 类别 / 掩膜。

    返回: boxes[N,4](xyxy 原图坐标), scores[N], cls_ids[N], masks[N]
    """
    if det is None or det.size == 0:
        return [], [], [], []
    c = det.shape[1]
    nc = c - 4 - MASK_DIM
    if nc < 1:
        raise ValueError("检测输出通道数异常：%d（应为 4 + 类别数 + 32）" % c)

    boxes_cxcywh = det[:, 0:4].astype(np.float32)
    cls_scores = det[:, 4:4 + nc].astype(np.float32)
    mask_coeffs = det[:, 4 + nc:4 + nc + MASK_DIM].astype(np.float32)

    if nc == 1:
        scores = cls_scores[:, 0]
        cls_ids = np.zeros(len(scores), dtype=np.int64)
    else:
        cls_ids = cls_scores.argmax(1)
        scores = cls_scores[np.arange(len(cls_ids)), cls_ids]

    idx = np.where(scores > conf_thres)[0]
    if idx.size == 0:
        return [], [], [], []
    boxes_cxcywh, scores, cls_ids, mask_coeffs = (
        boxes_cxcywh[idx], scores[idx], cls_ids[idx], mask_coeffs[idx])

    # cxcywh -> xyxy（letterbox 坐标）
    xyxy = np.empty_like(boxes_cxcywh)
    xyxy[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0
    xyxy[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0
    xyxy[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2.0
    xyxy[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2.0

    keep = nms(xyxy, scores, iou_thres)
    if not keep:
        return [], [], [], []
    xyxy, scores, cls_ids, mask_coeffs = (
        xyxy[keep], scores[keep], cls_ids[keep], mask_coeffs[keep])

    # letterbox 坐标 -> 原图坐标
    pad_x, pad_y = pad
    boxes_orig = xyxy.copy()
    boxes_orig[:, [0, 2]] = (xyxy[:, [0, 2]] - pad_x) / r
    boxes_orig[:, [1, 3]] = (xyxy[:, [1, 3]] - pad_y) / r
    h, w = orig_shape[:2]
    boxes_orig[:, 0] = np.clip(boxes_orig[:, 0], 0, w)
    boxes_orig[:, 1] = np.clip(boxes_orig[:, 1], 0, h)
    boxes_orig[:, 2] = np.clip(boxes_orig[:, 2], 0, w)
    boxes_orig[:, 3] = np.clip(boxes_orig[:, 3], 0, h)

    masks = build_masks(proto, mask_coeffs, boxes_orig, r, pad, orig_shape)
    return boxes_orig, scores, cls_ids, masks


# ---------------------------------------------------------------------------
# 绘图与保存
# ---------------------------------------------------------------------------
def draw_results(img_bgr, boxes, scores, cls_ids, masks):
    """在原图上绘制半透明掩膜 + 红色框 + 标签。"""
    out = img_bgr.copy()
    if len(boxes) == 0:
        return out
    overlay = out.copy()
    has_mask = False
    for m in masks:
        if m is not None:
            overlay[m > 0] = MASK_COLOR
            has_mask = True
    if has_mask:
        out = cv2.addWeighted(overlay, ALPHA, out, 1.0 - ALPHA, 0)
    for i in range(len(boxes)):
        x1, y1, x2, y2 = [int(v) for v in boxes[i]]
        cls_id = int(cls_ids[i])
        name = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else str(cls_id)
        label = "%s %.2f" % (name, float(scores[i]))
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, 2)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        ty = max(y1, th + 6)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 6, ty + 2), BOX_COLOR, -1)
        cv2.putText(out, label, (x1 + 3, ty - 4), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def merge_masks(masks, shape):
    """把多个实例掩膜合并成一张二值图。"""
    h, w = shape[:2]
    merged = np.zeros((h, w), dtype=np.uint8)
    for m in masks:
        if m is not None:
            merged = np.maximum(merged, m)
    return merged


def save_results(img_bgr, boxes, scores, cls_ids, masks, stem, output_dir):
    """保存标注图与掩膜图，返回 (标注图路径, 掩膜图路径, 面积占比%)。"""
    ann_dir = os.path.join(output_dir, "标注图")
    mask_dir = os.path.join(output_dir, "掩膜图")
    os.makedirs(ann_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    annotated = draw_results(img_bgr, boxes, scores, cls_ids, masks)
    ann_path = os.path.join(ann_dir, stem + "_annotated.jpg")
    imwrite_unicode(ann_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 95])

    merged = merge_masks(masks, img_bgr.shape)
    mask_path = os.path.join(mask_dir, stem + "_mask.png")
    imwrite_unicode(mask_path, merged * 255)

    area_ratio = float(merged.mean()) * 100.0
    return ann_path, mask_path, area_ratio


def summarize(scores, masks, shape):
    """统计裂缝数量 / 平均置信度 / 最大置信度 / 面积占比。"""
    count = len(scores)
    avg_conf = float(np.mean(scores)) if count else 0.0
    max_conf = float(np.max(scores)) if count else 0.0
    merged = merge_masks(masks, shape) if count else np.zeros(shape[:2], np.uint8)
    area_ratio = float(merged.mean()) * 100.0
    return {"count": count, "avg_conf": avg_conf, "max_conf": max_conf, "area_ratio": area_ratio}


# ---------------------------------------------------------------------------
# 推理器
# ---------------------------------------------------------------------------
class CrackDetector:
    """封装 onnxruntime 推理会话。"""

    def __init__(self, model_path, conf=0.25, iou=0.45):
        import onnxruntime as ort
        self.model_path = model_path
        self.conf = float(conf)
        self.iou = float(iou)
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def predict(self, img_bgr):
        blob, r, pad = preprocess(img_bgr)
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        det, proto = split_outputs(outputs)
        boxes, scores, cls_ids, masks = postprocess(
            det, proto, r, pad, img_bgr.shape, self.conf, self.iou)
        return boxes, scores, cls_ids, masks


# ---------------------------------------------------------------------------
# 命令行模式
# ---------------------------------------------------------------------------
CSV_HEADER = ["文件名", "裂缝数量", "平均置信度", "最高置信度", "裂缝面积占比(%)", "标注图", "掩膜图"]


def _write_csv(csv_path, rows):
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        w.writerows(rows)
    return csv_path


def run_cli(args):
    model_path = resolve_model_path(args.model)
    if not model_path:
        print("未找到 best.onnx 模型文件！请先执行导出（见 计划.md 附 A2）。")
        return 2
    output_dir = resolve_output_dir(args.output)
    os.makedirs(output_dir, exist_ok=True)
    detector = CrackDetector(model_path, args.conf, args.iou)
    print("模型: %s" % model_path)
    print("输出: %s" % output_dir)

    if args.image:
        targets = [args.image]
    else:
        folder = args.folder
        targets = []
        for name in sorted(os.listdir(folder)):
            ext = os.path.splitext(name)[1].lower()
            if ext in SUPPORTED_EXTS:
                targets.append(os.path.join(folder, name))
    if not targets:
        print("没有找到可处理的图片。")
        return 1

    rows, t0 = [], time.time()
    for i, path in enumerate(targets, 1):
        img = imread_unicode(path, cv2.IMREAD_COLOR)
        if img is None:
            print("[%d/%d] 跳过（无法读取）: %s" % (i, len(targets), path))
            continue
        boxes, scores, cls_ids, masks = detector.predict(img)
        stem = os.path.splitext(os.path.basename(path))[0]
        ann_path, mask_path, area_ratio = save_results(
            img, boxes, scores, cls_ids, masks, stem, output_dir)
        info = summarize(scores, masks, img.shape)
        rows.append([os.path.basename(path), info["count"],
                     "%.4f" % info["avg_conf"], "%.4f" % info["max_conf"],
                     "%.4f" % info["area_ratio"], ann_path, mask_path])
        print("[%d/%d] %s -> 裂缝 %d 条，最高置信度 %.3f，面积占比 %.3f%%"
              % (i, len(targets), os.path.basename(path), info["count"],
                 info["max_conf"], info["area_ratio"]))

    csv_path = _write_csv(os.path.join(output_dir, "results.csv"), rows)
    print("完成，共 %d 张，耗时 %.1fs；汇总表: %s" % (len(rows), time.time() - t0, csv_path))
    return 0


# ---------------------------------------------------------------------------
# 图形界面
# ---------------------------------------------------------------------------
def launch_gui(model_path):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import Image, ImageTk

    class App:
        def __init__(self, root):
            self.root = root
            self.root.title("水泥裂缝识别")
            self.root.geometry("1180x760")
            self.root.minsize(900, 600)
            self.detector = None
            self.model_path = model_path
            self.image_paths = []          # 待处理图片路径列表
            self.current_bgr = None        # 当前显示的原图
            self.cur_gt = None             # 当前识别结果 (boxes,scores,cls_ids,masks)
            self.tk_img = None
            self.busy = False
            self._build_ui()
            self._load_model()

        # ---------- UI ----------
        def _build_ui(self):
            style = ttk.Style()
            try:
                style.configure(".", font=("Microsoft YaHei UI", 10))
            except Exception:
                pass

            top = ttk.Frame(self.root, padding=(8, 6))
            top.pack(side="top", fill="x")

            self.btn_single = ttk.Button(top, text="选择单张图片", command=self.pick_single)
            self.btn_single.pack(side="left", padx=(0, 6))
            self.btn_batch = ttk.Button(top, text="选择文件夹(批量)", command=self.pick_batch)
            self.btn_batch.pack(side="left", padx=(0, 6))
            self.btn_run = ttk.Button(top, text="开始识别", command=self.start_run)
            self.btn_run.pack(side="left", padx=(0, 6))
            self.btn_open = ttk.Button(top, text="打开输出目录", command=self.open_output)
            self.btn_open.pack(side="left")

            ttk.Label(top, text="  置信度").pack(side="left")
            self.var_conf = tk.StringVar(value="0.25")
            ttk.Entry(top, textvariable=self.var_conf, width=6).pack(side="left", padx=(2, 8))
            ttk.Label(top, text="IoU").pack(side="left")
            self.var_iou = tk.StringVar(value="0.45")
            ttk.Entry(top, textvariable=self.var_iou, width=6).pack(side="left", padx=(2, 8))

            # 图像画布
            body = ttk.Frame(self.root)
            body.pack(side="top", fill="both", expand=True, padx=8, pady=(0, 6))
            self.canvas = tk.Canvas(body, bg="#2b2b2b", highlightthickness=0)
            self.canvas.pack(fill="both", expand=True)
            self.canvas.create_text(400, 200, text="请选择图片或文件夹后点击「开始识别」",
                                    fill="#cccccc", tags="hint")
            self.canvas.bind("<Configure>", lambda e: self._redraw())

            # 底部状态栏
            bottom = ttk.Frame(self.root, padding=(8, 4))
            bottom.pack(side="bottom", fill="x")
            self.progress = ttk.Progressbar(bottom, mode="determinate", length=260)
            self.progress.pack(side="left")
            self.status = tk.StringVar(value="就绪")
            ttk.Label(bottom, textvariable=self.status).pack(side="left", padx=(10, 0))
            self.detail = tk.StringVar(value="")
            ttk.Label(bottom, textvariable=self.detail, foreground="#0a7d00").pack(side="right")

        # ---------- 模型加载 ----------
        def _load_model(self):
            if not self.model_path:
                self._set_status("未找到 best.onnx，请查看「使用说明.md」")
                messagebox.showerror("缺少模型", "未找到 best.onnx 模型文件。\n请按「使用说明.md」先导出模型。")
                return

            def worker():
                try:
                    self.detector = CrackDetector(
                        self.model_path,
                        float(self.var_conf.get() or 0.25),
                        float(self.var_iou.get() or 0.45))
                    self.root.after(0, lambda: self._set_status("模型已加载：" + os.path.basename(self.model_path)))
                except Exception as e:
                    self.root.after(0, lambda: self._set_status("模型加载失败：%s" % e))

            threading.Thread(target=worker, daemon=True).start()

        # ---------- 选择 ----------
        def pick_single(self):
            p = filedialog.askopenfilename(
                title="选择图片",
                filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"), ("所有文件", "*.*")])
            if p:
                self.image_paths = [p]
                self.cur_gt = None
                self.current_bgr = imread_unicode(p, cv2.IMREAD_COLOR)
                self._redraw()
                self._set_status("已选择：" + os.path.basename(p))

        def pick_batch(self):
            d = filedialog.askdirectory(title="选择图片所在文件夹")
            if not d:
                return
            self.image_paths = []
            for name in sorted(os.listdir(d)):
                if os.path.splitext(name)[1].lower() in SUPPORTED_EXTS:
                    self.image_paths.append(os.path.join(d, name))
            if self.image_paths:
                self.current_bgr = imread_unicode(self.image_paths[0], cv2.IMREAD_COLOR)
                self.cur_gt = None
                self._redraw()
                self._set_status("已选择文件夹，共 %d 张图片" % len(self.image_paths))
            else:
                self._set_status("该文件夹内没有支持的图片")

        # ---------- 运行 ----------
        def start_run(self):
            if self.busy:
                return
            if not self.detector:
                messagebox.showwarning("请稍候", "模型尚未加载完成。")
                return
            if not self.image_paths:
                messagebox.showwarning("未选择图片", "请先选择单张图片或文件夹。")
                return
            try:
                conf = float(self.var_conf.get())
                iou = float(self.var_iou.get())
            except ValueError:
                messagebox.showerror("参数错误", "置信度 / IoU 必须是数字。")
                return
            self.detector.conf, self.detector.iou = conf, iou
            self.busy = True
            self.btn_run.configure(state="disabled")
            self.progress.configure(maximum=len(self.image_paths), value=0)
            output_dir = resolve_output_dir()
            os.makedirs(output_dir, exist_ok=True)
            threading.Thread(target=self._run_worker,
                             args=(list(self.image_paths), conf, iou, output_dir),
                             daemon=True).start()

        def _run_worker(self, paths, conf, iou, output_dir):
            rows = []
            total = len(paths)
            t0 = time.time()
            for i, path in enumerate(paths, 1):
                img = imread_unicode(path, cv2.IMREAD_COLOR)
                if img is None:
                    self.root.after(0, lambda i=i: self._set_status("跳过无法读取的图片 (%d/%d)" % (i, total)))
                    continue
                boxes, scores, cls_ids, masks = self.detector.predict(img)
                stem = os.path.splitext(os.path.basename(path))[0]
                ann_path, mask_path, _ = save_results(img, boxes, scores, cls_ids, masks, stem, output_dir)
                info = summarize(scores, masks, img.shape)
                rows.append([os.path.basename(path), info["count"],
                             "%.4f" % info["avg_conf"], "%.4f" % info["max_conf"],
                             "%.4f" % info["area_ratio"], ann_path, mask_path])

                # 更新界面（最后一张或单张时显示）
                if total == 1 or i == total:
                    ann_bgr = imread_unicode(ann_path, cv2.IMREAD_COLOR)
                    self.root.after(0, lambda b=ann_bgr, inf=info: self._show_result(b, inf))
                else:
                    # 批量中途显示缩略结果
                    ann_bgr = imread_unicode(ann_path, cv2.IMREAD_COLOR)
                    self.root.after(0, lambda b=ann_bgr: self._set_canvas_image(b))
                self.root.after(0, lambda i=i, total=total: self._update_progress(i, total))

            csv_path = _write_csv(os.path.join(output_dir, "results.csv"), rows)
            elapsed = time.time() - t0
            self.root.after(0, lambda: self._finish(total, csv_path, elapsed))

        def _show_result(self, ann_bgr, info):
            self.current_bgr = ann_bgr
            self._redraw()
            self._set_status("识别完成：裂缝 %d 条，最高置信度 %.3f，面积占比 %.3f%%"
                             % (info["count"], info["max_conf"], info["area_ratio"]))

        def _set_canvas_image(self, bgr):
            self.current_bgr = bgr
            self._redraw()

        def _update_progress(self, i, total):
            self.progress.configure(value=i)
            self._set_status("正在识别 %d/%d …" % (i, total))

        def _finish(self, total, csv_path, elapsed):
            self.busy = False
            self.btn_run.configure(state="normal")
            self.progress.configure(value=total)
            self._set_status("全部完成，共 %d 张，耗时 %.1fs" % (total, elapsed))
            self.detail.set("汇总表：" + csv_path)
            messagebox.showinfo("完成", "识别完成！\n共 %d 张。\n汇总表：%s" % (total, csv_path))

        # ---------- 绘制 ----------
        def _redraw(self):
            self.canvas.delete("all")
            if self.current_bgr is None:
                self.canvas.create_text(400, 200, text="请选择图片或文件夹后点击「开始识别」",
                                        fill="#cccccc")
                return
            h, w = self.current_bgr.shape[:2]
            cw = max(self.canvas.winfo_width(), 100)
            ch = max(self.canvas.winfo_height(), 100)
            scale = min(cw / float(w), ch / float(h))
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            rgb = cv2.cvtColor(self.current_bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
            self.tk_img = ImageTk.PhotoImage(pil)
            self.canvas.create_image(cw // 2, ch // 2, anchor="center", image=self.tk_img)

        # ---------- 杂项 ----------
        def _set_status(self, text):
            self.status.set(text)

        def open_output(self):
            path = resolve_output_dir()
            os.makedirs(path, exist_ok=True)
            try:
                os.startfile(path)
            except Exception as e:
                messagebox.showinfo("输出目录", path)

    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main():
    # --windowed 打包时 stdout/stderr 可能为 None，避免 print() 崩溃
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    ap = argparse.ArgumentParser(description="水泥裂缝识别（YOLOv8s-seg / ONNX）")
    ap.add_argument("--model", default=None, help="best.onnx 路径")
    ap.add_argument("--image", default=None, help="单张图片路径")
    ap.add_argument("--folder", default=None, help="批量图片文件夹")
    ap.add_argument("--output", default=None, help="输出目录")
    ap.add_argument("--conf", type=float, default=0.25, help="置信度阈值")
    ap.add_argument("--iou", type=float, default=0.45, help="IoU 阈值")
    args = ap.parse_args()

    if args.image or args.folder:
        return run_cli(args)
    return launch_gui(resolve_model_path(args.model))


if __name__ == "__main__":
    sys.exit(main())
