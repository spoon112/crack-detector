# -*- coding: utf-8 -*-
"""
后处理逻辑自测（不需要真实模型）：
    python selftest.py

用合成张量验证 letterbox / NMS / 框反变换 / 掩膜重建等核心逻辑是否自洽。
"""

import sys
import numpy as np

import crack_detector as cd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def test_letterbox_math():
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    out, r, pad = cd.letterbox(img, cd.INPUT_SIZE)
    assert out.shape[:2] == (cd.INPUT_SIZE, cd.INPUT_SIZE), out.shape
    # 1280x720 -> 640x360，上下各补 140
    assert abs(r - 0.5) < 1e-6, r
    assert pad == (0, 140), pad
    print("[OK] letterbox:", out.shape, "r=%.3f" % r, "pad=", pad)


def test_nms():
    boxes = np.array([[0, 0, 100, 100],
                      [5, 5, 105, 105],   # 与上框高度重叠 -> 应被抑制
                      [300, 300, 400, 400]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = cd.nms(boxes, scores, 0.5)
    assert keep == [0, 2], keep
    print("[OK] nms keep =", keep)


def test_postprocess_synthetic():
    """构造 1 个锚点命中：letterbox 坐标 (cx,cy,w,h) = (320,320,100,80)。"""
    n_anchors = 8400
    det = np.zeros((1, 4 + 1 + cd.MASK_DIM, n_anchors), dtype=np.float32)
    # 通道 0..3 = cx,cy,w,h
    det[0, 0, 0] = 320.0
    det[0, 1, 0] = 320.0
    det[0, 2, 0] = 100.0
    det[0, 3, 0] = 80.0
    # 通道 4 = 类别分数
    det[0, 4, 0] = 0.9
    # 通道 5..36 = mask 系数
    det[0, 5:5 + cd.MASK_DIM, 0] = 0.1

    rng = np.random.default_rng(0)
    proto = rng.standard_normal((1, cd.MASK_DIM, 160, 160)).astype(np.float32)

    orig_shape = (720, 1280, 3)
    r, pad = 0.5, (0, 140)

    # 走与真实推理一致的 split_outputs -> postprocess 流程
    det2d, proto2d = cd.split_outputs([det, proto])
    assert det2d.shape == (n_anchors, 4 + 1 + cd.MASK_DIM), det2d.shape

    boxes, scores, cls_ids, masks = cd.postprocess(
        det2d, proto2d, r, pad, orig_shape, conf_thres=0.25, iou_thres=0.45)

    assert len(boxes) == 1, "应检出 1 条裂缝，实际 %d" % len(boxes)
    assert abs(float(scores[0]) - 0.9) < 1e-5, scores
    assert int(cls_ids[0]) == 0
    b = boxes[0]
    # 预期反变换：x=(270)/0.5=540, y=(280-140)/0.5=280, x2=740, y2=440
    expect = np.array([540, 280, 740, 440], dtype=np.float32)
    assert np.allclose(b, expect, atol=2.0), (b, expect)
    m = masks[0]
    assert m is not None and m.shape == (720, 1280), "掩膜形状错误"
    assert m.sum() > 0, "掩膜全 0"
    # 掩膜像素应基本落在框内附近
    ys, xs = np.nonzero(m)
    assert 530 <= xs.min() and xs.max() <= 750, (xs.min(), xs.max())
    print("[OK] postprocess: box=%s score=%.2f mask_pixels=%d"
          % (np.round(b, 1).tolist(), scores[0], int(m.sum())))


def test_split_outputs_layout():
    """同时验证 [1,C,N] 与 [1,N,C] 两种布局都能正确解析。"""
    det_cn = np.zeros((1, 37, 8400), dtype=np.float32)
    proto = np.zeros((1, 32, 160, 160), dtype=np.float32)
    d1, p1 = cd.split_outputs([det_cn, proto])
    assert d1.shape == (8400, 37), d1.shape
    assert p1.shape == (32, 160, 160), p1.shape

    det_nc = np.zeros((1, 8400, 37), dtype=np.float32)
    d2, p2 = cd.split_outputs([det_nc, proto])
    assert d2.shape == (8400, 37), d2.shape
    print("[OK] split_outputs 兼容两种布局")


def main():
    test_letterbox_math()
    test_nms()
    test_postprocess_synthetic()
    test_split_outputs_layout()
    print("\n全部自测通过 ✔")


if __name__ == "__main__":
    main()
