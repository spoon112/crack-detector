# -*- coding: utf-8 -*-
r"""
一次性模型导出脚本：best.pt  ->  best.onnx
--------------------------------------------------
必须在安装了 torch + ultralytics 的环境中运行（推荐使用项目内 .venv_export）：

    .venv_export\Scripts\python.exe export_onnx.py

导出完成后，主程序 crack_detector.py 仅依赖 onnxruntime，不再需要 torch。
"""

import os
import sys


def main():
    pt = sys.argv[1] if len(sys.argv) > 1 else "best.pt"
    imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 640

    if not os.path.isfile(pt):
        print("找不到模型文件：%s" % pt)
        return 2

    from ultralytics import YOLO

    print("加载模型：%s" % pt)
    model = YOLO(pt)
    print("模型类别：", getattr(model, "names", None))

    print("开始导出 ONNX (imgsz=%d) ..." % imgsz)
    path = model.export(format="onnx", imgsz=imgsz, opset=12, simplify=False)
    path = str(path)
    print("导出完成：%s" % path)

    # 验证输出维度
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        print("输入：", [(i.name, i.shape) for i in sess.get_inputs()])
        for o in sess.get_outputs():
            print("输出：", o.name, o.shape)
    except Exception as e:
        print("onnxruntime 校验跳过：%s" % e)

    return 0


if __name__ == "__main__":
    sys.exit(main())
