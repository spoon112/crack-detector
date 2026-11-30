# 裂缝识别工具 · 水泥裂缝分割

基于 **YOLOv8s-seg** 实例分割模型的水泥裂缝识别小程序：支持**单张图片**和**整文件夹批量**识别，输出「红框 + 半透明掩膜」的标注图、二值掩膜图和汇总 CSV。提供 Python 源码与 Windows 免安装 EXE 两种用法。

---

## 仓库内容

| 路径 | 说明 |
|---|---|
| `crack_detector.py` | 主程序：GUI + 命令行，加载 ONNX 推理、绘制结果、写 `results.csv` |
| `export_onnx.py` | 从 `best.pt` 导出 `best.onnx`（首次使用源码前跑一次） |
| `selftest.py` | 后处理逻辑自测（不依赖界面） |
| `best.pt` | YOLOv8s-seg 训练权重（crack-seg 数据集，单类别 `crack`） |
| `best.onnx` | 导出的 ONNX 模型，EXE 与源码运行都用它 |
| `test_images/` | 三张样例图：单裂缝 / 多条裂缝 / 无裂缝 |
| `final_demo/` | 样例识别结果（标注图、掩膜图、`results.csv`） |
| `使用说明.md` | **完整使用手册**：界面、输出、命令行参数、EXE 打包、常见问题 |
| `计划.md` | 项目初期实施计划与模型分析（留档） |
| `requirements.txt` | 源码依赖 |

## 快速开始

```powershell
# 1) 安装依赖
pip install -r requirements.txt

# 2) 首次使用：从 best.pt 导出 ONNX
python export_onnx.py

# 3) 识别
python crack_detector.py --image test_images/crack_single.jpg
python crack_detector.py --folder test_images --conf 0.25 --iou 0.45
```

结果默认写入程序同级的 `output\`：`标注图\`、`掩膜图\`、`results.csv`（UTF-8 BOM，可直接用 Excel 打开）。

## 打包成 EXE

```powershell
python -m PyInstaller --onedir --windowed --name "裂缝识别" `
  --add-data "best.onnx;." --hidden-import onnxruntime --collect-all onnxruntime `
  crack_detector.py
```

单文件版另加 `--onefile --runtime-tmpdir "_mei_tmp"`（避免 `%TEMP%` 无写权限时报 `Could not create temporary directory!`）。详见 [使用说明.md](使用说明.md)。

## 未纳入版本库的内容

以下内容体积大或可重新生成，已通过 `.gitignore` 排除：

- `.venv_export/` —— 打包用的虚拟环境（约 1.1 GB / 2.9 万个文件）
- `dist/`、`dist_onedir/` —— PyInstaller 产物（约 400 MB，其中单个 EXE 125 MB，超过 GitHub 100 MB 单文件限制）
- `dist.7z`、`裂缝识别_单文件版.zip` —— 分发包（221 MB / 124 MB）

需要成品 EXE 时请从本仓库的 **Releases** 下载，或按上面的打包命令自行生成。

## 模型信息

| 项目 | 内容 |
|---|---|
| 架构 | YOLOv8s-seg（实例分割） |
| 类别 | `crack`（单类别） |
| 输入尺寸 | 640 × 640 |
| 数据集 | crack-seg |
| 训练时间 | 2024-02 |
