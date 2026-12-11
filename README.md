# LoRA Trainer

LoRA Trainer 是在本机浏览器中操作的 Windows 图像 LoRA 训练工具。你可以从原图中选片、裁剪、审查中英文标注，再将训练任务排队，最后用相同提示词和种子比较各次训练的结果。手动审图与模型计算可以在不同电脑上完成，工作集可以单独携带。

## 选择版本

| 版本 | 适用场景 | Windows 启动文件 |
| --- | --- | --- |
| V1 | 使用经典界面整理人物数据、训练 Z-Image Turbo、比较人物 LoRA。附工作集 LoRA 的 ComfyUI 自定义节点。 | `V1\app\启动轻量版.bat` |
| V2 | 人物、动作、服装、物品或风格训练。按概念分组打标和写入，跨工作集排队，比较不同任务和步数的样图。含经典界面和实验性的 Z-Image Base 后端。 | `V2\app\启动lora训练台.bat` |

首次使用建议从 V2 开始。两个目录可以分别启动；在 V2 打开经典界面，使用的仍是 V2 的程序。请一次只用一个实例编辑同一工作集。已有任务需要断点续训时，请先用创建任务的程序版本完成；程序会校验训练脚本指纹。

## 在 Windows 上启动

1. 在 Windows x64 电脑上把下载包完整解压到可读写目录。也可以只复制要用的整个 V1 或 V2 文件夹，保留其中的 `app\py`。
2. 推荐双击 `V2\app\启动lora训练台.bat`。使用经典 V1 时双击 `V1\app\启动轻量版.bat`。
3. 浏览器自动打开训练台。在顶部选择自己的工作区，开始查看图片或手动审查。使用期间保持启动窗口打开。

每个版本自带独立的 64 位 CPython 3.12.10、Pillow 12.3.0 和 PyYAML 6.0.3。打开界面无需系统 Python、pip、管理员权限或联网。若启动提示找不到 Python，请先确认对应版本的 `app\py\python.exe` 与同目录的 DLL、标准库和 Lib 文件夹均已解压。

分发包不含模型权重。自动人脸体检、模型打标及训练需要另行配置对应的模型和计算依赖。已有计算环境的用户可直接复用，详见下面的资源表。

## 第一次整理工作集

1. 双击所选版本中的 `app\准备空目录.bat`，按功能建立空资源目录和默认工作区。也可以在页面顶部选一个独立的可写目录作为 workspace。
2. 进入选片页，指定只读的来源目录，按需要设置参考脸。体检后勾选要使用的照片并复制到工作集。V2 可以按相似度、清晰度以及长短边筛选，并把暂时不看的图片移入隐藏组。
3. 在截图页检查裁剪。打标后在一览表中核对图片与描述，再确认写入训练文本。V2 可分别给概念组设置触发词、重复次数与用途。
4. 进入训练页，选定数据、模型和训练参数，加入队列。日志、检查点和验证图在对应工作集中。V2 可在任务尚未结束时比较已经写出的验证图。

## 按功能准备资源

下表路径相对于所选版本。两个版本可以通过环境变量 `ZLORA_RESOURCES` 指向同一个本地资源目录。计算解释器默认可放在 `resources/runtime/python.exe`，也可以设置 `ZLORA_COMPUTE_PYTHON` 为已安装相应依赖的 Python 完整路径。

| 功能 | 需要准备的内容 |
| --- | --- |
| 查看图片、手动审查和重裁 | 上述界面依赖即可。 |
| 人脸体检与自动裁剪 | 在计算 Python 安装 NumPy、OpenCV、InsightFace、ONNX Runtime 等依赖。将完整的 [buffalo_l](https://github.com/deepinsight/insightface/tree/master/python-package) 解压至 `resources/models/insightface/models/buffalo_l/`。 |
| 本地视觉打标 | 将 [Qwen3-VL 4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 或 [8B](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) 的完整权重、配置和处理器放入 `resources/models/` 下的同名模型目录。按所选精度准备 CUDA 版 PyTorch、Transformers、Accelerate、bitsandbytes 等计算依赖。 |
| Turbo 训练 | 将 [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) 的完整 Diffusers 模型放到 `resources/models/Z-Image-Turbo/`，把 [Turbo 训练适配器](https://huggingface.co/ostris/zimage_turbo_training_adapter) 中的 `zimage_turbo_training_adapter_v2.safetensors` 放到 `resources/models/adapter/`。将完整 [AI Toolkit](https://github.com/ostris/ai-toolkit) 及其子模块准备在 `resources/ai-toolkit/`，按后端版本安装兼容的 CUDA 计算环境。 |
| Base 训练（V2，实验） | 将完整 [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) 放入 `resources/models/Z-Image/`，在训练页选 Base，再用小工作集验证训练、预览和保存。详见下方 Base 指南。 |
| 翻译、生成和评分 | 翻译使用用户指定的 Ollama，重新生成比较图使用用户指定的 ComfyUI。直接比较已有验证图可用 V2 的训练样图矩阵。人脸与画质评分所需模型、下载与校验步骤见各版本评估指南。 |

## 实操样例

[女主前期](examples/hero/README.md)演示如何筛选混合候选图，训练角色与整套服装，最后用触发词在新场景出图。样例页包含输入与结果对比、实际出图参数和 ComfyUI 工作流。完整的跟做素材和视频作为 Releases 附件下载，文件名分别是 `hero-sample-input.zip` 和 `hero-lora-tutorial.mp4`。

| 训练输入 | 加载 LoRA 后的出图 |
| --- | --- |
| <img src="examples/hero/images/01-training-input.jpg" alt="竹林站姿训练输入" width="240"> | <img src="examples/hero/images/02-boardwalk-result.jpg" alt="海边木栈道回望" width="240"> |

## 使用手册

| 主题 | V1 | V2 |
| --- | --- | --- |
| 数据量、分辨率、学习率与检查点 | [V1 训练指南](V1/app/docs/training-guide.html) | [V2 训练指南](V2/app/docs/training-guide.html) |
| 结果比较、参考图与离线评分 | [V1 评估指南与自定义节点安装](V1/app/docs/evaluation-guide.html) | [V2 评估指南](V2/app/docs/evaluation-guide.html) |
| Windows 与 Base 模型准备 | — | [V2 Base 使用指南](V2/app/docs/windows-base-setup.html) |

这些 HTML 文件可以双击离线阅读。每版均包含启动界面所需的依赖。训练还需要与所选后端兼容的驱动、计算环境、模型与显存。

## 数据与隐私

源照片目录供读取。工作集可包含复制的原图、参考脸、裁剪图、标注、相似度记录、路径、配置、日志和模型。请把整个工作区保存在自己的数据盘上，仅使用有权处理的素材。工作区位置偏好保存在当前系统用户的配置目录。

训练台默认监听本机回环地址。指定其他机器上的 Ollama 或 ComfyUI 后，相应文字或生成请求会发往所填地址，部分工作流还会涉及模型路径和标识。请使用自己信任的服务。反馈问题时，可用合成图片和经过脱敏的日志片段复现。
