"""检测目标 -> SAM3 分割 -> 在原图上绘制检测框和半透明 mask。

在项目根目录运行：python examples/sam3_detect_demo.py
配置直接定义在本脚本中，可复制到其他目录独立运行。
依赖：pip install openai requests pillow numpy
可选：pip install pycocotools  # 解码 RLE；未安装时请求 PNG mask
"""

import argparse
import base64
import io
import json
import math
from pathlib import Path
import re
from dataclasses import dataclass

import numpy as np
import requests
from openai import OpenAI
from PIL import Image, ImageDraw


# 直接在这里修改配置，无需外部配置文件或项目模块。
DETECT_CONFIG = {
    "base_url": "http://192.168.10.42:8008/v1",
    "api_key": "EMPTY",
    "detect_model_name": "lora-detect",
    "timeout": 3600,
    "max_dim": 1600,
}

SAM3_CONFIG = {
    "base_url": "http://192.168.10.42:8100",
    "image_source": "client",  # 本地图片用 client/auto；共享路径可用 server
    "mask_format": "rle",  # rle 失败时回退到 png_base64，也可设置 array
    "timeout": 3600,
}


PROMPT_TEMPLATE_DETECT = (
    '<image>请检测图像中所有与目标描述“{target}”完全匹配的目标。'
    '目标的类别、属性、状态、位置和空间关系均须符合描述；'
    '描述中的参照物仅用于确定目标，不作为检测结果。'
    '仅输出合法的JSON列表，每个目标格式为'
    '{{"bbox_2d":[x1,y1,x2,y2],"label":"{target}"}}。'
    'bbox_2d使用0～1000范围内的整数坐标。'
    '如果不存在完全匹配的目标，输出[]。'
    '不要输出分析、解释、Markdown或其他内容。'
)


@dataclass
class Detection:
    bbox: tuple
    label: str


@dataclass
class ImageDetectionResult:
    detections: list


class DetectionHandler:
    """本示例所需的单图检测实现，直接调用 OpenAI-compatible vLLM 服务。"""

    def __init__(self, base_url=None, config=None):
        settings = {**DETECT_CONFIG, **(config or {})}
        self.base_url = base_url or settings["base_url"]
        self.api_key = settings.get("api_key", "EMPTY")
        self.timeout = settings.get("timeout", 3600)
        self.max_dim = int(settings.get("max_dim", 1600))
        self.model_name = settings.get("detect_model_name", "lora-detect")
        if self.max_dim <= 0:
            raise ValueError("detect_model.max_dim 必须大于 0")

    def _encode_image(self, image_path):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if max(image.size) > self.max_dim:
            ratio = self.max_dim / max(image.size)
            image = image.resize(
                (max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
                Image.Resampling.LANCZOS,
            )
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    @staticmethod
    def _parse_detections(reply, target):
        text = reply.replace("```json", "").replace("```", "").strip()
        match = re.search(r"\[.*\]", text, re.S)
        if match:
            text = match.group(0)
        try:
            values = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"检测结果不是合法 JSON：{reply}") from exc
        if not isinstance(values, list):
            raise ValueError(f"检测结果必须为 JSON 列表：{reply}")
        detections = []
        for item in values:
            if not isinstance(item, dict):
                continue
            box = item.get("bbox_2d")
            if not isinstance(box, list) or len(box) != 4:
                continue
            try:
                coords = [float(value) for value in box]
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in coords):
                continue
            x1, y1, x2, y2 = [max(0.0, min(1000.0, value)) for value in coords]
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            if x2 > x1 and y2 > y1:
                detections.append(Detection((x1, y1, x2, y2), str(item.get("label") or target)))
        return detections

    def detect(self, image_path, target):
        target = target.replace("。", "").strip()
        if not target:
            raise ValueError("检测提示词不能为空")
        encoded = self._encode_image(image_path)
        with OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout) as client:
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                    {"type": "text", "text": PROMPT_TEMPLATE_DETECT.format(target=target)},
                ]}],
                max_tokens=4096,
                temperature=0,
                seed=42,
                top_p=1,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        reply = response.choices[0].message.content
        if not reply:
            raise RuntimeError("检测服务返回了空内容")
        return ImageDetectionResult(self._parse_detections(reply, target))


def decode_mask(value, size):
    """解码 RLE、PNG base64 或二维数组，返回原图大小的 bool mask。"""
    if value is None:
        return None
    if isinstance(value, dict):
        from pycocotools import mask as mask_utils

        rle = dict(value)
        if isinstance(rle.get("counts"), list):
            rle = mask_utils.frPyObjects(rle, *rle["size"])
        elif isinstance(rle.get("counts"), str):
            rle["counts"] = rle["counts"].encode("ascii")
        mask = mask_utils.decode(rle)
        if mask.ndim == 3:
            mask = np.any(mask, axis=2)
    elif isinstance(value, str):
        with Image.open(io.BytesIO(base64.b64decode(value))) as image:
            mask = np.array(image.convert("L"))
    elif isinstance(value, list):
        mask = np.asarray(value)
    else:
        raise ValueError(f"未知 mask 类型：{type(value).__name__}")
    width, height = size
    if mask.shape != (height, width):
        raise ValueError(f"mask 尺寸 {mask.shape} 与原图 {(height, width)} 不一致")
    return mask > 0


def segment(image_path, boxes, prompt, size, base_url=None, config=None):
    config = {**SAM3_CONFIG, **(config or {})}
    base_url = (base_url or config["base_url"]).rstrip("/")
    source = config.get("image_source", "client")
    mask_format = config.get("mask_format", "rle")
    timeout = config["timeout"]
    if source not in {"client", "server", "url", "auto"}:
        raise ValueError(f"不支持的 image_source: {source}")
    if mask_format not in {"rle", "png_base64", "array"}:
        raise ValueError(f"不支持的 mask_format: {mask_format}")
    # 本示例的输入是本地图片，auto 按客户端上传处理。
    if source == "auto":
        source = "client"
    if source == "url":
        raise ValueError("本脚本输入为本地图片，请将 image_source 设为 client 或 auto")

    formats = [mask_format, "png_base64"] if mask_format == "rle" else [mask_format]
    for current_format in formats:
        try:
            if current_format == "rle":
                # 提前检查解码依赖，避免无法解码时重复执行推理。
                from pycocotools import mask as mask_utils  # noqa: F401

            payload = {
                "image_path": str(image_path),
                "boxes": boxes,
                "instruct": prompt,
                "image_source": source,
                "mask_format": current_format,
            }
            if source == "client":
                payload["boxes"] = json.dumps(boxes)
                with open(image_path, "rb") as image_file:
                    response = requests.post(
                        f"{base_url}/segment_upload",
                        data=payload,
                        files={"image": (Path(image_path).name, image_file)},
                        timeout=(10, timeout),
                    )
            else:
                # server 要求该路径同时能被 SAM3 服务端访问。
                response = requests.post(
                    f"{base_url}/segment", json=payload, timeout=(10, timeout)
                )
            response.raise_for_status()
            result = response.json()
            for message in result.get("log", []):
                print(f"[SAM3] {message}")
            if result.get("state") == "failed":
                raise RuntimeError(f"SAM3 分割失败：{result.get('log')}")
            values = result.get("masks")
            if not isinstance(values, list) or len(values) != len(boxes):
                raise ValueError("SAM3 返回的 mask 数量与检测框数量不一致")
            return [decode_mask(value, size) for value in values]
        except (ImportError, requests.RequestException, ValueError, RuntimeError,
                OSError, TypeError, KeyError) as exc:
            if current_format != "rle":
                raise
            print(f"RLE 请求或解码失败，回退到 png_base64：{exc}")


def detect_and_segment(image, detect_prompt, segment_prompt, output_path="./image.png",
                       detect_url=None, segment_url=None, alpha=0.4):
    """返回像素坐标 boxes 与逐实例 masks，并保存带框和 mask 的原图。"""
    if not 0 <= alpha <= 1:
        raise ValueError("alpha 必须在 0～1 之间")
    if not detect_prompt.strip() or not segment_prompt.strip():
        raise ValueError("检测和分割提示词不能为空")
    if Path(image).resolve() == Path(output_path).resolve():
        raise ValueError("输出路径不能覆盖输入原图")
    with Image.open(image) as source:
        original = source.convert("RGB")
    width, height = original.size

    detector = DetectionHandler(base_url=detect_url)
    result = detector.detect(image, detect_prompt)
    boxes = []
    for detection in result.detections:
        x1, y1, x2, y2 = detection.bbox
        box = [
            max(0, min(width - 1, round(x1 * width / 1000))),
            max(0, min(height - 1, round(y1 * height / 1000))),
            max(0, min(width - 1, round(x2 * width / 1000))),
            max(0, min(height - 1, round(y2 * height / 1000))),
        ]
        if box[2] > box[0] and box[3] > box[1]:
            boxes.append(box)
    if not boxes:
        raise RuntimeError("没有获得有效检测框；请检查图片和目标描述")
    print(f"检测框（原图像素 xyxy）：{boxes}")
    masks = segment(image, boxes, segment_prompt, original.size, segment_url)

    canvas = np.array(original)
    colors = [(0, 210, 100), (255, 150, 0), (0, 170, 255), (220, 70, 220)]
    for index, mask in enumerate(masks):
        if mask is None or not mask.any():
            print(f"提示：检测框 #{index + 1} 没有有效 mask")
            continue
        color = np.asarray(colors[index % len(colors)], dtype=np.float32)
        canvas[mask] = np.round(
            (1 - alpha) * canvas[mask].astype(np.float32) + alpha * color
        ).astype(np.uint8)
    visualization = Image.fromarray(canvas)
    draw = ImageDraw.Draw(visualization)
    for index, box in enumerate(boxes):
        color = colors[index % len(colors)]
        draw.rectangle(box, outline=color, width=3)
        draw.text((box[0] + 4, box[1] + 4), f"#{index + 1}", fill=color)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    visualization.save(output)
    print(f"可视化已保存：{output.resolve()}")
    # 返回 uint8 mask：背景 0，目标 255；None 表示该框未返回 mask。
    return boxes, [None if mask is None else mask.astype(np.uint8) * 255 for mask in masks]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="/home/ubuntu/PyCharmMiscProject/vllm_test/test/captures_all/capture_1778134557404.jpg")
    parser.add_argument("--segment-prompt", default="柜子上的橙色饮料瓶")
    parser.add_argument("--detect-prompt", default="yellow bottle")
    parser.add_argument("--segment-url", default=None, help="覆盖脚本中 SAM3_CONFIG 的服务地址")
    parser.add_argument("--detect-url", default=None, help="覆盖脚本中 DETECT_CONFIG 的服务地址")
    parser.add_argument("--output", default="./image.png")
    parser.add_argument("--alpha", type=float, default=0.4)
    args = parser.parse_args()
    detect_and_segment(
        image=args.image,
        detect_prompt=args.detect_prompt,
        segment_prompt=args.segment_prompt,
        output_path=args.output,
        detect_url=args.detect_url,
        segment_url=args.segment_url,
        alpha=args.alpha,
    )
