import os
import json
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
from pathlib import Path

# LLaVA 官方库导入
from LLaVA.llava.model.builder import load_pretrained_model
from LLaVA.llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from LLaVA.llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from LLaVA.llava.conversation import conv_templates


def build_prompt(class_name="未知物体"):
    """对应论文 3.4.1.2 节: LLaVA 结构化提示词模版"""
    prompt = f"""你将收到一张图片。请识别图片中最主要的可见对象。
要求:
任务:输出该主体的边界框,用于生成语义先验热力图。
1. 只输出 JSON,不要输出解释文字
2. 边界框坐标为归一化坐标,范围[0,1]
3. 坐标格式为[x1,y1,x2,y2],其中,(x1,y1)是左上角,(x2,y2)是右下角,且必须满足0<x1<x2<=1, 0<y1<y2<=1
4. 若无法确定主体,输出{{"detections":[]}}
5. 类别可参考<{class_name}>,但若图中主体不符合该类,可输出更准确的类别名。"""
    return prompt


def parse_llava_output(text: str) -> dict:
    """异常处理与解析规则：剥离大模型可能的 Markdown 标记"""
    text = text.strip()
    if text.startswith("```json"):
        text = text[7:]
    if text.endswith("```"):
        text = text[:-3]
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        # 失败回退机制 (Fallback)
        return {"detections": []}


def compute_h_sem(detections: list, grid_size: int = 14, sigma: float = 1.0) -> torch.Tensor:
    """将 Bbox 转化为连续高斯语义热力图"""
    grid = np.zeros((grid_size, grid_size), dtype=np.float32)

    # 1. 空间映射及离散化 (对应公式 h_{sem,i})
    for det in detections:
        bbox = det.get("bbox", [])
        score = det.get("score", 1.0)  # 如果没有score，默认基础权重为1.0
        if len(bbox) != 4:
            continue

        x1, y1, x2, y2 = bbox
        col1, col2 = int(x1 * grid_size), int(x2 * grid_size)
        row1, row2 = int(y1 * grid_size), int(y2 * grid_size)

        # 边界裁剪保护
        col1, col2 = max(0, col1), min(grid_size - 1, col2)
        row1, row2 = max(0, row1), min(grid_size - 1, row2)

        for r in range(row1, row2 + 1):
            for c in range(col1, col2 + 1):
                grid[r, c] = max(grid[r, c], score)

    # 2. 轻量级高斯平滑算子 (对应公式 H_{sem} = Normalize(G_sigma * ...))
    if grid.max() > 0:
        grid = gaussian_filter(grid, sigma=sigma)
        # Min-Max 归一化至 [0, 1] 区间
        grid = (grid - grid.min()) / (grid.max() - grid.min() + 1e-6)

    return torch.from_numpy(grid).view(-1)  # 展平为 N (196,) 维向量


def main():
    model_path = "liuhaotian/llava-v1.5-7b"
    image_folder = "/root/autodl-tmp/dataset/ImageNet100/train"
    output_dir = "/root/autodl-tmp/dataset/ImageNet100/priors_hsem"
    os.makedirs(output_dir, exist_ok=True)

    # 1. 加载模型
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name=get_model_name_from_path(model_path)
    )

    # 遍历图像并生成
    # (实际工程中建议将 image_paths 划分为 batch 或使用多进程加速)
    image_paths = list(Path(image_folder).rglob("*.JPEG"))

    for img_path in tqdm(image_paths, desc="Generating Semantic Priors"):
        image = Image.open(img_path).convert('RGB')
        image_tensor = process_images([image], image_processor, model.config)[0].unsqueeze(0).to(model.device,
                                                                                                 dtype=torch.float16)

        # 构造对话
        prompt_text = build_prompt(class_name="ImageNet类别名")  # 这里可通过目录名提取真实类别
        inp = DEFAULT_IMAGE_TOKEN + '\n' + prompt_text
        conv = conv_templates["vicuna_v1"].copy()
        conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(
            model.device)

        # 2. 模型推理
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor,
                do_sample=False,  # 采用 Greedy 解码保证输出结构稳定
                temperature=0,
                max_new_tokens=128
            )

        outputs = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        # 3. 解析并生成张量
        parsed_json = parse_llava_output(outputs)
        h_sem_tensor = compute_h_sem(parsed_json.get("detections", []), grid_size=14, sigma=1.0)

        # 4. 离线存储
        save_name = img_path.stem + "_hsem.pt"
        torch.save(h_sem_tensor.cpu(), os.path.join(output_dir, save_name))


if __name__ == "__main__":
    main()