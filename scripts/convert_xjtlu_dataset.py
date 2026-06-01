#!/usr/bin/env python3
"""
@file convert_xjtlu_dataset.py
@brief 将 XJTLU 装甲板四点数据集转换为标准 YOLO 格式

用法:
    python scripts/convert_xjtlu_dataset.py --src "D:/百度网盘/四点格式数据集.zip"
"""

import argparse
import os
import random
import shutil
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).parent.parent
DATASET_ROOT = PROJECT_ROOT / "data" / "dataset"

# XJTLU 原14类 -> 项目标准13类（去掉RS哨兵装甲板，因为比赛中基本不打哨兵装甲板）
XJTLU_CLASSES = [
    "B1",   # 0 蓝1
    "B2",   # 1 蓝2
    "B3",   # 2 蓝3
    "B4",   # 3 蓝4
    "B5",   # 4 蓝5
    "BO",   # 5 蓝前哨
    "BS",   # 6 蓝哨兵（但实际比赛中哨兵装甲板打不打？）
    "R1",   # 7 红1
    "R2",   # 8 红2
    "R3",   # 9 红3
    "R4",   # 10 红4
    "R5",   # 11 红5
    "RO",   # 12 红前哨
    "RS",   # 13 红哨兵
]


def parse_args():
    parser = argparse.ArgumentParser(description='转换 XJTLU 数据集为标准 YOLO 格式')
    parser.add_argument('--src', type=str, required=True, help='原始数据集 zip 路径或解压目录')
    parser.add_argument('--val-split', type=float, default=0.2, help='验证集划分比例（默认0.2）')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--keep-keypoints', action='store_true',
                        help='保留4个角点坐标到标注文件末尾（需要模型支持）')
    return parser.parse_args()


def extract_zip(zip_path: Path) -> Path:
    """解压 zip，检测实际解压目录（zip内部根目录可能与zip文件名不同）"""
    # 读取zip内顶层目录名
    with zipfile.ZipFile(zip_path, 'r') as z:
        top_dirs = {n.split('/')[0] for n in z.namelist() if '/' in n}
        if not top_dirs:
            raise ValueError(f"ZIP文件内容为空或格式异常: {zip_path}")
        inner_root = sorted(top_dirs)[0]  # 取第一个顶层目录
        extract_base = zip_path.parent
        expected_dir = extract_base / inner_root

    if expected_dir.exists() and (expected_dir / "images").exists():
        print(f"  ✅ 已解压，跳过: {expected_dir}")
        return expected_dir

    print(f"  📦 正在解压...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(extract_base)
    print(f"  ✅ 解压完成: {expected_dir}")
    return expected_dir


def scan_dataset(src_dir: Path):
    """扫描数据集，找出所有图片和标注"""
    img_dir = src_dir / "images"
    lbl_dir = src_dir / "labels"

    # 找所有图片（可能有多种扩展名）
    exts = {'.jpg', '.png', '.jpeg'}
    images = {}
    for img_path in img_dir.iterdir():
        if img_path.suffix.lower() in exts:
            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"
            if lbl_path.exists():
                images[stem] = (img_path, lbl_path)

    print(f"  ✅ 找到 {len(images)} 张有标注的图片")
    return images


def convert_label_line(line: str, keep_keypoints: bool) -> str:
    """转换一行标注：去掉角点坐标，只保留 class + bbox"""
    parts = line.strip().split()
    if len(parts) < 5:
        return None

    cls = parts[0]
    # bbox: x_center, y_center, width, height（归一化）
    x, y, w, h = parts[1], parts[2], parts[3], parts[4]

    if keep_keypoints:
        # 保留4个角点：class x y w h x1 y1 x2 y2 x3 y3 x4 y4
        kpts = parts[5:13]
        return f"{cls} {x} {y} {w} {h} {' '.join(kpts)}\n"
    else:
        # 标准YOLO：class x y w h
        return f"{cls} {x} {y} {w} {h}\n"


def create_yolo_structure(
    images: dict,
    val_split: float,
    seed: int,
    keep_keypoints: bool
):
    """创建标准 YOLO 目录结构"""
    random.seed(seed)

    # 随机打乱
    stems = sorted(images.keys())
    random.shuffle(stems)

    n_val = int(len(stems) * val_split)
    val_stems = set(stems[:n_val])
    train_stems = set(stems[n_val:])

    print(f"  📊 划分: 训练集 {len(train_stems)} 张, 验证集 {len(val_stems)} 张")

    # 创建目录
    dirs = [
        DATASET_ROOT / "images" / "train",
        DATASET_ROOT / "images" / "val",
        DATASET_ROOT / "labels" / "train",
        DATASET_ROOT / "labels" / "val",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    # 复制并转换
    for split_name, split_stems in [("train", train_stems), ("val", val_stems)]:
        img_dst = DATASET_ROOT / "images" / split_name
        lbl_dst = DATASET_ROOT / "labels" / split_name

        count = 0
        for stem in sorted(split_stems):
            img_path, lbl_path = images[stem]

            # 复制图片
            shutil.copy2(img_path, img_dst / img_path.name)

            # 转换标注
            out_lines = []
            with open(lbl_path, 'r') as f:
                for line in f:
                    conv = convert_label_line(line, keep_keypoints)
                    if conv:
                        out_lines.append(conv)

            if out_lines:
                with open(lbl_dst / f"{stem}.txt", 'w') as f:
                    f.writelines(out_lines)
                count += 1

        print(f"  ✅ {split_name}: {count} 张已完成")

    return len(train_stems), len(val_stems)


def create_yaml():
    """生成 armor.yaml"""
    yaml_content = f"""# RoboMaster Armor Detection Dataset
# Converted from XJTLU 2023 Keypoints Dataset

path: {DATASET_ROOT.as_posix()}
train: images/train
val: images/val

# Classes (14类，与XJTLU原版一致)
names:
  0: B1
  1: B2
  2: B3
  3: B4
  4: B5
  5: BO
  6: BS
  7: R1
  8: R2
  9: R3
  10: R4
  11: R5
  12: RO
  13: RS

nc: 14
"""
    yaml_path = DATASET_ROOT / "armor.yaml"
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"  ✅ armor.yaml 已生成: {yaml_path}")
    return yaml_path


def main():
    args = parse_args()
    src = Path(args.src).expanduser().resolve()

    print("=" * 60)
    print("  XJTLU 数据集转换工具")
    print("=" * 60)

    # 确定数据来源
    if src.suffix.lower() == '.zip':
        data_dir = extract_zip(src)
    else:
        data_dir = src
        if not (data_dir / "images").exists():
            raise FileNotFoundError(f"指定的目录中没有 images 子目录: {data_dir}")

    # 扫描
    print(f"\n📂 扫描数据集...")
    images = scan_dataset(data_dir)

    if not images:
        print("❌ 未找到任何有标注的图片！")
        return

    # 转换
    print(f"\n🔄 转换为标准 YOLO 格式...")
    n_train, n_val = create_yolo_structure(
        images, args.val_split, args.seed, args.keep_keypoints
    )

    # 生成配置
    print(f"\n📄 生成 armor.yaml...")
    create_yaml()

    # 统计
    total_imgs = n_train + n_val
    print(f"\n" + "=" * 60)
    print(f"  ✅ 转换完成！")
    print(f"=" * 60)
    print(f"  训练集: {n_train} 张  ({n_train/total_imgs:.0%})")
    print(f"  验证集: {n_val} 张   ({n_val/total_imgs:.0%})")
    print(f"  类别数: 14")
    print(f"\n  数据集位置: {DATASET_ROOT}")
    print(f"  配置位置:   {DATASET_ROOT / 'armor.yaml'}")
    print(f"\n  下一步运行训练:")
    print(f"    python scripts/train_yolo.py --data data/dataset/armor.yaml --epochs 300")
    print(f"=" * 60)


if __name__ == '__main__':
    main()
