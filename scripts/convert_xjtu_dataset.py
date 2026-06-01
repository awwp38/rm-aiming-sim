"""
XJTLU 数据集转 YOLO-Pose 格式
========================================
XJTLU 原始格式: class cx cy w h kp0_x kp0_y kp1_x kp1_y kp2_x kp2_y kp3_x kp3_y (13值, 无visibility)
YOLO-Pose 格式: class cx cy w h kp0_x kp0_y kp0_vis kp1_x kp1_y kp1_vis kp2_x kp2_y kp2_vis kp3_x kp3_y kp3_vis (17值)

装甲板角点顺序: TL(左上) → TR(右上) → BR(右下) → BL(左下)

类别映射 (XJTLU 14类 → 项目 13类):
    XJTLU: B1  B2  B3  B4  B5  BO  BS  R1  R2  R3  R4  R5  RO  RS
    项目:  blue_1~5 (5类), outpost, sentinel, base (2类) + red_1~5 (5类) = 13类
    映射:  0→5, 1→6, 2→7, 3→8, 4→9, 5→10, 6→11, 7→0, 8→1, 9→2, 10→3, 11→4, 12→10, 13→11
           B1-B5→blue_1-5, BO→outpost, BS→sentinel(无数据), R1-R5→red_1-5, RO→outpost, RS→sentinel(无数据)

用法:
    python scripts/convert_xjtu_dataset.py [--source DIR] [--output DIR] [--split 0.8]
"""

import argparse
import random
import shutil
from pathlib import Path
from collections import Counter


# ============================================================
# 类别映射表
# ============================================================
# XJTLU 14类 (训练用, 与数据集中的 class_id 一致)
XJTLU_CLASSES = [
    'B1', 'B2', 'B3', 'B4', 'B5',  # 蓝方 1-5
    'BO', 'BS',                       # 蓝方前哨站、哨兵
    'R1', 'R2', 'R3', 'R4', 'R5',    # 红方 1-5
    'RO', 'RS'                        # 红方前哨站、哨兵
]

# YOLO-Pose 训练时的类别名 (14类, 保持 XJTLU 一致)
YOLO_CLASSES = XJTLU_CLASSES  # 训练用 14 类

# XJTLU → 项目 13 类 ID 映射 (用于推理层)
XJTLU_TO_PROJECT = {
    0: 5,   # B1  → blue_1
    1: 6,   # B2  → blue_2
    2: 7,   # B3  → blue_3
    3: 8,   # B4  → blue_4
    4: 9,   # B5  → blue_5
    5: 10,  # BO  → outpost
    6: 11,  # BS  → sentinel (无标注数据, 推理时用)
    7: 0,   # R1  → red_1
    8: 1,   # R2  → red_2
    9: 2,   # R3  → red_3
    10: 3,  # R4  → red_4
    11: 4,  # R5  → red_5
    12: 10, # RO  → outpost (红方前哨站也是 outpost)
    13: 11, # RS  → sentinel (无标注数据, 推理时用)
}

# 角点顺序: TL(左上), TR(右上), BR(右下), BL(左下)
# 这是 labelImg-pose 或类似工具的标准顺序
NUM_KEYPOINTS = 4
KEYPOINT_NAMES = ['TL', 'TR', 'BR', 'BL']


def xjtu_to_yolo_pose(line):
    """
    将 XJTLU 单行标注转为 YOLO-Pose 格式
    XJTLU: class cx cy w h x0 y0 x1 y1 x2 y2 x3 y3
    YOLO-Pose: class cx cy w h kp0_x kp0_y kp0_vis kp1_x kp1_y kp1_vis kp2_x kp2_y kp2_vis kp3_x kp3_y kp3_vis
    所有 keypoint visibility 设为 2 (可见, 在 YOLO-Pose 中 2=可见, 1=遮挡, 0=不标注)
    """
    parts = line.strip().split()
    if len(parts) != 13:
        return None

    cls_id = int(parts[0])
    cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

    # 4个角点坐标
    kp = [float(parts[5+i]) for i in range(8)]

    # YOLO-Pose: visibility=2 表示该关键点被标注且可见
    # XJTLU 数据集全部有 4 个角点标注，所以全部设为 2
    output_parts = [cls_id] + [cx, cy, w, h]
    for i in range(4):
        output_parts += [kp[i*2], kp[i*2+1], 2]  # x, y, visibility=2

    return output_parts


def convert_file(src_label_path, dst_label_path):
    """转换单个标注文件"""
    lines = src_label_path.read_text().strip().split('\n')
    out_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        result = xjtu_to_yolo_pose(line)
        if result:
            # 保留 XJTLU 的原始 class_id (0-13)，用于统计
            line_str = ' '.join(str(v) for v in result)
            out_lines.append(line_str)
    dst_label_path.write_text('\n'.join(out_lines))


def create_yaml(yaml_path, train_images, val_images, num_classes):
    """创建 YOLO-Pose 数据集配置文件

    Ultralytics 路径解析规则:
    - path/train/val 中的相对路径，相对于 YAML 文件所在目录解析
    - 所以 path: . 表示 YAML 所在目录 (data/dataset/) 就是数据集根目录
    - 训练命令: python train_yolo.py --data data/dataset/armor.yaml
    - 这样 Ultralytics 会把 path=. 解析为 data/dataset/，找到 images/train 和 images/val
    """
    yaml_content = f"""# RoboMaster Armor Plate Dataset (XJTLU → YOLO-Pose)
# ============================================================
# 类别数: {num_classes}
# 格式: YOLO-Pose (bbox + 4 corner keypoints)
# 角点: TL(左上), TR(右上), BR(右下), BL(左下)
# 角点 visibility: 2=可见, 1=遮挡, 0=不标注
# ============================================================

# Ultralytics 会将 path 相对于 YAML 文件所在目录解析
# YAML 文件在 data/dataset/armor.yaml，path=. 即 data/dataset/
path: .
train: images/train
val: images/val

# YOLO-Pose 必须参数
kpt_shape: [{NUM_KEYPOINTS}, 3]   # [num_keypoints, dimensions(xy)]
flip_idx: [0, 1, 3, 2]             # 水平翻转时角点对应: TL↔TR, BL↔BR

# 类别
nc: {num_classes}
names:
"""
    for i, name in enumerate(YOLO_CLASSES):
        yaml_content += f"  {i}: {name}\n"

    yaml_path.write_text(yaml_content, encoding='utf-8')
    print(f"  ✓ 生成 {yaml_path}")


def main():
    parser = argparse.ArgumentParser(description='XJTLU → YOLO-Pose 数据集转换')
    parser.add_argument('--source', type=str,
                        default=r'D:\BaiduNetdiskDownload\XJTLU_2023_Keypoints_ALL',
                        help='XJTLU 数据集根目录')
    parser.add_argument('--output', type=str,
                        default=r'D:\workbuddy\rm-aiming-sim\data\dataset',
                        help='输出目录')
    parser.add_argument('--split', type=float, default=0.8,
                        help='训练集比例 (默认 0.8)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--copy-images', action='store_true',
                        help='复制图片到输出目录 (默认只生成标签)')
    args = parser.parse_args()

    random.seed(args.seed)

    src_root = Path(args.source)
    src_labels = src_root / 'labels'
    src_images = src_root / 'images'

    if not src_labels.exists() or not src_images.exists():
        print(f"错误: 找不到数据集目录!")
        print(f"  标签目录: {src_labels} (存在={src_labels.exists()})")
        print(f"  图片目录: {src_images} (存在={src_images.exists()})")
        return

    # 获取所有标注文件
    label_files = sorted(src_labels.glob('*.txt'), key=lambda p: int(p.stem))
    print(f"发现 {len(label_files)} 个标注文件")

    # 统计原始数据分布
    print("\n=== 原始数据分布 ===")
    src_class_counter = Counter()
    for lf in label_files[:500]:  # 采样统计
        for line in lf.read_text().strip().split('\n'):
            parts = line.strip().split()
            if len(parts) >= 1:
                src_class_counter[int(parts[0])] += 1
    for cls_id, count in sorted(src_class_counter.items()):
        name = XJTLU_CLASSES[cls_id] if cls_id < len(XJTLU_CLASSES) else f'class_{cls_id}'
        print(f"  {cls_id:2d} ({name:4s}): {count}")

    # 随机划分
    random.shuffle(label_files)
    split_idx = int(len(label_files) * args.split)
    train_files = label_files[:split_idx]
    val_files = label_files[split_idx:]
    print(f"\n训练集: {len(train_files)} 张")
    print(f"验证集: {len(val_files)} 张")

    # 创建输出目录
    out_root = Path(args.output)
    out_dirs = {
        'train_img': out_root / 'images' / 'train',
        'val_img': out_root / 'images' / 'val',
        'train_lbl': out_root / 'labels' / 'train',
        'val_lbl': out_root / 'labels' / 'val',
    }
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    print(f"\n输出目录: {out_root}")

    # 转换标签 + 复制图片
    print("\n=== 转换训练集 ===")
    train_converted = 0
    for lf in train_files:
        dst_lbl = out_dirs['train_lbl'] / lf.name
        convert_file(lf, dst_lbl)
        if args.copy_images:
            img_src = src_images / f"{lf.stem}.jpg"
            if img_src.exists():
                shutil.copy(img_src, out_dirs['train_img'] / img_src.name)
        train_converted += 1
        if train_converted % 1000 == 0:
            print(f"  已处理 {train_converted}/{len(train_files)}")

    print(f"\n=== 转换验证集 ===")
    val_converted = 0
    for lf in val_files:
        dst_lbl = out_dirs['val_lbl'] / lf.name
        convert_file(lf, dst_lbl)
        if args.copy_images:
            img_src = src_images / f"{lf.stem}.jpg"
            if img_src.exists():
                shutil.copy(img_src, out_dirs['val_img'] / img_src.name)
        val_converted += 1

    print(f"\n转换完成!")
    print(f"  训练集: {len(train_files)} 张")
    print(f"  验证集: {len(val_files)} 张")
    if args.copy_images:
        print(f"  图片已复制到: {out_dirs['train_img'].parent}")

    # 生成 YAML
    yaml_path = out_root / 'armor.yaml'
    create_yaml(yaml_path, len(train_files), len(val_files), num_classes=len(YOLO_CLASSES))

    print("\n=== 下一步 ===")
    print(f"1. 复制图片 (如果刚才没复制):")
    print(f"   手动复制 {src_images}/*.jpg → {out_dirs['train_img']}/ 和 {out_dirs['val_img']}/")
    print(f"   或重新运行: python scripts/convert_xjtu_dataset.py --copy-images")
    print(f"\n2. 开始训练:")
    print(f"   python scripts/train_yolo.py --data data/dataset/armor.yaml --epochs 300 --batch 16")
    print(f"\n3. 类别映射 (XJTLU 14类 → 项目 13类, 推理时使用):")
    print(f"   0(B1)→5, 1(B2)→6, 2(B3)→7, 3(B4)→8, 4(B5)→9")
    print(f"   5(BO)→10, 6(BS)→11, 7(R1)→0, 8(R2)→1")
    print(f"   9(R3)→2, 10(R4)→3, 11(R5)→4, 12(RO)→10, 13(RS)→11")


if __name__ == '__main__':
    main()
