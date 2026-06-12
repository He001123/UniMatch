#!/usr/bin/env python

import os
import random
import shutil

# 配置
DATA_ROOT = './datasets/GlueDataset'
OUTPUT_DIR = './id_files'
MAX_SAMPLES = 300  # 最多使用 300 张图片（如果数据集超过此数量则随机选取）
SPLITS = {
    'train_labeled': 0.1,      # 有标签训练集比例（10%）
    'train_unlabeled': 0.7,    # 无标签训练集比例（70%）
    'val': 0.1,                # 验证集比例（10%）
    'test': 0.1               # 测试集比例（10%）
}
RANDOM_SEED = 42

def prepare_dataset():
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 获取所有图片
    img_dir = os.path.join(DATA_ROOT, 'JPEGImages')
    mask_dir = os.path.join(DATA_ROOT, 'SegmentationClass')
    
    # 获取所有图片文件名（不含扩展名）
    all_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
    # 如果图片数量超过 MAX_SAMPLES，则随机选取 MAX_SAMPLES 张
    if len(all_files) > MAX_SAMPLES:
        all_files = random.sample(all_files, MAX_SAMPLES)
        random.shuffle(all_files)
    
    print(f"总图片数: {len(all_files)}")
    
    # 打乱顺序
    random.seed(RANDOM_SEED)
    random.shuffle(all_files)
    
    # 计算分割点
    total = len(all_files)
    n_labeled = int(total * SPLITS['train_labeled'])
    n_unlabeled = int(total * SPLITS['train_unlabeled'])
    n_val = int(total * SPLITS['val'])
    
    # 分割
    labeled_files = all_files[:n_labeled]
    unlabeled_files = all_files[n_labeled:n_labeled + n_unlabeled]
    val_files = all_files[n_labeled + n_unlabeled:n_labeled + n_unlabeled + n_val]
    test_files = all_files[n_labeled + n_unlabeled + n_val:]
    
    print(f"有标签训练集: {len(labeled_files)}")
    print(f"无标签训练集: {len(unlabeled_files)}")
    print(f"验证集: {len(val_files)}")
    print(f"测试集: {len(test_files)}")
    
    def write_split(files, filename, include_mask=True):
        """写入分割文件"""
        filepath = os.path.join(OUTPUT_DIR, filename)
        with open(filepath, 'w') as f:
            for img_file in files:
                img_path = f'JPEGImages/{img_file}'
                if include_mask:
                    # mask 文件名格式: xxx.jpg -> xxx_label.png
                    mask_name = img_file.replace('.jpg', '_label.png')
                    mask_path = f'SegmentationClass/{mask_name}'
                    f.write(f'{img_path} {mask_path}\n')
                else:
                    # 无标签模式只需要图片路径
                    f.write(f'{img_path} {img_path}\n')
        return filepath
    
    # 生成文件
    labeled_path = write_split(labeled_files, 'glue_labeled.txt', include_mask=True)
    unlabeled_path = write_split(unlabeled_files, 'glue_unlabeled.txt', include_mask=False)
    val_path = write_split(val_files, 'glue_val.txt', include_mask=True)
    test_path = write_split(test_files, 'glue_test.txt', include_mask=True)
    
    print(f"\n生成的文件:")
    print(f"  有标签训练集: {labeled_path}")
    print(f"  无标签训练集: {unlabeled_path}")
    print(f"  验证集: {val_path}")
    print(f"  测试集: {test_path}")
    
    # 生成 splits 目录结构（兼容官方格式）
    splits_dir = './splits/glue'
    os.makedirs(splits_dir, exist_ok=True)
    
    # 复制文件到 splits 目录
    for name in ['labeled', 'unlabeled', 'val', 'test']:
        src = os.path.join(OUTPUT_DIR, f'glue_{name}.txt')
        dst = os.path.join(splits_dir, f'{name}.txt')
        if os.path.exists(src):
            shutil.copy(src, dst)
    
    print(f"\n已复制到 splits/glue/ 目录")

if __name__ == '__main__':
    prepare_dataset()
