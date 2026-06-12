#!/usr/bin/env python3
"""
从7800张图片中按比例选取300张，涵盖所有产品型号和状态
"""
import os
import random
import shutil
import zipfile

# 配置
SRC_IMG_DIR = '/home/hyx123456/UniMatch/datasets/GlueDataset/JPEGImages'
SRC_MASK_DIR = '/home/hyx123456/UniMatch/datasets/GlueDataset/SegmentationClass'
OUTPUT_DIR = '/home/hyx123456/UniMatch/GlueDataset_300'
TARGET_COUNT = 300
RANDOM_SEED = 42

def get_category(filename):
    """根据文件名获取类别（产品型号_状态）"""
    if 'Breaking' in filename:
        if 'CD701' in filename:
            return 'CD701_Breaking'
        elif 'E15' in filename:
            return 'E15_Breaking'
        else:
            return 'Other_Breaking'
    elif '_Ok_' in filename or filename.endswith('_Ok.jpg'):
        if 'CD701' in filename:
            return 'CD701_Ok'
        elif 'C857' in filename:
            return 'C857_Ok'
        elif 'E15' in filename:
            return 'E15_Ok'
    return 'Unknown'

def main():
    random.seed(RANDOM_SEED)
    
    # 获取所有图片
    all_files = [f for f in os.listdir(SRC_IMG_DIR) if f.endswith('.jpg')]
    print(f"总图片数: {len(all_files)}")
    
    # 按类别分组
    categories = {}
    for f in all_files:
        cat = get_category(f)
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(f)
    
    # 打印各类别数量
    print("\n各类别数量:")
    for cat, files in sorted(categories.items()):
        print(f"  {cat}: {len(files)}")
    
    # 按比例选取图片
    total = len(all_files)
    selected = []
    
    print(f"\n按比例选取 {TARGET_COUNT} 张图片:")
    for cat, files in sorted(categories.items()):
        # 按类别数量比例分配
        ratio = len(files) / total
        count = max(1, int(TARGET_COUNT * ratio))  # 至少选1张
        count = min(count, len(files))  # 不超过实际数量
        
        # 随机选取
        selected_files = random.sample(files, count)
        selected.extend(selected_files)
        print(f"  {cat}: 选取 {len(selected_files)} 张")
    
    # 如果选多了，随机删除
    while len(selected) > TARGET_COUNT:
        selected.remove(random.choice(selected))
    
    print(f"\n总计选取: {len(selected)} 张")
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'JPEGImages'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'SegmentationClass'), exist_ok=True)
    
    # 复制文件
    print("\n复制文件...")
    for img_file in selected:
        # 复制图片
        src_img = os.path.join(SRC_IMG_DIR, img_file)
        dst_img = os.path.join(OUTPUT_DIR, 'JPEGImages', img_file)
        shutil.copy2(src_img, dst_img)
        
        # 复制掩码
        mask_file = img_file.replace('.jpg', '_label.png')
        src_mask = os.path.join(SRC_MASK_DIR, mask_file)
        dst_mask = os.path.join(OUTPUT_DIR, 'SegmentationClass', mask_file)
        if os.path.exists(src_mask):
            shutil.copy2(src_mask, dst_mask)
        else:
            print(f"  警告: 找不到掩码 {mask_file}")
    
    print(f"文件已复制到: {OUTPUT_DIR}")
    
    # 创建 zip 压缩包
    zip_path = os.path.join(OUTPUT_DIR, 'GlueDataset_300.zip')
    print(f"\n创建压缩包: {zip_path}")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(OUTPUT_DIR):
            for file in files:
                if file.endswith('.zip'):
                    continue
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, OUTPUT_DIR)
                zipf.write(file_path, arcname)
    
    print(f"\n完成！")
    print(f"  图片目录: {OUTPUT_DIR}/JPEGImages")
    print(f"  掩码目录: {OUTPUT_DIR}/SegmentationClass")
    print(f"  压缩包: {zip_path}")
    
    # 计算压缩包大小
    zip_size = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"  压缩包大小: {zip_size:.2f} MB")
    
    # 显示各类型统计
    print("\n选取结果统计:")
    final_categories = {}
    for img_file in selected:
        cat = get_category(img_file)
        final_categories[cat] = final_categories.get(cat, 0) + 1
    for cat, count in sorted(final_categories.items()):
        print(f"  {cat}: {count} 张")

if __name__ == '__main__':
    main()
