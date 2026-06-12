#!/usr/bin/env python
"""
推理脚本 - 对测试集进行预测并保存结果
"""
import argparse
import os
import torch
from torch import nn
import numpy as np
from PIL import Image

from model.semseg.deeplabv3plus import DeepLabV3Plus
from dataset.semi import SemiDataset
from torch.utils.data import DataLoader
import yaml

def get_palette():
    """返回类别调色板"""
    return [
        0, 0, 0,       # 背景 - 黑色
        255, 255, 255, # 前景 - 白色
    ]

def main():
    parser = argparse.ArgumentParser(description='推理脚本')
    parser.add_argument('--config', type=str, required=True, help='配置文件路径')
    parser.add_argument('--model_path', type=str, required=True, help='模型权重路径')
    parser.add_argument('--img_path', type=str, default=None, help='单张图片路径')
    parser.add_argument('--output_dir', type=str, default='output', help='输出目录')
    args = parser.parse_args()
    
    # 加载配置
    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 初始化模型
    model = DeepLabV3Plus(cfg)
    model.load_state_dict(torch.load(args.model_path, map_location=device)['model'])
    model = model.to(device)
    model.eval()
    
    palette = get_palette()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.img_path:
        # 单张图片推理
        img = Image.open(args.img_path).convert('RGB')
        img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(img_tensor)
            pred = output.argmax(dim=1)[0].cpu().numpy()
        
        # 保存预测结果
        pred_img = Image.fromarray(pred.astype(np.uint8), mode='L')
        pred_img.putpalette(palette)
        output_path = os.path.join(args.output_dir, os.path.basename(args.img_path).replace('.jpg', '_pred.png'))
        pred_img.save(output_path)
        print(f'保存结果: {output_path}')
        
    else:
        # 批量推理测试集（使用 val 模式，不裁剪）
        testset = SemiDataset(cfg['dataset'], cfg['data_root'], 'val',
                             cfg['crop_size'], 'id_files/glue_val.txt')
        testloader = DataLoader(testset, batch_size=1, shuffle=False)
        
        total_dice = 0
        total_iou = 0
        n = 0
        
        with torch.no_grad():
            for i, data in enumerate(testloader):
                if len(data) == 3:  # val 模式返回 (img, mask, id)
                    img, mask, _ = data
                else:  # train 模式返回 (img, mask)
                    img, mask = data
                img, mask = img.to(device), mask.to(device)
                output = model(img)
                pred = output.argmax(dim=1)
                
                # 计算 Dice 和 IoU
                pred_binary = (pred == 1).float()
                mask_binary = (mask == 1).float()
                
                intersection = (pred_binary * mask_binary).sum()
                dice = (2 * intersection / (pred_binary.sum() + mask_binary.sum() + 1e-8)).item()
                
                union = ((pred == 1) | (mask == 1)).sum()
                iou = (intersection / (union + 1e-8)).item()
                
                total_dice += dice
                total_iou += iou
                n += 1
                
                if i % 50 == 0:
                    print(f'[{i}/{len(testloader)}] Dice: {dice:.4f}, IoU: {iou:.4f}')
        
        print(f'\n========== 测试结果 ==========')
        print(f'平均 Dice: {total_dice / n:.4f}')
        print(f'平均 IoU: {total_iou / n:.4f}')
        print(f'================================')

if __name__ == '__main__':
    main()
