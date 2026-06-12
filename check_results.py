import os
import numpy as np

from tensorboard.backend.event_processing import event_accumulator

events_dir = 'exp/glue/unimatch/test'
events_files = [f for f in os.listdir(events_dir) if f.startswith('events.out.tfevents')]

files_with_size = [(f, os.path.getsize(os.path.join(events_dir, f))) for f in events_files]
files_with_size.sort(key=lambda x: x[1], reverse=True)

largest_file = files_with_size[0][0]
print(f'读取文件: {largest_file} (大小: {files_with_size[0][1]/1024/1024:.2f} MB)')
print('=' * 50)

ea = event_accumulator.EventAccumulator(os.path.join(events_dir, largest_file))
ea.Reload()

tags = ea.Tags()['scalars']
print(f'\n可用的标签: {tags}\n')

for tag in tags:
    events = ea.Scalars(tag)
    values = [e.value for e in events]
    steps = [e.step for e in events]
    
    if values:
        print(f'=== {tag} ===')
        print(f'  总数据点: {len(values)} 个')
        print(f'  步数范围: {steps[0]} - {steps[-1]}')
        print(f'  初始值: {values[0]:.4f}')
        print(f'  最终值: {values[-1]:.4f}')
        print(f'  最小值: {min(values):.4f}')
        print(f'  最大值: {max(values):.4f}')
        print()
