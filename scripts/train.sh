#!/bin/bash
now=$(date +"%Y%m%d_%H%M%S")

# modify these arguments if you want to try other datasets, splits or methods
# dataset: ['glue', 'pascal', 'cityscapes', 'coco']
# method: ['unimatch', 'fixmatch', 'supervised']
# exp: just for specifying the 'save_path'
# split: for glue, files are stored directly under './splits/glue'
dataset='glue'
method='unimatch'
exp='r50'

config=configs/${dataset}.yaml
labeled_id_path=splits/$dataset/labeled.txt
unlabeled_id_path=splits/$dataset/unlabeled.txt
save_path=exp/$dataset/$method/$exp

mkdir -p $save_path

python -m torch.distributed.launch \
    --nproc_per_node=$1 \
    --master_addr=localhost \
    --master_port=$2 \
    $method.py \
    --config=$config --labeled-id-path $labeled_id_path --unlabeled-id-path $unlabeled_id_path \
    --save-path $save_path --port $2 2>&1 | tee $save_path/$now.log
