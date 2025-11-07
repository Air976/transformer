#!/bin/bash

# 基础训练命令（小数据集验证基础部分）
# python ../src/train.py \
#     --dataset iwslt \
#     --n_samples 1000 \
#     --vocab_size 1000 \
#     --max_len 20 \
#     --batch_size 64 \
#     --d_model 128 \
#     --n_layers 2 \
#     --n_heads 8 \
#     --d_ff 512 \
#     --dropout 0.1 \
#     --epochs 20 \
#     --lr 0.0005 \
#     --seed 42

# 进阶训练命令（包含学习率调度、梯度裁剪、AdamW等）
# python src/train.py \
#     --dataset toy \
#     --n_samples 1000 \
#     --vocab_size 1000 \
#     --max_len 20 \
#     --batch_size 64 \
#     --d_model 128 \
#     --n_layers 2 \
#     --n_heads 8 \
#     --d_ff 512 \
#     --dropout 0.1 \
#     --epochs 30 \
#     --lr 0.001 \
#     --label_smoothing 0.1 \
#     --clip_grad 1.0 \
#     --use_adamw \
#     --scheduler cosine \
#     --patience 5 \
#     --seed 42

# IWSLT2017 德语到英语翻译训练命令
# python ../src/train.py \
#     --dataset iwslt \
#     --data_dir "../data" \
#     --language_pair de-en \
#     --max_len 120 \
#     --batch_size 256 \
#     --d_model 256 \
#     --n_layers 3 \
#     --n_heads 8 \
#     --d_ff 1024 \
#     --dropout 0.3 \
#     --epochs 20 \
#     --lr 0.0005 \
#     --label_smoothing 0.1 \
#     --clip_grad 1.0 \
#     --use_adamw \
#     --scheduler cosine \
#     --patience 3 \
#     --seed 8

# torchrun --standalone --nproc_per_node=2 ../src/train.py \
#     --dataset iwslt \
#     --data_dir ../data \
#     --language_pair de-en \
#     --batch_size 256 \
#     --epochs 100 --ddp --dist_backend nccl --max_len 120 --d_model 128 --n_layers 3 --n_heads 8 --d_ff 512 --dropout 0.3 --label_smoothing 0.10 --weight_decay 0.02 --patience 5 --save_dir ../results \
#     --use_adamw \
#     --lr 0.0005 \
#     --scheduler cosine \

torchrun --standalone --nproc_per_node=2 ../src/train.py \
    --dataset iwslt \
    --data_dir ../data \
    --language_pair de-en \
    --batch_size 256 \
    --epochs 100 --ddp --dist_backend nccl --max_len 100 --d_model 256 --n_layers 3 --n_heads 8 --d_ff 1024 --dropout 0.3 --label_smoothing 0.10 --weight_decay 0.02 --patience 5 --save_dir ../results \
    --use_adamw \
    --lr 0.0005 \
    --scheduler cosine \
    # --warmup_steps 4000 

# IWSLT2017 英语到德语翻译训练命令
# python src/train.py \
#     --dataset iwslt \
#     --data_dir "e:/研究生/研究生课程/大模型应用/Transformer/data" \
#     --language_pair en-de \
#     --max_len 100 \
#     --batch_size 64 \
#     --d_model 256 \
#     --n_layers 3 \
#     --n_heads 8 \
#     --d_ff 1024 \
#     --dropout 0.1 \
#     --epochs 20 \
#     --lr 0.0005 \
#     --label_smoothing 0.1 \
#     --clip_grad 1.0 \
#     --use_adamw \
#     --scheduler cosine \
#     --patience 3 \
#     --seed 42