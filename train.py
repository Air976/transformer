import os
import sys
import argparse
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn import DataParallel
from torch.nn.parallel import DistributedDataParallel as DDP

# 固定可见 GPU（与原脚本一致）
os.environ["CUDA_VISIBLE_DEVICES"] = "1,2"

# 追加项目根路径（等价于原来的两层上级）
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

# 项目内导入
from src.transformer import Transformer
from src.utils.data_utils import load_iwslt2017_data, create_iwslt_dataloaders
from src.utils.train_utils import LabelSmoothingLoss, train, get_scheduler
from src.utils.visualization import (
    plot_training_curves,
    save_training_stats,
    create_results_directory,
)


# ------------------------------- 工具函数 -------------------------------

def set_seed(seed: int) -> None:
    """设置随机种子，确保可复现（与原脚本等价的策略）"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def init_distributed(args):
    """初始化设备/分布式，返回 (device, is_master)。"""
    is_master = True
    if args.ddp:
        backend = args.dist_backend or (
            "nccl" if (torch.cuda.is_available() and os.name != "nt") else "gloo"
        )
        dist.init_process_group(backend=backend, init_method="env://")
        local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
        if torch.cuda.is_available():
            device = torch.device("cuda", local_rank)
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")
        is_master = dist.get_rank() == 0
        if is_master:
            print(
                f"DDP initialized | backend: {backend} | "
                f"world_size: {dist.get_world_size()} | local_rank: {local_rank}"
            )
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

    return device, is_master


def wrap_model(model: nn.Module, device: torch.device, args):
    """根据参数封装为 DDP 或 DataParallel（与原逻辑等价，结构不同）。"""
    if args.ddp:
        if device.type == "cuda":
            return DDP(model, device_ids=[device.index], output_device=device.index)
        return DDP(model)
    if args.devices and torch.cuda.is_available():
        ids = [int(i) for i in args.devices.split(",") if i.strip()]
        if len(ids) > 1:
            return DataParallel(model, device_ids=ids)
    return model


def build_optimizer(model: nn.Module, args):
    """构建优化器（Adam / AdamW）；打印与原一致。"""
    if args.use_adamw:
        print("Using AdamW optimizer")
        return optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print("Using Adam optimizer")
    return optim.Adam(model.parameters(), lr=args.lr)


def build_scheduler(optimizer, args, total_epochs: int):
    """构建学习率调度器（接口与原脚本保持一致）。"""
    if not args.scheduler:
        return None
    if args.scheduler == "cosine":
        sch = get_scheduler(optimizer, "cosine", T_max=total_epochs)
    elif args.scheduler == "linear":
        sch = get_scheduler(optimizer, "linear", total_iters=total_epochs)
    elif args.scheduler == "step":
        sch = get_scheduler(optimizer, "step", step_size=max(1, total_epochs // 3))
    elif args.scheduler == "plateau":
        sch = get_scheduler(optimizer, "plateau", patience=2)
    else:
        sch = None
    if sch is not None:
        print(f"Using {args.scheduler} learning rate scheduler")
    return sch


# ------------------------------- 主流程 -------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train Transformer on IWSLT2017")

    # 数据
    p.add_argument("--dataset", type=str, default="iwslt", choices=["iwslt"])
    p.add_argument("--data_dir", type=str, default="../data")
    p.add_argument("--language_pair", type=str, default="de-en", choices=["de-en", "en-de"])
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--n_samples", type=int, default=1000)
    p.add_argument("--vocab_size", type=int, default=1000)
    p.add_argument("--max_len", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=32)

    # 模型
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)

    # 训练
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--warmup_steps", type=int, default=4000)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--clip_grad", type=float, default=1.0)
    p.add_argument("--use_adamw", action="store_true")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--scheduler", type=str, default="cosine",
                   choices=["cosine", "linear", "step", "plateau"])
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)

    # 输出
    p.add_argument("--save_dir", type=str, default="../results")
    p.add_argument("--log_interval", type=int, default=1)

    # 并行/分布式
    p.add_argument("--ddp", action="store_true")
    p.add_argument("--devices", type=str, default=None)
    p.add_argument("--local_rank", type=int, default=-1)
    p.add_argument("--dist_backend", type=str, default=None, choices=["nccl", "gloo"])
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    # 设备与分布式
    device, is_master = init_distributed(args)

    # 结果目录仅主进程创建
    result_dir = None
    if is_master:
        result_dir = create_results_directory(args.save_dir)
        print(f"Results will be saved to {result_dir}")

    # ----------------------- 数据加载 -----------------------
    print(f"Loading IWSLT2017 dataset ({args.language_pair})...")
    (
        train_src,
        train_tgt,
        val_src,
        val_tgt,
        test_src,
        test_tgt,
        src_vocab,
        tgt_vocab,
    ) = load_iwslt2017_data(
        data_dir=args.data_dir,
        language_pair=args.language_pair,
        max_samples=args.max_samples,
    )

    if is_master:
        print(f"Training samples: {len(train_src)}")
        print(f"Validation samples: {len(val_src)}")
        print(f"Test samples: {len(test_src)}")
        print(f"Source vocabulary size: {len(src_vocab)}")
        print(f"Target vocabulary size: {len(tgt_vocab)}")

    train_loader, val_loader = create_iwslt_dataloaders(
        train_src, train_tgt, val_src, val_tgt,
        src_vocab, tgt_vocab,
        batch_size=args.batch_size,
        max_len=args.max_len,
        distributed=args.ddp,
    )

    # ----------------------- 模型/优化器/调度器 -----------------------
    print("Creating Transformer model...")
    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        dropout=args.dropout,
    ).to(device)

    model = wrap_model(model, device, args)

    # 参数统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if is_master:
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args, total_epochs=args.epochs)

    # 损失函数（保持与原脚本等价的 label smoothing 与 ignore_index 逻辑）
    pad_id = tgt_vocab.get("<pad>", -1)
    # 你也可以换回自定义 LabelSmoothingLoss；此处保持与原脚本一致使用 CrossEntropyLoss
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=args.label_smoothing)
    if is_master:
        print(f"Using label smoothing with factor {args.label_smoothing}")

    # ----------------------- 训练 -----------------------
    if is_master:
        print("Starting training...")

    train_losses, val_losses, best_model = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        n_epochs=args.epochs,
        clip_grad=args.clip_grad,
        scheduler=scheduler,
        patience=args.patience,
        save_path=(os.path.join(result_dir, "best_model.pt") if (is_master and result_dir) else None),
        log_interval=args.log_interval,
        use_adamw=args.use_adamw,
        is_master=is_master,
        tgt_vocab=tgt_vocab,
    )

    # 仅主进程落盘与可视化
    if is_master and result_dir:
        save_training_stats(
            train_losses=train_losses,
            val_losses=val_losses,
            save_path=os.path.join(result_dir, "training_stats.csv"),
        )
        plot_training_curves(
            train_losses=train_losses,
            val_losses=val_losses,
            save_path=os.path.join(result_dir, "training_curves.png"),
            show=False,
        )
        if best_model is not None:
            print(
                f"Training completed. Best model saved at epoch "
                f"{best_model['epoch']} with validation loss {best_model['val_loss']:.4f}"
            )
        print(f"Results saved to {result_dir}")

    # 收尾
    if args.ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
