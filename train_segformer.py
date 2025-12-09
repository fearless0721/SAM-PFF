import os
import random
import numpy as np
import torch
import torch.optim as opt
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt  # ✅ 新增
from dataset import FullDataset
from sam2_segformer_decoder import SAM2SegFormer


# 设置路径（无需手动输入）
hiera_path = "D:/SOD/SAM2-NEW-Ablationstudy/pretrain/sam2_hiera_large.pt"  # 设置你的Hiera模型路径
pretrained_model = None  # 设置预训练模型路径，如果没有可为None
train_image_path = "D:/SOD/SAM2-NEW-Ablationstudy/FullDataset2/"  # 设置训练图像路径
train_mask_path = "D:/SOD/SAM2-NEW-Ablationstudy/FullDatasetGT2/"  # 设置训练标签路径
save_path = "D:/SOD/SAM2-NEW-Ablationstudy/result-none-duts/"  # 设置保存模型的路径
epochs = 20  # 设置训练轮数
lr = 0.0005  # 设置学习率
batch_size = 8# 设置批次大小
weight_decay = 1e-4  # 设置权重衰减

def structure_loss(pred, mask):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def load_partial_weights(model, pretrained_path):
    print(f"[Loading pretrained weights from]: {pretrained_path}")
    pretrained_dict = torch.load(pretrained_path, map_location='cpu')
    model_dict = model.state_dict()

    matched = {k: v for k, v in pretrained_dict.items()
               if k in model_dict and model_dict[k].shape == v.shape}

    unmatched = [k for k in model_dict.keys() if k not in matched]
    print(f"[Weights Loaded]: {len(matched)} matched layers")
    print(f"[Unmatched Layers]: {len(unmatched)} not loaded (new or shape mismatch)")
    model_dict.update(matched)
    model.load_state_dict(model_dict)


def plot_loss_curve(loss_list, save_path):
    plt.figure()
    plt.plot(range(1, len(loss_list) + 1), loss_list, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Curve over Epochs')
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(save_path, 'loss_curve.png'))
    print(f"[Loss Curve Saved]: {os.path.join(save_path, 'loss_curve.png')}")


def main():
    dataset = FullDataset(train_image_path, train_mask_path, 352, mode='train')
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SAM2SegFormer(checkpoint_path=hiera_path).to(device)

    if pretrained_model:
        load_partial_weights(model, pretrained_model)

    optimizer = opt.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

    os.makedirs(save_path, exist_ok=True)

    epoch_loss_list = []  # ✅ 新增：记录每轮平均 loss

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0  # ✅

        for i, batch in enumerate(dataloader):
            x = batch['image'].to(device)
            target = batch['label'].to(device)

            optimizer.zero_grad()
            s1, s2, s3 = model(x)

            loss1 = structure_loss(s1, target)
            loss2 = structure_loss(s2, target)
            loss3 = structure_loss(s3, target)
            loss = loss1 + loss2 + loss3

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()  # ✅ 累计 loss

            if i % 50 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(dataloader)}], Loss: {loss.item():.4f}")

        avg_epoch_loss = epoch_loss / len(dataloader)  # ✅
        epoch_loss_list.append(avg_epoch_loss)  # ✅
        print(f"Epoch [{epoch+1}] Average Loss: {avg_epoch_loss:.4f}")

        scheduler.step()

        if (epoch + 1) % 5 == 0 or (epoch + 1) == epochs:
            ckpt_path = os.path.join(save_path, f"SAM2SegFormer-{epoch+1}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"[Checkpoint Saved]: {ckpt_path}")

    # ✅ 训练完成后绘图
    plot_loss_curve(epoch_loss_list, save_path)


if __name__ == "__main__":
    main()
