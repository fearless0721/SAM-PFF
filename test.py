import argparse
import os
import torch
import imageio
import numpy as np
import torch.nn.functional as F
from sam2_segformer_decoder import SAM2SegFormer
from dataset import TestDataset  # 确保你定义了这个类，并能加载图像


def normalize_and_save(pred, name, save_dir, gt_shape):
    """Normalize and save prediction as .png"""
    pred = F.interpolate(pred, size=gt_shape, mode='bilinear', align_corners=False)
    pred = torch.sigmoid(pred).cpu().squeeze(0).squeeze(0)
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
    pred = (pred * 255).byte().numpy()
    save_path = os.path.join(save_dir, name[:-4] + ".png")
    imageio.imwrite(save_path, pred)


def main(args):
    print("✅ Starting inference...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = TestDataset(args.test_image_path, args.test_gt_path, 352)

    print(f"📂 Test Image Path: {args.test_image_path}")
    print(f"📂 Test GT Path   : {args.test_gt_path}")
    print(f"🧾 Loaded {test_loader.size} test images.")

    if test_loader.size == 0:
        print("❌ No test images found! Please check the test paths.")
        return

    model = SAM2SegFormer().to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device), strict=True)
    model.eval()

    os.makedirs(args.save_path, exist_ok=True)

    for i in range(test_loader.size):
        with torch.no_grad():
            image, gt, name = test_loader.load_data()
            image = image.to(device)
            gt = np.asarray(gt, np.float32)

            s1, s2, s3 = model(image)  # SegFormer 解码器输出
            normalize_and_save(s1, name, args.save_path, gt.shape)

            print(f"[{i+1}/{test_loader.size}] Saved: {name[:-4]}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--test_image_path", type=str, required=True, help="Path to test images")
    parser.add_argument("--test_gt_path", type=str, required=True, help="Path to ground truth masks")
    parser.add_argument("--save_path", type=str, required=True, help="Path to save predictions")
    args = parser.parse_args()
    main(args)
