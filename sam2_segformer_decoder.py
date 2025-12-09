import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.build_sam import build_sam2


import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.build_sam import build_sam2

# ----------------- CBAM 模块 --------------------
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return x * self.ca(x) * self.sa(x)

# ----------------- PPM 模块 --------------------
class PPM(nn.Module):
    def __init__(self, down_dim):
        super().__init__()
        norm = lambda c: nn.GroupNorm(32, c)

        self.down_conv = nn.Sequential(
            nn.Conv2d(down_dim, down_dim, 3, padding=1),
            norm(down_dim),
            nn.PReLU()
        )

        def pool_block(scale):
            return nn.Sequential(
                nn.AdaptiveAvgPool2d(scale),
                nn.Conv2d(down_dim, down_dim, 1),
                norm(down_dim),
                nn.PReLU()
            )

        self.conv1 = pool_block(1)
        self.conv2 = pool_block(2)
        self.conv3 = pool_block(3)
        self.conv4 = pool_block(6)

        self.fuse = nn.Sequential(
            nn.Conv2d(4 * down_dim, down_dim, 1),
            norm(down_dim),
            nn.PReLU()
        )

    def forward(self, x):
        x = self.down_conv(x)
        feats = [F.interpolate(conv(x), size=x.shape[2:], mode='bilinear', align_corners=True)
                 for conv in [self.conv1, self.conv2, self.conv3, self.conv4]]
        return self.fuse(torch.cat(feats, dim=1))

# ----------------- 主体网络 --------------------
class Adapter(nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.block = blk
        dim = blk.attn.qkv.in_features
        self.prompt_learn = nn.Sequential(
            nn.Linear(dim, 32),
            nn.GELU(),
            nn.Linear(32, dim),
            nn.GELU()
        )

    def forward(self, x):
        prompt = self.prompt_learn(x)
        return self.block(x + prompt)

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super().__init__()

        # 自动选择 num_groups，使其能整除 out_planes，优先 16，其次 8、4
        def get_valid_group(num_channels):
            for g in [32, 16, 8, 4, 2, 1]:
                if num_channels % g == 0:
                    return g
            return 1  # fallback

        num_groups = get_valid_group(out_planes)

        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, bias=False)
        self.norm = nn.GroupNorm(num_groups, out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.norm(self.conv(x)))


class RFB_modified(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.relu = nn.ReLU(True)
        self.branch0 = BasicConv2d(in_channel, out_channel, 1)
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, (1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, (3, 1), padding=(1, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3),
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, (1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, (5, 1), padding=(2, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5),
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, (1, 7), padding=(0, 3)),
            BasicConv2d(out_channel, out_channel, (7, 1), padding=(3, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=7, dilation=7),
        )
        self.conv_cat = BasicConv2d(out_channel * 4, out_channel, 3, padding=1)
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))
        return self.relu(x_cat + self.conv_res(x))

class MLPDecoderWithDeepSupervision(nn.Module):
    def __init__(self, dims=[144, 288, 576, 1152], embed_dim=64):
        super().__init__()
        self.linear_c4 = nn.Conv2d(dims[3], embed_dim, 1)
        self.linear_c3 = nn.Conv2d(dims[2], embed_dim, 1)
        self.linear_c2 = nn.Conv2d(dims[1], embed_dim, 1)
        self.linear_c1 = nn.Conv2d(dims[0], embed_dim, 1)

        self.fuse4 = self._make_pred_block(embed_dim)
        self.fuse3 = self._make_pred_block(embed_dim)
        self.fuse2 = self._make_pred_block(embed_dim)

    def _make_pred_block(self, dim):
        return nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, 1, 1)
        )

    def forward(self, x1, x2, x3, x4, input_size):
        x4 = self.linear_c4(x4)
        x3 = self.linear_c3(x3)
        x2 = self.linear_c2(x2)
        x1 = self.linear_c1(x1)

        x = F.interpolate(x4, size=x3.shape[2:], mode='bilinear') + x3
        s3 = self.fuse4(x)
        x = F.interpolate(x, size=x2.shape[2:], mode='bilinear') + x2
        s2 = self.fuse3(x)
        x = F.interpolate(x, size=x1.shape[2:], mode='bilinear') + x1
        s1 = self.fuse2(x)

        s1 = F.interpolate(s1, size=input_size, mode='bilinear', align_corners=False)
        s2 = F.interpolate(s2, size=input_size, mode='bilinear', align_corners=False)
        s3 = F.interpolate(s3, size=input_size, mode='bilinear', align_corners=False)
        return s1, s2, s3

class SAM2SegFormer(nn.Module):
    def __init__(self, checkpoint_path=None):
        super().__init__()
        model_cfg = "sam2_hiera_l.yaml"
        model = build_sam2(model_cfg, checkpoint_path) if checkpoint_path else build_sam2(model_cfg)

        # 移除无用组件
        for attr in ["sam_mask_decoder", "sam_prompt_encoder", "memory_encoder", "memory_attention",
                     "mask_downsample", "obj_ptr_tpos_proj", "obj_ptr_proj", "image_encoder.neck"]:
            sub = attr.split(".")
            mod = model
            for s in sub[:-1]:
                mod = getattr(mod, s)
            delattr(mod, sub[-1])

        self.encoder = model.image_encoder.trunk
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.encoder.blocks = nn.Sequential(*[Adapter(b) for b in self.encoder.blocks])

        # RFB blocks
      #  self.rfb1 = RFB_modified(144, 144)
      #  self.rfb2 = RFB_modified(288, 288)
      #  self.rfb3 = RFB_modified(576, 576)
      #  self.rfb4 = RFB_modified(1152, 1152)

        # CBAM blocks
       # self.cbam1 = CBAM(144)
       # self.cbam2 = CBAM(288)
       # self.cbam3 = CBAM(576)
       # self.cbam4 = CBAM(1152)

       # self.ppm = PPM(1152)
        self.decoder = MLPDecoderWithDeepSupervision()

    def forward(self, x):
        x1, x2, x3, x4 = self.encoder(x)
       # x1 = self.cbam1(self.rfb1(x1))
       # x2 = self.cbam2(self.rfb2(x2))
       # x3 = self.cbam3(self.rfb3(x3))
       # x4 = self.cbam4(self.rfb4(x4))

       # x4 = self.ppm(x4)
       # x1 = self.cbam1(x1)
      #  x2 = self.cbam2(x2)
      #  x3 = self.cbam3(x3)
      #  x4 = self.cbam4(x4)

      #  x4 = self.ppm(x4)
        return self.decoder(x1, x2, x3, x4, x.shape[2:])




if __name__ == "__main__":
    with torch.no_grad():
        model = SAM2SegFormer().cuda()
        dummy = torch.randn(1, 3, 352, 352).cuda()
        s1, s2, s3 = model(dummy)
        print(s1.shape, s2.shape, s3.shape)  # 输出应为 [1, 1, 352, 352] × 3
    model = SAM2SegFormer()
    print([name for name, _ in model.named_children()])