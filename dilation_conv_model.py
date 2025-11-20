import torch
from torch import nn
from einops import repeat
from einops.layers.torch import Rearrange
from module3d import ConvAttention, PreNorm, FeedForward, SepConv3d, MultiHeadAttention

from typing import Optional, Tuple, Union, Dict
import math
from torch import Tensor
from torch.nn import functional as F

'''
Compared with the cvt model, replacing the convolution mapping with conv3d enhances the capture of spectral information

'''


def calculate_module_contribution(output, input):
    """计算模块的贡献度（输出与输入的L2范数差）"""
    if output is None or input is None:
        return 0
    # 确保输入和输出的形状可以进行相减
    if output.shape != input.shape:
        # 如果形状不匹配（例如通道数改变），则计算输出的范数作为贡献
        return torch.norm(output).item()
    
    contribution = torch.norm(output - input)
    return contribution.item()


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1, padding=(1, 1, 1), groups=1, dilation=(1, 1, 1)):
        # padding = (kernel_size - 1) // 2
        super(ConvBNReLU, self).__init__(
            nn.Conv3d(in_channel, out_channel, kernel_size, stride, padding, groups=groups, dilation=dilation,bias=False),
            nn.BatchNorm3d(out_channel),
            nn.ReLU6(inplace=True)
        )


class Transformer(nn.Module):
    # 去掉mlp_dim参数
    def __init__(self, dim, img_size, depth, heads, dim_head, channel_depth=1, dropout=0., last_stage=False,
                 mobile_block=False, model="ViT"):
        super().__init__()
        self.layers = nn.ModuleList([])
        mlp_dim = dim * 4

        for _ in range(depth):
            if last_stage == True:
                self.layers.append(nn.ModuleList([

                    PreNorm(dim, ConvAttention(dim, img_size, heads=heads, dim_head=dim_head, dropout=dropout,
                                               last_stage=last_stage)),
                    PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
                ]))
            else:
                self.layers.append(nn.ModuleList([

                    PreNorm(dim, MultiHeadAttention(dim, heads)),
                    PreNorm(dim, FeedForward(dim, dim * 2, dropout=dropout, act_layer=SiLU()))
                ]))
        self.model = model

    def forward(self, x):
        attn_map = None
        for attn, ff in self.layers:
            res, attn_map = attn(x)
            x = res + x
            x = ff(x) + x

        return x, attn_map


class InvertedResidual(nn.Module):
    def __init__(self, in_channel, out_channel, stride, padding, expand_ratio):
        super(InvertedResidual, self).__init__()
        hidden_channel = in_channel * expand_ratio
        self.use_shortcut = stride == 1 and in_channel == out_channel

        layers = []
        if expand_ratio != 1:
            # 1x1 pointwise conv
            layers.append(ConvBNReLU(in_channel, hidden_channel, kernel_size=1))
        layers.extend([
            # 3x3 depthwise conv
            ConvBNReLU(hidden_channel, hidden_channel, stride=stride, padding=(0,0,1), groups=hidden_channel,dilation=(1,1,2)),
            # 1x1 pointwise conv(linear)=padding
            nn.Conv3d(hidden_channel, out_channel, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channel),
        ])

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_shortcut:
            return x + self.conv(x)
        else:
            return self.conv(x)


class SiLU(torch.nn.Module):  # export-friendly version of nn.SiLU()
    @staticmethod
    def forward(x):
        return x * torch.sigmoid(x)


class ConvLayer(nn.Module):

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: Union[int, Tuple[int, int, int]],
            stride: Optional[Union[int, Tuple[int, int, int]]] = 1,
            groups: Optional[int] = 1,
            bias: Optional[bool] = False,
            use_norm: Optional[bool] = True,
            use_act: Optional[bool] = True,
    ) -> None:
        super().__init__()

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size, kernel_size)

        if isinstance(stride, int):
            stride = (stride, stride, stride)

        assert isinstance(kernel_size, Tuple)
        assert isinstance(stride, Tuple)

        padding = (
            int((kernel_size[0] - 1) / 2),
            int((kernel_size[1] - 1) / 2),
            int((kernel_size[1] - 1) / 2),
        )

        block = nn.Sequential()

        conv_layer = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
            padding=padding,
            bias=bias
        )

        block.add_module(name="conv", module=conv_layer)

        if use_norm:
            norm_layer = nn.BatchNorm3d(num_features=out_channels, momentum=0.1)
            block.add_module(name="norm", module=norm_layer)

        if use_act:
            act_layer = SiLU()
            block.add_module(name="act", module=act_layer)

        self.block = block

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class MobileViTBlock(nn.Module):

    def __init__(
            self,
            in_channels: int,
            transformer_dim: int,
            img_size: int,
            channel_depth: int = 1,
            depth: int = 2,
            num_heads: int = 4,
            attn_dropout: float = 0.0,
            dropout: float = 0.1,
            ffn_dropout: float = 0.0,
            patch_h: int = 2,
            patch_w: int = 2,
            patch_d: int = 2,
            conv_ksize: Optional[int] = 3,
            last_stage: bool = False,
            mobile_block: bool = True,
            mode: str = "ViT",
            *args,
            **kwargs
    ) -> None:
        super().__init__()

        conv_3x3_in = ConvLayer(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=conv_ksize,
            stride=1
        )
        conv_1x1_in = ConvLayer(
            in_channels=in_channels,
            out_channels=transformer_dim,
            kernel_size=1,
            stride=1,
            use_norm=False,
            use_act=False
        )

        conv_1x1_out = ConvLayer(
            in_channels=transformer_dim,
            out_channels=in_channels,
            kernel_size=1,
            stride=1
        )
        conv_3x3_out = ConvLayer(
            in_channels=2 * in_channels,
            out_channels=in_channels,
            kernel_size=conv_ksize,
            stride=1
        )

        self.local_rep = nn.Sequential()
        self.local_rep.add_module(name="conv_3x3", module=conv_3x3_in)
        self.local_rep.add_module(name="conv_1x1", module=conv_1x1_in)

        global_rep = [Transformer(
            dim=transformer_dim,
            img_size=img_size,
            channel_depth=channel_depth,
            dim_head=64,
            depth=depth,
            heads=num_heads,
            dropout=dropout,
            last_stage=last_stage,
            mobile_block=mobile_block,
            model=mode,
        )]

        global_rep.append(nn.LayerNorm(transformer_dim))
        self.global_rep = nn.Sequential(*global_rep)

        self.conv_proj = conv_1x1_out
        self.fusion = conv_3x3_out

        self.patch_h = patch_h
        self.patch_w = patch_w
        self.patch_d = patch_d
        self.patch_area = self.patch_w * self.patch_h * self.patch_d

        self.cnn_in_dim = in_channels
        self.cnn_out_dim = transformer_dim
        self.n_heads = num_heads
        self.dropout = dropout
        self.attn_dropout = attn_dropout
        self.ffn_dropout = ffn_dropout
        self.n_blocks = depth
        self.conv_ksize = conv_ksize

    def unfolding(self, x: Tensor) -> Tuple[Tensor, Dict]:
        patch_w, patch_h, patch_d = self.patch_w, self.patch_h, self.patch_d
        patch_area = patch_w * patch_h * patch_d
        # print("----------------x={}---------------".format(x.shape))
        batch_size, in_channels, orig_h, orig_w, orig_d = x.shape

        new_h = int(math.ceil(orig_h / self.patch_h) * self.patch_h)
        new_w = int(math.ceil(orig_w / self.patch_w) * self.patch_w)
        new_d = int(math.ceil(orig_d / self.patch_d) * self.patch_d)

        interpolate = False
        if new_w != orig_w or new_h != orig_h or new_d != orig_d:
            # Note: Padding can be done, but then it needs to be handled in attention function.
            x = F.interpolate(x, size=(new_h, new_w, new_d), mode="trilinear", align_corners=False)
            interpolate = True

        # number of patches along width and height
        num_patch_w = new_w // patch_w  # n_w
        num_patch_h = new_h // patch_h  # n_h
        num_patch_d = new_d // patch_d  # n_d
        num_patches = num_patch_h * num_patch_w * num_patch_d  # N

        x = x.reshape(batch_size * patch_area, num_patches, -1)

        info_dict = {
            "orig_size": (orig_h, orig_w, orig_d),
            "batch_size": batch_size,
            "interpolate": interpolate,
            "total_patches": num_patches,
            "num_patches_w": num_patch_w,
            "num_patches_h": num_patch_h,
            "num_patches_d": num_patch_d,
        }

        return x, info_dict

    def folding(self, x: Tensor, info_dict: Dict) -> Tensor:
        n_dim = x.dim()
        assert n_dim == 3, "Tensor should be of shape BPxNxC. Got: {}".format(
            x.shape
        )
        # [BP, N, C] --> [B, P, N, C]
        x = x.contiguous().view(
            info_dict["batch_size"], self.patch_area, info_dict["total_patches"], -1
        )

        batch_size, pixels, num_patches, channels = x.size()
        num_patch_h = info_dict["num_patches_h"]
        num_patch_w = info_dict["num_patches_w"]
        num_patch_d = info_dict["num_patches_d"]
        x = x.reshape(batch_size, channels, num_patch_h * self.patch_h, num_patch_w * self.patch_w,
                      num_patch_d * self.patch_d)
        if info_dict["interpolate"]:
            x = F.interpolate(
                x,
                size=info_dict["orig_size"],
                mode="trilinear",
                align_corners=False,
            )
        return x

    def forward(self, x: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        res = x
        attn_map = None

        fm = self.local_rep(x)

        # convert feature map to patches
        patches, info_dict = self.unfolding(fm)

        # learn global representations
        for transformer_layer in self.global_rep:
            # The transformer layer now returns a tuple (output, attention_map)
            if isinstance(transformer_layer, Transformer):
                patches, attn_map = transformer_layer(patches)
            else:
                patches = transformer_layer(patches)

        # [B x Patch x Patches x C] -> [B x C x Patches x Patch]
        fm = self.folding(x=patches, info_dict=info_dict)

        fm = self.conv_proj(fm)

        fm = self.fusion(torch.cat((res, fm), dim=1))
        return fm, attn_map


class MDvT(nn.Module):
    def __init__(self, image_size, channels, num_classes, dim=64, kernels=[3, 3, 3], strides=[2, 2, 2],
                 heads=[2, 4, 4], depth=[2, 4, 6], pool='cls', dropout=0.1, emb_dropout=0.1, scale_dim=4, mode="ViT"):
        super().__init__()
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'
        self.pool = pool
        self.dim = dim
        self.heads = heads
        ##### Stage 1 #######
        # n is spectral dimention
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=dim//2, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)),
            nn.BatchNorm3d(dim//2),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels=dim//2
                      , out_channels=dim, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), dilation=(1, 1, 2)),
            nn.BatchNorm3d(dim),
            nn.ReLU(inplace=True),
        )
        self.stage1_transformer = nn.Sequential(
            MobileViTBlock(in_channels=dim, transformer_dim=96, img_size=(image_size + 1) // 2,
                           channel_depth=(channels + 1) // 2,
                           depth=depth[0], num_heads=heads[0], mode=mode),
        )

        ##### Stage 2 #######
        in_channels = dim
        scale = 2
        channels = (channels + 1) // 2
        image_size = (image_size + 1) // 2
        dim = scale * dim
        self.conv2 = nn.Sequential(
            # nn.Conv3d(in_channels=in_channels, out_channels=in_channels+in_channels//2, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1)),
            # nn.BatchNorm3d(in_channels+in_channels//2),
            # nn.ReLU(inplace=True),
            nn.Conv3d(in_channels=in_channels #+in_channels//2
                      , out_channels=dim, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1), dilation=(1, 1, 2)),
            nn.BatchNorm3d(dim),
            nn.ReLU(inplace=True),
        )
        self.stage2_transformer = nn.Sequential(
            MobileViTBlock(in_channels=dim, transformer_dim=120, img_size=(image_size + 1) // 2,
                           channel_depth=(channels + 1) // 2, depth=depth[1], num_heads=heads[1], mode=mode),
        )

        ##### Stage 3 #######
        in_channels = dim
        # //((heads[1]//heads[0]))
        scale = 2
        channels = (channels + 1) // 2
        image_size = (image_size + 1) // 2
        dim = (scale * dim)
        self.conv3 = InvertedResidual(in_channels, dim, 2, 1, 6)
        self.stage3_conv_embed = nn.Sequential(
            Rearrange('b c h w n-> b (h w n) c', h=(image_size + 1) // 2, w=(image_size + 1) // 2),
            nn.LayerNorm(dim)
        )
        self.stage3_transformer = nn.Sequential(
            Transformer(dim=dim, img_size=(image_size + 1) // 2, depth=depth[2],
                        heads=heads[2], channel_depth=(channels + 1) // 2, dim_head=self.dim,
                        dropout=dropout, last_stage=True, model=mode),
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout_large = nn.Dropout(emb_dropout)

        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, img):
        contributions = {}

        # Stage 1
        conv1_out = self.conv1(img)
        contributions['conv1'] = calculate_module_contribution(conv1_out, img)
        
        xs_trans1, attn1 = self.stage1_transformer(conv1_out)
        contributions['stage1'] = calculate_module_contribution(xs_trans1, conv1_out)

        # Stage 2
        conv2_out = self.conv2(xs_trans1)
        contributions['conv2'] = calculate_module_contribution(conv2_out, xs_trans1)
        
        xs_trans2, attn2 = self.stage2_transformer(conv2_out)
        contributions['stage2'] = calculate_module_contribution(xs_trans2, conv2_out)

        # Stage 3
        conv3_out = self.conv3(xs_trans2)
        contributions['conv3'] = calculate_module_contribution(conv3_out, xs_trans2)
        
        xs_conv3 = self.stage3_conv_embed(conv3_out)
        # Reshape操作不直接计算贡献，但可以记录其后模块的输入
        
        b, n, _ = xs_conv3.shape
        cls_tokens = repeat(self.cls_token, '() n d -> b n d', b=b)
        xs_cat = torch.cat((cls_tokens, xs_conv3), dim=1)
        xs_drop = self.dropout_large(xs_cat)
        
        xs_trans3, attn3 = self.stage3_transformer(xs_drop)
        contributions['stage3_trans'] = calculate_module_contribution(xs_trans3, xs_drop)

        xs_pooled = xs_trans3.mean(dim=1) if self.pool == 'mean' else xs_trans3[:, 0]
        contributions['stage3_embed'] = calculate_module_contribution(xs_pooled, xs_conv3.mean(dim=1)) # 近似比较

        # MLP Head
        xs_final = self.mlp_head(xs_pooled)
        contributions['mlp_head'] = calculate_module_contribution(xs_final, xs_pooled)

        return xs_final, (attn1, attn2, attn3), contributions


# if __name__ == "__main__":
#     model = MDvT(image_size=15, channels=100, num_classes=5).cuda()
#     img = torch.rand(32, 1, 15, 15, 100, device='cuda')
#     res = model(img)
#     print(res.shape)
