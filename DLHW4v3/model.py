"""PromptIR model for all-in-one image restoration (rain and snow removal).

Original implementation of the PromptIR architecture proposed in
Potlapalli et al., "PromptIR: Prompting for All-in-One Blind Image
Restoration" (NeurIPS 2023). The network couples a Restormer-style
transformer U-Net backbone with learnable prompt modules that inject
degradation-aware context into the decoder, so a single set of weights
can restore several degradation types at once.

Key components
--------------
* MDTA  - Multi-Dconv head transposed (channel) self-attention.
* GDFN  - Gated-Dconv feed-forward network.
* PromptGenBlock - input-conditioned combination of a learnable prompt bank.
* PromptBlock    - fuses the generated prompt with decoder features.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channel-wise layer normalization for ``[B, C, H, W]`` feature maps."""

    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, unbiased=False, keepdim=True)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class MDTA(nn.Module):
    """Multi-Dconv head transposed self-attention.

    Attention is computed across the channel dimension instead of the
    spatial dimension, giving linear complexity in the number of pixels.
    """

    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.num_heads = num_heads
        # Per-head learnable temperature that scales the attention logits.
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, padding=1,
                                    groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        head_dim = c // self.num_heads
        q = q.reshape(b, self.num_heads, head_dim, h * w)
        k = k.reshape(b, self.num_heads, head_dim, h * w)
        v = v.reshape(b, self.num_heads, head_dim, h * w)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = out.reshape(b, c, h, w)
        return self.project_out(out)


class GDFN(nn.Module):
    """Gated-Dconv feed-forward network with a GELU gating branch."""

    def __init__(self, dim, expansion=2.66, bias=False):
        super().__init__()
        hidden = int(dim * expansion)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, padding=1,
                                groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        return self.project_out(x)


class TransformerBlock(nn.Module):
    """Restormer transformer block: pre-norm MDTA followed by pre-norm GDFN."""

    def __init__(self, dim, num_heads, expansion=2.66, bias=False):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = MDTA(dim, num_heads, bias)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GDFN(dim, expansion, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Downsample(nn.Module):
    """Halves the spatial resolution and doubles the channel count."""

    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    """Doubles the spatial resolution and halves the channel count."""

    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim * 2, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class PromptGenBlock(nn.Module):
    """Generates a degradation-aware spatial prompt.

    A bank of ``prompt_len`` learnable prompt components is combined with
    weights predicted from the global descriptor of the input features,
    then resized to the feature resolution and refined by a 3x3 conv.
    """

    def __init__(self, prompt_dim, prompt_len=5, prompt_size=16, lin_dim=192):
        super().__init__()
        self.prompt_param = nn.Parameter(
            torch.randn(1, prompt_len, prompt_dim, prompt_size, prompt_size) * 0.02
        )
        self.linear = nn.Linear(lin_dim, prompt_len)
        self.conv = nn.Conv2d(prompt_dim, prompt_dim, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        b, _, h, w = x.shape
        emb = x.mean(dim=(-2, -1))                      # [B, C] global descriptor
        weights = F.softmax(self.linear(emb), dim=1)    # [B, prompt_len]
        prompt = weights.view(b, -1, 1, 1, 1) * self.prompt_param
        prompt = prompt.sum(dim=1)                      # [B, prompt_dim, ps, ps]
        prompt = F.interpolate(prompt, size=(h, w), mode='bilinear', align_corners=False)
        return self.conv(prompt)


class PromptBlock(nn.Module):
    """Generates a prompt and fuses it with the decoder features."""

    def __init__(self, dim, prompt_len, prompt_size, num_heads, expansion, bias):
        super().__init__()
        self.prompt_gen = PromptGenBlock(dim, prompt_len, prompt_size, lin_dim=dim)
        self.fuse = TransformerBlock(dim * 2, num_heads, expansion, bias)
        self.reduce = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        prompt = self.prompt_gen(x)
        x = torch.cat([x, prompt], dim=1)
        x = self.fuse(x)
        return self.reduce(x)


def make_stage(dim, num_heads, num_blocks, expansion, bias):
    """Builds a sequential stack of transformer blocks."""
    return nn.Sequential(*[
        TransformerBlock(dim, num_heads, expansion, bias) for _ in range(num_blocks)
    ])


class PromptIR(nn.Module):
    """PromptIR: a prompt-conditioned transformer U-Net for image restoration."""

    def __init__(self, in_channels=3, out_channels=3, dim=48,
                 num_blocks=(4, 6, 6, 8), num_refinement_blocks=8,
                 heads=(1, 2, 4, 8), expansion=2.66, bias=False, prompt_len=8):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=3, padding=1, bias=bias)

        # --- Encoder ---
        self.encoder1 = make_stage(dim, heads[0], num_blocks[0], expansion, bias)
        self.down1 = Downsample(dim)
        self.encoder2 = make_stage(dim * 2, heads[1], num_blocks[1], expansion, bias)
        self.down2 = Downsample(dim * 2)
        self.encoder3 = make_stage(dim * 4, heads[2], num_blocks[2], expansion, bias)
        self.down3 = Downsample(dim * 4)

        # --- Bottleneck ---
        self.latent = make_stage(dim * 8, heads[3], num_blocks[3], expansion, bias)

        # --- Decoder with prompt modules ---
        self.prompt3 = PromptBlock(dim * 8, prompt_len, 16, heads[3], expansion, bias)
        self.up3 = Upsample(dim * 8)
        self.reduce3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder3 = make_stage(dim * 4, heads[2], num_blocks[2], expansion, bias)

        self.prompt2 = PromptBlock(dim * 4, prompt_len, 32, heads[2], expansion, bias)
        self.up2 = Upsample(dim * 4)
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder2 = make_stage(dim * 2, heads[1], num_blocks[1], expansion, bias)

        self.prompt1 = PromptBlock(dim * 2, prompt_len, 64, heads[1], expansion, bias)
        self.up1 = Upsample(dim * 2)
        # The shallowest decoder stage keeps the concatenated skip channels.
        self.decoder1 = make_stage(dim * 2, heads[0], num_blocks[0], expansion, bias)

        self.refinement = make_stage(dim * 2, heads[0], num_refinement_blocks, expansion, bias)
        self.output = nn.Conv2d(dim * 2, out_channels, kernel_size=3, padding=1, bias=bias)

    def forward(self, x):
        inp = x

        e1 = self.encoder1(self.patch_embed(x))
        e2 = self.encoder2(self.down1(e1))
        e3 = self.encoder3(self.down2(e2))
        latent = self.latent(self.down3(e3))

        d3 = self.prompt3(latent)
        d3 = self.up3(d3)
        d3 = self.reduce3(torch.cat([d3, e3], dim=1))
        d3 = self.decoder3(d3)

        d2 = self.prompt2(d3)
        d2 = self.up2(d2)
        d2 = self.reduce2(torch.cat([d2, e2], dim=1))
        d2 = self.decoder2(d2)

        d1 = self.prompt1(d2)
        d1 = self.up1(d1)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.decoder1(d1)
        d1 = self.refinement(d1)

        # Global residual: the network predicts the clean residual to add back.
        return self.output(d1) + inp


if __name__ == '__main__':
    net = PromptIR()
    params = sum(p.numel() for p in net.parameters())
    print(f'PromptIR trainable parameters: {params / 1e6:.2f} M')
    for size in (128, 256):
        sample = torch.randn(1, 3, size, size)
        with torch.no_grad():
            out = net(sample)
        assert out.shape == sample.shape, (out.shape, sample.shape)
        print(f'input {tuple(sample.shape)} -> output {tuple(out.shape)} OK')
