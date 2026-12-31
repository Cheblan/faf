# FLUX.2 VAE ground truth (verified on bert, diffusers 0.43.0)

## Config (vae/config.json)
latent_channels=32, block_out_channels=[128,256,512,512], layers_per_block=2,
norm_num_groups=32, SiLU, mid_block_add_attention=true, force_upcast=true,
patch_size=[2,2], batch_norm_eps=1e-4, sample_size=1024, use_quant_conv/use_post_quant_conv=true.
Source checkpoint /home/bert/models/FLUX.2-klein-9B/vae = BF16, 251 tensors (== .faf names, verbatim copy).

## Encoder (3 -> 64, mode = 32)
conv_in k3 3->128 | down_blocks[0..3]: 2x ResnetBlock2D each; downsamplers (pad(0,1,0,1)+k3 s2 p0) on blocks 0,1,2 only
  block0: 128->128 (no shortcut) + ds | block1: 128->256 (shortcut 1x1) + ds | block2: 256->512 (shortcut) + ds | block3: 512->512, no ds
mid_block (512): resnets[0] -> attentions[0] -> resnets[1]; attention = GroupNorm(512,32,eps1e-6) -> to_q/k/v (Linear bias, 512->512)
  -> single-head (heads=512/512=1, dim_head=512) non-causal SDPA scale 1/sqrt(512) -> to_out.0 -> + residual
conv_norm_out GroupNorm(512,32,eps=1e-6) -> SiLU -> conv_out k3 512->64
quant_conv 1x1 64->64.  encode output = DiagonalGaussianDistribution.mode() = mean = first 32 of 64 ch.
Spatial: /8 (3 downsamples). Resnet: GN(eps1e-6)->SiLU->conv1 k3p1 ->GN->SiLU->conv2 k3p1 -> +shortcut(1x1 iff in!=out).

## Decoder (32 -> 3)
post_quant_conv 1x1 32->32 | conv_in k3 32->512
mid_block (512): resnet0 -> attn -> resnet1 (same attention)
up_blocks: [512->512 +upsample] [512->512 +upsample] [512->256 (shortcut) +upsample] [256->128 (shortcut), no upsample]
  3 resnets each (layers_per_block+1); upsample = Upsample2D: nearest 2x -> conv k3 p1 (C->C)
conv_norm_out GroupNorm(128,32) -> SiLU -> conv_out k3 128->3.  NO clamp (raw conv_out).
Spatial: x8 (3 upsamples in up_blocks 0..2).

## DiT latent layout (pipeline_flux2_klein.py, VERIFIED lines 370-398, 460-545, 895-935)
encode: img[B,3,H,W] (RGB [-1,1]) -> vae.encode -> mode [B,32,h,w]
  -> _patchify_latents: view(B,32,h/2,2,w/2,2).permute(0,1,3,5,2,4).reshape(B,128,h/2,w/2)
     token channel ci = c*4 + ph*2 + pw  (c in [0,32), ph,pw in {0,1})
  -> bn normalize (affine=False): (x - running_mean) / sqrt(running_var + 1e-4)   [vae.bn stats, 128 ch]
  -> _pack_latents: [B,128,H2,W2] -> [B, H2*W2, 128], row = h2*W2 + w2 (row-major)
DiT consumes tokens [B, N, 128], N = (H/16)*(W/16).
decode: tokens -> unpack (= row-major reshape [B,128,H2,W2]) -> denorm x*sd+mean -> _unpatchify_latents
  -> [B,32,2H2,2W2] -> vae.decode (post_quant_conv + decoder).
Pixel convention: encode input RGB float [-1,1]; decode output RGB [-1,1] (postprocess (x+1)/2 -> uint8).

## force_upcast
Config flag; diffusers 0.43 AutoencoderKLFlux2 does not consume it in encode/decode (golden: from_pretrained
torch_dtype=float32 = whole VAE fp32). Engine equivalent: BF16 weights + FP32 kernel math (qwen VAE convention).

## Kernels needed (new in kernels/vae.{hip,hpp})
- vae_groupnorm(x,w,b,out,rows,C,groups,eps,act): channels-last GN, one thread per (row,group), C/G <= 16
- im2col_3x3_ks(x,out,H,W,C,k_stride): pad-zero K-stride gather (enc conv_in K=27 -> k_stride 32; WMMA needs K%16==0)
- im2col_3x3_s2(x,out,H,W,C): stride-2 unfold, tap hh=oh*2+kh (pad (0,1,0,1)), Ho=(H-2)/2+1
- vae_patchify_bn / vae_unpatchify_denorm: DiT layout transforms fused with bn stats (FP32 [128])
- vae_slice_cols: mode() = first 32 of 64 ch
Reuse: im2col_3x3, dup_up3d(mode 0 = nearest 2x), vae_attn (single-head fused qkv), act_silu, residual_add,
vision_linear_bias (WMMA, bias on FP32 accum; K%16==0; N=3 ok - grid-guarded), clamp_range (unused: no clamp).
vae_attn smem limit: (n+hd)*4 <= 64KiB -> n <= 15872 at hd=512 (128x128 latents = 16384 EXCEEDS; parity 64x64 ok).
