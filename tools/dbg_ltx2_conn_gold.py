#!/usr/bin/env python3
# Dump the LTX-2.5 connector's golden intermediates (bf16) to localize the engine's audio parity
# mismatch. Loads ONLY the connectors subfolder (no TE/DiT/VAE), replays the golden prompt_embeds +
# prompt_mask, and dumps: proj output, post-register hidden states, block-0 attention output, and
# the final output -- for both the video and audio connectors.
#
# Usage (bert): python3 tools/dbg_ltx2_conn_gold.py --model-dir ... --gold DIR --out DIR

import argparse
import os

import numpy as np
import torch

torch.set_num_threads(32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/home/bert/models/LTX-2.5-Diffusers")
    ap.add_argument("--gold", default="/home/bert/faf-work/ltx2_txt_gold")
    ap.add_argument("--out", default="/home/bert/faf-work/conn_gold_dbg")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from diffusers.models.condition_embedders.condition_embedder_ltx2 import (
        LTX2TextConnectors,
        LTX2ConnectorTransformer1d,
        LTX2TransformerBlock1d,
    )

    conn = LTX2TextConnectors.from_pretrained(
        args.model_dir, subfolder="connectors", torch_dtype=torch.bfloat16
    ).to("cpu").eval()

    pe = torch.from_numpy(np.fromfile(args.gold + "/prompt_embeds.bin", dtype=np.float32)).reshape(1, 256, 188160)
    pm = torch.from_numpy(np.fromfile(args.gold + "/prompt_mask.bin", dtype=np.int32)).reshape(1, 256)
    pe = pe.to(torch.bfloat16)

    def dump(tag, t):
        t.detach().float().cpu().numpy().tofile(os.path.join(args.out, tag + ".bin"))
        print("dumped", tag, tuple(t.shape), flush=True)

    # ---- capture the proj output (connector input) via a pre-hook
    def pre_hook(mod, inp):
        dump(mod._tag + "_proj_in", inp[0])

    conn.video_connector._tag = "v"
    conn.audio_connector._tag = "a"
    conn.video_connector.register_forward_pre_hook(pre_hook)
    conn.audio_connector.register_forward_pre_hook(pre_hook)

    # ---- capture post-register hidden states + per-block outputs by wrapping the connector forward
    orig_fwd = LTX2ConnectorTransformer1d.forward

    def patched_fwd(self, hidden_states, attention_mask=None, attn_mask_binarize_threshold=-9000.0):
        tag = self._tag
        # replicate the register replacement to capture its output
        if self.learnable_registers is not None:
            seq_len = hidden_states.shape[1]
            num_register_repeats = seq_len // self.num_learnable_registers
            registers = (
                self.learnable_registers.unsqueeze(0)
                .expand(num_register_repeats, -1, -1)
                .reshape(seq_len, -1)
            )
            binary_attn_mask = (attention_mask >= attn_mask_binarize_threshold).int()
            if binary_attn_mask.ndim == 4:
                binary_attn_mask = binary_attn_mask.squeeze(1).squeeze(1)
            order = torch.argsort(1 - binary_attn_mask, dim=1, stable=True)
            front_aligned = torch.gather(
                hidden_states, 1, order.unsqueeze(-1).expand(-1, -1, hidden_states.shape[-1])
            )
            num_valid = binary_attn_mask.sum(dim=1, keepdim=True)
            positions = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
            front_mask = (positions < num_valid).unsqueeze(-1)
            registers_expanded = registers.unsqueeze(0).expand(hidden_states.shape[0], -1, -1)
            hidden_states = torch.where(front_mask, front_aligned, registers_expanded.to(hidden_states.dtype))
            dump(tag + "_reg", hidden_states)
            attention_mask = torch.zeros_like(attention_mask)
        # run the blocks manually so we can dump block-0 attention + per-block output
        rotary_emb = self.rope(hidden_states.shape[0], hidden_states.shape[1], device=hidden_states.device)
        for bi, block in enumerate(self.transformer_blocks):
            norm1 = block.norm1(hidden_states)
            attn_out = block.attn1(
                norm1, attention_mask=attention_mask, query_rotary_emb=rotary_emb
            )
            if bi == 0:
                dump(tag + "_blk0_attn", attn_out)
            hidden_states = hidden_states + attn_out
            norm2 = block.norm2(hidden_states)
            ff_out = block.ff(norm2)
            hidden_states = hidden_states + ff_out
            dump(tag + f"_blk{bi}_out", hidden_states)
        hidden_states = self.norm_out(hidden_states)
        dump(tag + "_out", hidden_states)
        return hidden_states, attention_mask

    LTX2ConnectorTransformer1d.forward = patched_fwd

    with torch.no_grad():
        vt, at, amask = conn(pe, pm, padding_side="left")
    dump("v_final", vt)
    dump("a_final", at)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
