"""
Export GeoCLIP model to ONNX format for use with Rust ort crate.

Requirements:
    pip install geoclip torch numpy

Outputs (relative to project root):
    models/clip_encoder.onnx    — ImageEncoder (CLIP vision + MLP head)
    models/gps_gallery.npy      — GPS coordinate gallery [N, 2] float32
    models/gps_embeddings.npy   — L2-normalized location embeddings [N, D] float32

Architecture (confirmed from model inspection):
    model.image_encoder          ImageEncoder (CLIPModel + MLP)
    model.image_encoder.CLIP     HuggingFace CLIPModel
    model.image_encoder.mlp      Sequential(Linear, ReLU, Linear)
    model.gps_gallery            Tensor [N, 2] lat/lon
    model.location_encoder       LocationEncoder (multi-scale capsules)
"""

import os
import sys

import numpy as np
import torch

os.makedirs("models", exist_ok=True)


def main() -> None:
    print("Loading GeoCLIP model...")
    try:
        from geoclip import GeoCLIP
    except ImportError:
        print("ERROR: geoclip not installed. Run: pip install geoclip", file=sys.stderr)
        sys.exit(1)

    model = GeoCLIP()
    model.eval()

    # ── 1. Export image encoder to ONNX ───────────────────────────────────────
    # geoclip's image_encoder.forward calls CLIP.get_image_features() which in
    # some transformers versions returns BaseModelOutputWithPooling instead of a
    # tensor. Bypass by wrapping the three sub-components directly.
    print("Exporting image encoder to ONNX...")

    clip = model.image_encoder.CLIP      # HuggingFace CLIPModel
    mlp  = model.image_encoder.mlp       # Sequential(Linear, ReLU, Linear)

    class ImageEncoderWrapper(torch.nn.Module):
        """Wraps CLIPModel vision path + GeoCLIP MLP head into one exportable module."""
        def __init__(self, vision_model, visual_projection, mlp):
            super().__init__()
            self.vision_model       = vision_model        # CLIPVisionTransformer
            self.visual_projection  = visual_projection   # Linear [hidden → proj_dim]
            self.mlp                = mlp

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            vision_out   = self.vision_model(pixel_values=pixel_values)
            pooled       = vision_out.pooler_output          # [B, hidden_dim]
            projected    = self.visual_projection(pooled)    # [B, proj_dim]
            return self.mlp(projected)                        # [B, D]

    wrapper = ImageEncoderWrapper(clip.vision_model, clip.visual_projection, mlp)
    wrapper.eval()

    dummy = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        test_out = wrapper(dummy)
    embedding_dim = test_out.shape[-1]
    print(f"  Embedding dim: {embedding_dim}")

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            "models/clip_encoder.onnx",
            input_names=["pixel_values"],
            output_names=["embedding"],
            dynamic_axes={"pixel_values": {0: "batch"}, "embedding": {0: "batch"}},
            opset_version=17,
            do_constant_folding=True,
        )
    print("  -> models/clip_encoder.onnx")

    # ── 2. Save GPS gallery ────────────────────────────────────────────────────
    print("Saving GPS gallery...")

    gps_gallery = model.gps_gallery  # Tensor [N, 2]
    gps_np = gps_gallery.detach().cpu().numpy().astype(np.float32)

    assert gps_np.ndim == 2 and gps_np.shape[1] == 2, (
        f"Expected GPS gallery shape [N, 2], got {gps_np.shape}"
    )
    np.save("models/gps_gallery.npy", gps_np)
    print(f"  -> models/gps_gallery.npy  ({gps_np.shape[0]} locations)")

    # ── 3. Pre-compute GPS embeddings via location_encoder ─────────────────────
    # model.location_encoder: takes GPS [B, 2] → embedding [B, D]
    print("Computing GPS embeddings via location_encoder (may take a minute)...")

    location_encoder = model.location_encoder
    location_encoder.eval()

    gps_tensor = gps_gallery.detach()
    batch_size = 512
    all_embs = []

    with torch.no_grad():
        for i in range(0, len(gps_np), batch_size):
            batch = gps_tensor[i : i + batch_size]
            emb = location_encoder(batch)
            all_embs.append(emb.cpu())
            if i % (batch_size * 10) == 0:
                print(f"  {i}/{len(gps_np)}...", end="\r")

    emb_np = torch.cat(all_embs, dim=0).numpy().astype(np.float32)
    print(f"\n  Raw embeddings shape: {emb_np.shape}")

    assert emb_np.shape[0] == gps_np.shape[0], (
        f"Embedding count {emb_np.shape[0]} != GPS count {gps_np.shape[0]}"
    )
    assert emb_np.shape[1] == embedding_dim, (
        f"GPS embedding dim {emb_np.shape[1]} != image embedding dim {embedding_dim}"
    )

    # L2-normalize so Rust can use dot product as cosine similarity
    norms = np.linalg.norm(emb_np, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    emb_np = (emb_np / norms).astype(np.float32)

    np.save("models/gps_embeddings.npy", emb_np)
    print(f"  -> models/gps_embeddings.npy  shape={emb_np.shape}")

    # ── 4. Sanity check ───────────────────────────────────────────────────────
    print("\nSanity check: running full pipeline on dummy image...")
    with torch.no_grad():
        img_emb = wrapper(dummy).cpu().numpy()  # [1, D]
        img_norm = np.linalg.norm(img_emb)
        img_emb_normalized = img_emb / max(img_norm, 1e-8)
        sims = emb_np @ img_emb_normalized.T  # [N, 1]
        top_idx = np.argmax(sims)
        print(f"  Top-1 GPS: lat={gps_np[top_idx, 0]:.4f} lon={gps_np[top_idx, 1]:.4f}")
        print(f"  Top-1 cosine sim: {sims[top_idx, 0]:.4f}")

    print("\nExport complete.")
    print("Files:")
    for f in ["models/clip_encoder.onnx", "models/gps_gallery.npy", "models/gps_embeddings.npy"]:
        size_mb = os.path.getsize(f) / 1024 / 1024
        print(f"  {f}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
