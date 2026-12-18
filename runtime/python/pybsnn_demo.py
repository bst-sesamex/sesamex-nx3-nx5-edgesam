#!/usr/bin/env python3
"""Three-stage EdgeSAM / EdgeSAM-3x PyBSNN demo for Black Sesame Aura (C1200).

Pipeline:
  1. Encoder Part 1 (NPU, WHD UINT8 BGR planar 1024x1024 -> INT16 DWH [96, 128, 128])
  2. Encoder Part 2 (NPU, INT8 DWH [96, 128, 128] -> INT16 DWH [256, 64, 64])
  3. Prompt Encoder (CPU, < 0.05 ms, loads 6144-byte <variant>_prompt_weights.bin)
  4. Mask Decoder   (NPU, INT8 WHD [64, 64, 256] + INT16 WHD [2, 1, 256] -> INT16 DWH [4, 256, 256])

Run repo-root `source init_env.sh` on the C1200 board before executing.
"""

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

try:
    import pybsnn
except ImportError as exc:
    raise RuntimeError("pybsnn not found. Run repo-root `source init_env.sh` on Aura C1200 first.") from exc

IMG_SIZE = 1024
PAD_BGR = (104, 116, 124)
ALL_VARIANTS = ["edge_sam", "edge_sam_3x"]


def load_prompt_weights_bin(path: str):
    raw = np.fromfile(path, dtype="<f4")
    if raw.size != 2 * 128 + 4 * 256 + 256:
        raise ValueError(f"Unexpected prompt weights size: {raw.size} floats in {path}")
    pe_matrix = raw[:256].reshape(2, 128)
    point_embeddings = raw[256 : 256 + 1024].reshape(4, 256)
    not_a_point = raw[1280:].reshape(1, 256)
    return pe_matrix, point_embeddings, not_a_point


def get_preprocess_shape(oldh: int, oldw: int):
    scale = IMG_SIZE * 1.0 / max(oldh, oldw)
    return int(oldh * scale + 0.5), int(oldw * scale + 0.5)


def preprocess_bgr_planar(img_bgr: np.ndarray):
    oh, ow = img_bgr.shape[:2]
    nh, nw = get_preprocess_shape(oh, ow)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.empty((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    canvas[:, :, 0] = PAD_BGR[0]
    canvas[:, :, 1] = PAD_BGR[1]
    canvas[:, :, 2] = PAD_BGR[2]
    canvas[:nh, :nw, :] = resized
    planar = np.ascontiguousarray(canvas.transpose(2, 0, 1))
    return planar.reshape(-1), (nh, nw)


def _detect_platform() -> str:
    env = os.environ.get("BST_PLATFORM", "").strip().lower()
    if env in ("a1000", "c1200"):
        return env
    parts = []
    for p in ("/proc/device-tree/compatible", "/proc/device-tree/model", "/etc/os-release"):
        try:
            with open(p, "rb") as f:
                parts.append(f.read().decode("utf-8", errors="ignore"))
        except OSError:
            pass
    try:
        parts.append(" ".join(os.uname()))
    except AttributeError:
        pass
    return "a1000" if "a1000" in " ".join(parts).lower() else "c1200"


def load_meta(model_dir: str):
    metas = sorted(glob.glob(os.path.join(model_dir, "*.meta")))
    if not metas:
        raise FileNotFoundError(f"No .meta found in {model_dir}")
    with open(metas[0], "r", encoding="utf-8") as f:
        return json.load(f), metas[0]


def quantize_to_bytes(arr: np.ndarray, scale: float, dtype_str: str) -> np.ndarray:
    if dtype_str == "INT16":
        q = np.clip(np.floor(arr / scale + 0.5), -32768, 32767).astype(np.int16)
    elif dtype_str == "UINT8":
        q = np.clip(np.floor(arr / scale + 0.5), 0, 255).astype(np.uint8)
    else:
        q = np.clip(np.floor(arr / scale + 0.5), -128, 127).astype(np.int8)
    return np.ascontiguousarray(q).reshape(-1).view(np.uint8)


def encode_prompt(coords_1024, labels, pe_matrix, point_embeddings, not_a_point):
    coords = 2.0 * ((coords_1024.astype(np.float32) + 0.5) / float(IMG_SIZE)) - 1.0
    proj = (2.0 * np.pi) * (coords @ pe_matrix)
    emb = np.concatenate([np.sin(proj), np.cos(proj)], axis=-1)  # (2, 256)
    out = emb.copy()
    for i, lbl in enumerate(labels):
        if lbl == -1:
            out[i] = not_a_point[0]
        elif 0 <= lbl < 4:
            out[i] = out[i] + point_embeddings[lbl]
    return out  # (2, 256)


def stability_score(masks: np.ndarray, thresh: float = 0.0, offset: float = 1.0):
    inter = (masks > (thresh + offset)).sum(axis=(-2, -1)).astype(np.float32)
    uni = (masks > (thresh - offset)).sum(axis=(-2, -1)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        sc = inter / uni
    return np.nan_to_num(sc, nan=-1.0)


def run_variant(
    variant: str,
    model_root: str,
    img_path: str,
    out_path: str,
    box_str: str = None,
    point_str: str = None,
    enc1_dir: str = None,
    enc2_dir: str = None,
    dec_dir: str = None,
    pw_path: str = None,
):
    plat = "a1000" if os.path.basename(os.path.normpath(model_root)) == "a1000" else "c1200"
    enc1_dir = enc1_dir or os.path.join(model_root, f"{variant}_encoder_part1-{plat}")
    enc2_dir = enc2_dir or os.path.join(model_root, f"{variant}_encoder_part2-{plat}")
    dec_dir = dec_dir or os.path.join(model_root, f"{variant}_decoder-{plat}")
    pw_cand = os.path.join(model_root, f"{variant}_prompt_weights.bin")
    if not os.path.exists(pw_cand):
        pw_cand = os.path.normpath(os.path.join(model_root, "..", "c1200", f"{variant}_prompt_weights.bin"))
    pw_path = pw_path or pw_cand

    pe_mat, pt_emb, not_pt = load_prompt_weights_bin(pw_path)
    load_meta(enc1_dir)
    m2_meta, _ = load_meta(enc2_dir)
    md_meta, _ = load_meta(dec_dir)

    enc1 = pybsnn.BSNNLite(enc1_dir)
    enc2 = pybsnn.BSNNLite(enc2_dir)
    dec = pybsnn.BSNNLite(dec_dir)

    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read input image: {img_path}")
    oh, ow = img.shape[:2]
    inp_bytes, (nh, nw) = preprocess_bgr_planar(img)

    t0 = time.monotonic()
    # Stage 1: Encoder Part 1
    out1 = enc1.inference([inp_bytes])[0]  # float32 HWC [128, 128, 96]

    # Stage 2: Encoder Part 2
    in2_info = m2_meta["in_tensors"]["tensor_0"]
    in2_bytes = quantize_to_bytes(out1, in2_info["dequant_scale"][0], in2_info["dtype"])
    out2 = enc2.inference([in2_bytes])[0]  # float32 HWC [64, 64, 256]

    # Stage 3: Decoder inputs (WHD image_embeddings + WHD sparse_prompt_embeddings)
    dec_in0 = md_meta["in_tensors"]["tensor_0"]
    dec_in1 = md_meta["in_tensors"]["tensor_1"]
    emb_chw = np.ascontiguousarray(out2.reshape(64, 64, 256).transpose(2, 0, 1))
    emb_bytes = quantize_to_bytes(emb_chw, dec_in0["dequant_scale"][0], dec_in0["dtype"])

    if point_str:
        px, py = [float(v) for v in point_str.split(",")]
        coords = np.array([[px * nw / ow, py * nh / oh], [0.0, 0.0]], dtype=np.float32)
        labels = [1, -1]
    else:
        x1, y1, x2, y2 = [float(v) for v in (box_str or "75,275,1725,850").split(",")]
        coords = np.array([[x1 * nw / ow, y1 * nh / oh], [x2 * nw / ow, y2 * nh / oh]], dtype=np.float32)
        labels = [2, 3]

    sp = encode_prompt(coords, labels, pe_mat, pt_emb, not_pt)  # (2, 256)
    pw_pitch = dec_in1["Dim"]["pitch"][0]
    sp_padded = np.zeros((256, pw_pitch), dtype=np.float32)
    sp_padded[:, :2] = sp.T
    sp_bytes = quantize_to_bytes(sp_padded, dec_in1["dequant_scale"][0], dec_in1["dtype"])

    dec_outs = dec.inference([emb_bytes, sp_bytes])
    masks_hwc = dec_outs[0].reshape(256, 256, -1)[:, :, :4]
    t1 = time.monotonic()

    masks_chw = masks_hwc.transpose(2, 0, 1)
    scores = stability_score(masks_chw)
    best = int(np.argmax(scores))

    up1024 = cv2.resize(masks_hwc[:, :, best], (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    cropped = up1024[:nh, :nw]
    up_orig = cv2.resize(cropped, (ow, oh), interpolation=cv2.INTER_LINEAR)
    mask_bin = up_orig > 0.0

    vis = img.copy()
    color = np.array([255, 144, 30], dtype=np.uint8)
    vis[mask_bin] = (vis[mask_bin] * 0.55 + color * 0.45).astype(np.uint8)
    contours, _ = cv2.findContours(mask_bin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 255), 2)
    if point_str:
        cv2.circle(vis, (int(px), int(py)), 10, (255, 255, 255), -1)
        cv2.circle(vis, (int(px), int(py)), 7, (0, 255, 0), -1)
    else:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, vis)
    print(
        f"[{variant}] PyBSNN done in {(t1 - t0)*1000:.2f} ms | "
        f"best=mask[{best}] stability={scores[best]:.4f} -> {out_path}"
    )


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_plat = _detect_platform()
    default_model_root = os.path.normpath(os.path.join(script_dir, f"../../model/{default_plat}"))
    default_img = os.path.normpath(os.path.join(script_dir, "../../test_data/truck.jpg"))

    parser = argparse.ArgumentParser(description="EdgeSAM / EdgeSAM-3x PyBSNN demo for Aura C1200")
    parser.add_argument("variant", nargs="?", default="edge_sam", choices=ALL_VARIANTS, help="Model variant")
    parser.add_argument("--all", action="store_true", help="Run both edge_sam and edge_sam_3x")
    parser.add_argument("--model-root", default=default_model_root, help="Directory containing *-c1200 models")
    parser.add_argument("--enc1", default=None, help="Explicit Encoder Part 1 model dir")
    parser.add_argument("--enc2", default=None, help="Explicit Encoder Part 2 model dir")
    parser.add_argument("--dec", default=None, help="Explicit Decoder model dir")
    parser.add_argument("--pw", default=None, help="Explicit prompt weights .bin path")
    parser.add_argument("-i", "--input", default=default_img, help="Input image path")
    parser.add_argument("--box", default="75,275,1725,850", help="Box prompt x1,y1,x2,y2")
    parser.add_argument("--point", default=None, help="Foreground point prompt x,y (overrides --box)")
    parser.add_argument("-o", "--output", default=None, help="Output visualization image path")
    args = parser.parse_args()

    out_dir = os.path.join(script_dir, "output")
    if args.all:
        for v in ALL_VARIANTS:
            out_p = os.path.join(out_dir, f"{v}_truck_pybsnn.jpg")
            run_variant(v, args.model_root, args.input, out_p, box_str=args.box, point_str=args.point)
    else:
        suffix = "point" if args.point else "box"
        out_p = args.output or os.path.join(out_dir, f"{args.variant}_truck_{suffix}_pybsnn.jpg")
        run_variant(
            args.variant,
            args.model_root,
            args.input,
            out_p,
            box_str=args.box,
            point_str=args.point,
            enc1_dir=args.enc1,
            enc2_dir=args.enc2,
            dec_dir=args.dec,
            pw_path=args.pw,
        )


if __name__ == "__main__":
    main()
