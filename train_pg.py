"""
train_pg.py - train the physics-guided residual U-Net or DeepLabV3.

    python train_pg.py --model unet
    python train_pg.py --model deeplab

Requires the Stage-A features (python pg_common.py). The network receives

  channel 0  signed Stage-A depth for this discharge (training cases:
             leave-one-YEAR-out, so the network learns to correct the same
             kind of error it will see on an unseen year)
  channel 1  pseudo-terrain T (training rasters only)
  channel 2  training flood-envelope flag
  channel 3  x, channel 4 y
  scalars    log peak Q, log hydrograph volume, hours above 50 % peak
             (injected after the last normalisation layer, so no
             normalisation layer can erase them)

and outputs signed depth = channel 0 + residual (last layer zero-initialised).
Loss over the whole training envelope - wet pixels: L1 to HEC-RAS depth
(optionally depth-bin weighted); dry pixels: penalty on positive depth.
This teaches the flood extent; no NoData pixel is treated as a depth.

Outputs: outputs/pg/<model>/models/pg_<model>_best.pth and
         outputs/pg/<model>/metrics/training_history.csv
Existing checkpoints and results are not touched.
"""

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch

import pg_common as pg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["unet", "deeplab"], required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patches-per-case", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--features", choices=["local", "full"], default="local",
                    help="local = no x/y, only log peak Q as scalar "
                         "(default, generalises across years)")
    ap.add_argument("--tag", default="",
                    help="optional suffix for the output folder, e.g. _full")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--bin-weight-power", type=float, default=0.5,
                    help="0 = plain L1; 0.5 = sqrt inverse-frequency weights "
                         "for depth bins (helps shallow and >5 m depths)")
    ap.add_argument("--dry-fraction", type=float, default=0.15,
                    help="share of patches centred on dry envelope pixels")
    ap.add_argument("--device", default="auto", help="auto | cpu | mps")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = pg.pick_device(args.device)
    rng = np.random.default_rng(args.seed)

    fs = pg.FEATURE_SETS[args.features]
    n_ch = fs["channels"]
    out = pg.PG_OUT / (args.model + args.tag)
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "models" / f"pg_{args.model}_best.pth"

    meta = pg.load_case_table()
    feat = pg.build_stage_a_features(meta)
    cfg = feat["config"] or pg.select_stage_a_config(feat, meta)
    policy = cfg["policy"]
    wet_thr = cfg["wet_threshold"]
    train_rows = pg.select_training(meta, policy)
    val_rows = pg.val_scoring_cases(meta)
    r0, r1, c0, c1 = feat["crop"]
    E = feat["E"]
    pg.log(f"Device {device} | Stage-A policy '{policy}' | "
           f"{len(train_rows)} training cases | {len(val_rows)} val cases")
    excluded = meta[(meta.split == "train") &
                    ~meta.set_index(["year", "plan"]).index.isin(
                        train_rows.set_index(["year", "plan"]).index)]
    if len(excluded):
        pg.log("Excluded training cases: " + ", ".join(
            f"Y{a}P{b}" for a, b in zip(excluded.year, excluded.plan)))

    # ---------------- load training cases --------------------------------
    cases = []
    wet_depths = []
    for i, r in enumerate(train_rows.itertuples(), 1):
        d, v, _ = pg.read_raster(r.tif)
        d = d[r0:r1, c0:c1]; v = v[r0:r1, c0:c1] & E
        s_env = pg.stage_a_signed(feat, meta, r._asdict(), cfg,
                                  exclude_years=(r.year,))
        cases.append({"key": (r.year, r.plan), "row": r._asdict(),
                      "d": d.astype(np.float16), "v": v, "s_env": s_env})
        wet_depths.append(d[v][::10])
        if i % 10 == 0:
            pg.log(f"  prepared {i}/{len(train_rows)} training cases")
    wet_depths = np.concatenate(wet_depths)
    depth_scale = float(max(np.percentile(wet_depths, 99), 1.0))
    stats = pg.scalar_stats(meta, policy, fs["scalars"])
    static = pg.static_channels(feat, depth_scale)[:n_ch - 1]

    # Diagnostic: how large is the residual the network must learn?
    # (leave-one-year-out Stage-A error on training cases, wet pixels)
    ae = n = 0.0
    for c in cases:
        d = c["d"].astype(np.float32)[E]; v = c["v"][E]
        p = np.maximum(c["s_env"], 0.0)
        ae += float(np.abs(p - d)[v].sum()); n += float(v.sum())
    pg.log(f"Stage-A leave-one-year-out MAE on training cases: {ae / n:.4f} m "
           "(the error the residual network is trained to remove)")
    counts = np.array([((wet_depths >= lo) & (wet_depths < hi)).sum()
                       for lo, hi in pg.DEPTH_BINS], float)
    freq = counts / counts.sum()
    bin_w = np.where(freq > 0, freq, 1.0) ** (-args.bin_weight_power)
    bin_w = bin_w / (bin_w * freq).sum()          # mean weight = 1
    pg.log(f"Depth scale {depth_scale:.3f} m | bin weights "
           + ", ".join(f"{l}:{w:.2f}" for l, w in zip(pg.BIN_LABELS, bin_w)))

    H, W = E.shape
    for c in cases:
        sA = pg.signed_channel(feat, c["s_env"], depth_scale)
        c["sA"] = sA.astype(np.float16)
        c["scal"] = pg.scalar_vector(c["row"], stats)
        d = c["d"].astype(np.float32); v = c["v"]
        cats = []
        for lo, hi in pg.DEPTH_BINS:
            idx = np.flatnonzero(v & (d >= lo) & (d < hi))
            if len(idx) > 20000:
                idx = rng.choice(idx, 20000, replace=False)
            cats.append(idx)
        dry = np.flatnonzero(E & ~v & (sA * depth_scale > -1.0))
        if len(dry) > 20000:
            dry = rng.choice(dry, 20000, replace=False)
        c["cats"] = cats; c["dry"] = dry
        c["wbin"] = np.zeros(d.shape, np.float16)
        for (lo, hi), w_ in zip(pg.DEPTH_BINS, bin_w):
            c["wbin"][v & (d >= lo) & (d < hi)] = w_
        del c["s_env"]

    def sample(c):
        if len(c["dry"]) and rng.random() < args.dry_fraction:
            idx = c["dry"][rng.integers(len(c["dry"]))]
        else:
            avail = [a for a in c["cats"] if len(a)]
            a = avail[rng.integers(len(avail))]
            idx = a[rng.integers(len(a))]
        cr, cc = divmod(int(idx), W)
        t = int(np.clip(cr - pg.PATCH // 2, 0, H - pg.PATCH))
        l = int(np.clip(cc - pg.PATCH // 2, 0, W - pg.PATCH))
        sl = (slice(t, t + pg.PATCH), slice(l, l + pg.PATCH))
        x = np.concatenate([c["sA"][sl][None].astype(np.float32),
                            static[:, sl[0], sl[1]]])
        return (x, c["scal"], c["d"][sl].astype(np.float32),
                c["v"][sl], E[sl], c["wbin"][sl].astype(np.float32))

    # ---------------- validation cases (full rasters) ---------------------
    val = []
    for r in val_rows.itertuples():
        d, v, _ = pg.read_raster(r.tif)
        s_env = pg.stage_a_signed(feat, meta, r._asdict(), cfg)
        x = np.concatenate([pg.signed_channel(feat, s_env, depth_scale)[None],
                            static])
        val.append({"key": (r.year, r.plan), "x": x,
                    "scal": pg.scalar_vector(r._asdict(), stats),
                    "d": d.astype(np.float16), "v": v})

    model = pg.build_model(args.model, n_scalar=len(fs["scalars"]),
                           n_input=n_ch).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    pg.log(f"Model {args.model}: {n_par / 1e6:.2f} M parameters")

    def validate(thresholds=(wet_thr,)):
        accs = {t: {} for t in thresholds}
        for c in val:
            z = pg.sliding_predict(model, c["x"], c["scal"], device,
                                   stride=pg.PATCH, batch=args.batch)
            dep = np.where(E, np.maximum(z * depth_scale, 0.0), 0.0)
            full = pg.crop_to_full(feat, dep, 0.0)
            for t, acc in accs.items():
                p = np.where(full > t, full, 0.0)
                pg.accumulate(acc, p, c["d"].astype(np.float32), c["v"], t)
        return {t: pg.summarize(a)[0] for t, a in accs.items()}

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2, min_lr=1e-6)

    def save(epoch, m, thr):
        torch.save({
            "model_state_dict": model.state_dict(), "model": args.model,
            "depth_scale": depth_scale, "scalar_stats": stats,
            "stage_a_config": cfg, "wet_threshold": thr,
            "crop": feat["crop"], "best_epoch": epoch,
            "validation": m, "args": vars(args),
            "features": args.features, "n_input": n_ch,
            "input_channels": ["signed_stage_a", "pseudo_terrain",
                               "training_envelope", "x", "y"][:n_ch],
            "scalars": fs["scalars"],
        }, ckpt_path)

    m0 = validate()[wet_thr]
    pg.log(f"Epoch 0 (= Stage A, residual zero): val MAE {m0['MAE_m']:.4f} "
           f"| union MAE {m0['MAE_union_m']:.4f} RMSE "
           f"{m0['RMSE_union_m']:.4f} | CSI {m0['extent_CSI']:.3f}")
    best = m0["MAE_union_m"]; best_epoch = 0; bad = 0
    save(0, m0, wet_thr)
    history = [{"epoch": 0, "train_loss": np.nan, **m0, "lr": args.lr}]

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        order = [i for i in range(len(cases))
                 for _ in range(args.patches_per_case)]
        rng.shuffle(order)
        tot = 0.0; steps = 0
        for b in range(0, len(order), args.batch):
            batch = [sample(cases[i]) for i in order[b:b + args.batch]]
            xb = torch.from_numpy(np.stack([p[0] for p in batch])).to(device)
            sb = torch.from_numpy(np.stack([p[1] for p in batch])).to(device)
            db = torch.from_numpy(np.stack([p[2] for p in batch])).to(device)
            vb = torch.from_numpy(np.stack([p[3] for p in batch])).to(device)
            eb = torch.from_numpy(np.stack([p[4] for p in batch])).to(device)
            wb = torch.from_numpy(np.stack([p[5] for p in batch])).to(device)
            z = model(xb, sb)[:, 0] * depth_scale           # metres, signed
            wet = (vb & eb).float()
            dry = ((~vb) & eb).float()
            loss_map = (z - db).abs() * wb * wet + torch.relu(z) * dry
            loss = loss_map.sum() / (wb * wet + dry).sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item()); steps += 1
        m = validate()[wet_thr]
        sched.step(m["MAE_union_m"])
        lr = opt.param_groups[0]["lr"]
        pg.log(f"Epoch {epoch:02d} | train loss {tot / steps:.4f} m | val "
               f"MAE {m['MAE_m']:.4f} RMSE {m['RMSE_m']:.4f} | union MAE "
               f"{m['MAE_union_m']:.4f} RMSE {m['RMSE_union_m']:.4f} | CSI "
               f"{m['extent_CSI']:.3f} | lr {lr:.2g} | {time.time() - t0:.0f}s")
        history.append({"epoch": epoch, "train_loss": tot / steps, **m,
                        "lr": lr})
        pd.DataFrame(history).to_csv(out / "metrics" /
                                     "training_history.csv", index=False)
        if m["MAE_union_m"] < best - 1e-4:
            best = m["MAE_union_m"]; best_epoch = epoch; bad = 0
            save(epoch, m, wet_thr)
            pg.log("  saved new best checkpoint")
        else:
            bad += 1
            if bad >= args.patience:
                pg.log("Early stopping")
                break

    # choose wet/dry threshold on validation for the best checkpoint
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    res = validate(thresholds=(0.001, 0.02, 0.05, 0.1, 0.2))
    thr = min(res, key=lambda t: res[t]["MAE_union_m"])
    save(ck["best_epoch"], res[thr], thr)
    pd.DataFrame([{"wet_threshold": t, **r} for t, r in res.items()]).to_csv(
        out / "metrics" / "validation_threshold_selection.csv", index=False)
    pg.log(f"Best epoch {ck['best_epoch']} (0 means the network did not beat "
           f"Stage A) | wet threshold {thr} m | val union MAE "
           f"{res[thr]['MAE_union_m']:.4f} m")
    pg.log(f"Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
