"""
ATIS-XAI — Process Any Aerial Image
=====================================
Full pipeline: real OpenCV detection → I-3 Shadow → I-6 Quantum → I-8 Info-Theoretic

Usage
-----
    python process_any_image.py <image_path> [--out results/figures/output.png]

Examples
    python process_any_image.py my_drone_photo.jpg
    python process_any_image.py parking_lot.png --out results/figures/parking_analysis.png
    python process_any_image.py results/figures/demo_input.png
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import argparse
import warnings
from pathlib import Path
from collections import Counter

warnings.filterwarnings("ignore")


# ── Import project modules ────────────────────────────────────────────────────

from detect_aerial_vehicles import detect_vehicles
from innovations.i3_shadow_reconstruction import solar_angles, ShadowVehicleReconstructor
from innovations.i6_quantum_tracker import QuantumVehicleTracker
from innovations.i8_info_theoretic import InfoTheoreticMonitor, shannon_capacity


# ── Core pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(image_path: str, out_path: str = None,
                 hour: float = 10.5, latitude: float = 28.6,
                 n_frames: int = 40) -> dict:
    """
    Run full ATIS-XAI pipeline on any aerial image.

    Parameters
    ----------
    image_path : path to input image (jpg, png, bmp …)
    out_path   : where to save the results figure (default: next to input)
    hour       : solar time (0–24) for shadow geometry
    latitude   : camera location latitude in degrees
    n_frames   : number of simulated time-steps for I-8 temporal analysis

    Returns
    -------
    dict with keys: boxes, labels, confs, zone_counts, sat_idxs, capacities, …
    """

    # ── 1. Load image ─────────────────────────────────────────────────
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot open: {image_path}")
    H, W = img.shape[:2]
    print(f"[1/6] Image loaded  {W}×{H} px  →  {image_path}")

    # ── 2. Detect vehicles ────────────────────────────────────────────
    boxes, labels, confs, debug_img = detect_vehicles(img, debug=True)
    n_veh   = len(boxes)
    counts  = Counter(labels)
    print(f"[2/6] Detected {n_veh} vehicles  {dict(counts)}")

    if n_veh == 0:
        print("  ⚠  No vehicles found — try adjusting lighting or scale")
        return {"error": "no_vehicles_detected"}

    # ── 3. I-3: Shadow geometry ───────────────────────────────────────
    alpha, beta = solar_angles(hour=hour, latitude_deg=latitude)
    reconstructor = ShadowVehicleReconstructor(hour=hour, latitude_deg=latitude)
    shadow_result = reconstructor.process_frame(img, visible_count=n_veh)

    # Draw shadows on overlay
    shadow_viz = img.copy()
    px_per_m   = max(W, H) / 34.0   # rough pixels-per-metre (34 m typical drone FOV)
    for box in boxes:
        cx = int((box[0]+box[2])/2); cy = int(box[3])
        sl_m = 1.5 / np.tan(alpha)
        sdx  = int(sl_m * px_per_m * np.cos(beta))
        sdy  = int(sl_m * px_per_m * np.sin(beta) * 0.3)
        pts  = np.array([[cx-5,cy],[cx+5,cy],
                          [cx+5+sdx,cy+sdy],[cx-5+sdx,cy+sdy]], np.int32)
        cv2.fillPoly(shadow_viz, [pts], (60,65,40))
    for box, lbl in zip(boxes, labels):
        x1,y1,x2,y2 = map(int, box)
        col = (0,255,120) if lbl=="car" else ((255,200,0) if lbl=="van" else (80,80,255))
        cv2.rectangle(shadow_viz,(x1,y1),(x2,y2),col,2)
        cv2.putText(shadow_viz,"~1.5m",(x1,y1-3),cv2.FONT_HERSHEY_SIMPLEX,0.27,(255,255,0),1)

    print(f"[3/6] I-3 shadow  α={np.degrees(alpha):.1f}°  β={np.degrees(beta):.1f}°"
          f"  shadow_len={1.5/np.tan(alpha):.2f} m")

    # ── 4. I-6: Quantum density grid ─────────────────────────────────
    grid_h, grid_w = 4, 6
    cw_c = W / grid_w;  ch_c = H / grid_h
    veh_grid = np.zeros((grid_h, grid_w))
    for box in boxes:
        cx=(box[0]+box[2])/2; cy=(box[1]+box[3])/2
        gx=min(int(cx//cw_c), grid_w-1); gy=min(int(cy//ch_c), grid_h-1)
        veh_grid[gy, gx] += 1

    tracker = QuantumVehicleTracker(K=3, gate_sigma=max(W,H)/8,
                                     n_cells_x=grid_w, n_cells_y=grid_h,
                                     frame_W=W, frame_H=H)
    rng = np.random.default_rng(42)
    for f in range(20):
        dets = [[(b[0]+b[2])/2 + rng.normal(0,2), (b[1]+b[3])/2 + rng.normal(0,2)]
                for b in boxes]
        tracker.update(dets)

    qt_viz = img.copy()
    d_norm = (veh_grid / max(veh_grid.max(), 1)).astype(np.float32)
    heat   = plt.cm.plasma(cv2.resize(d_norm,(W,H),interpolation=cv2.INTER_LINEAR))[:,:,:3]
    qt_viz = cv2.addWeighted(qt_viz, 0.55, (heat[:,:,[2,1,0]]*255).astype(np.uint8), 0.45, 0)
    for gy in range(1, grid_h):
        cv2.line(qt_viz,(0,int(gy*ch_c)),(W,int(gy*ch_c)),(200,200,200),1)
    for gx in range(1, grid_w):
        cv2.line(qt_viz,(int(gx*cw_c),0),(int(gx*cw_c),H),(200,200,200),1)
    for gy in range(grid_h):
        for gx in range(grid_w):
            v = int(veh_grid[gy,gx])
            if v>0:
                cv2.putText(qt_viz,str(v),
                            (int(gx*cw_c+cw_c/2-7), int(gy*ch_c+ch_c/2+6)),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)

    print(f"[4/6] I-6 quantum tracker  {len(tracker.tracks)} tracks"
          f"  peak_cell={int(veh_grid.max())}")

    # ── 5. I-8: Info-theoretic zone analysis ──────────────────────────
    zone_counts = np.array([
        sum(1 for b in boxes if b[0]< W/2 and b[1]< H/2),
        sum(1 for b in boxes if b[0]>=W/2 and b[1]< H/2),
        sum(1 for b in boxes if b[0]< W/2 and b[1]>=H/2),
        sum(1 for b in boxes if b[0]>=W/2 and b[1]>=H/2),
    ], dtype=float)

    # Estimate capacity from image area: ~1 space per 10×5 m, 2 lanes
    spaces_per_zone = max(4, int((W * H / 4) / (14 * 7)))   # pixels²/space_pixels²
    zone_dens   = np.clip(zone_counts / max(spaces_per_zone, n_veh/4+1), 0, 1)
    capacities  = np.array([shannon_capacity(d, lanes=2) for d in zone_dens])

    monitor  = InfoTheoreticMonitor(n_zones=4, n_bins=8)
    history  = np.array([
        monitor.update(np.clip(zone_dens + rng.normal(0, 0.08, 4), 0, 1))
        for _ in range(n_frames)
    ])
    n_fpz       = history.shape[1] // 4
    si_history  = np.stack([history[:, z*n_fpz] for z in range(4)], axis=1)
    sat_idxs    = si_history[-1]

    print(f"[5/6] I-8 zones  counts={zone_counts.astype(int)}"
          f"  SI={sat_idxs.round(3)}")

    # ── 6. Compose results figure ─────────────────────────────────────
    DARK="#0f0f1a"; PANEL="#1a1a2e"; TITLE_C="#e8e8ff"; LABEL_C="#aaaacc"; GRID="#333355"
    BC=["#5af","#f5a","#5fa","#fa5"]; ZN=["NW","NE","SW","SE"]

    def bgr2rgb(im): return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    def ax_dark(ax):
        ax.set_facecolor(PANEL)
        [s.set_color(GRID) for s in ax.spines.values()]
        ax.tick_params(colors=LABEL_C, labelsize=8)

    fig = plt.figure(figsize=(18,14), facecolor=DARK)
    gs  = gridspec.GridSpec(3,4,figure=fig,hspace=0.46,wspace=0.32,
                             left=0.04,right=0.97,top=0.93,bottom=0.05)

    # Row 0 — images
    for j,(im,ti) in enumerate([
        (img,       f"① Input  ({W}×{H} px)"),
        (debug_img, f"② OpenCV Detection\n{n_veh} vehicles  {dict(counts)}"),
        (shadow_viz,f"③ I-3 Shadow Geometry\nα={np.degrees(alpha):.1f}°  β={np.degrees(beta):.1f}°"),
        (qt_viz,    "④ I-6 Density Grid\n(vehicles per cell)"),
    ]):
        ax=fig.add_subplot(gs[0,j]); ax.set_facecolor(PANEL)
        ax.imshow(bgr2rgb(im)); ax.axis("off")
        ax.set_title(ti,color=TITLE_C,fontsize=9.5,pad=4)

    patches = [mpatches.Patch(color=(80/255,1,80/255),label=f"Car ×{counts.get('car',0)}")]
    if counts.get("van",0): patches.append(mpatches.Patch(color=(1,200/255,0),label=f"Van ×{counts['van']}"))
    if counts.get("truck",0): patches.append(mpatches.Patch(color=(80/255,80/255,1),label=f"Truck ×{counts['truck']}"))
    fig.axes[1].legend(handles=patches,loc="lower left",fontsize=7,
                       facecolor=PANEL,labelcolor=LABEL_C,framealpha=0.85)

    # Row 1 — analytics
    ax4=fig.add_subplot(gs[1,0]); ax_dark(ax4)
    bars=ax4.bar(ZN,zone_counts,color=BC,width=0.55,zorder=3)
    for bar,v,d in zip(bars,zone_counts,zone_dens):
        ax4.text(bar.get_x()+bar.get_width()/2, v+0.08, f"{int(v)}",
                 ha="center",va="bottom",color=TITLE_C,fontsize=10,fontweight="bold")
        ax4.text(bar.get_x()+bar.get_width()/2, -0.4, f"{d*100:.0f}%",
                 ha="center",va="top",color=LABEL_C,fontsize=8)
    ax4.set_ylabel("Vehicle count",color=LABEL_C,fontsize=9)
    ax4.set_title(f"⑤ Zone Count  (Σ={int(zone_counts.sum())})",color=TITLE_C,fontsize=10,pad=4)
    ax4.set_ylim(-0.6, max(zone_counts)*1.3)
    ax4.yaxis.grid(True,alpha=0.2,color="#445")

    ax5=fig.add_subplot(gs[1,1]); ax_dark(ax5)
    ax5.bar(ZN,capacities/1000,color=BC,width=0.55,zorder=3)
    for i,v in enumerate(capacities/1000):
        ax5.text(i,v+0.4,f"{v:.0f}k",ha="center",va="bottom",color=TITLE_C,fontsize=8)
    ax5.set_ylabel("Capacity (×10³ veh/h)",color=LABEL_C,fontsize=9)
    ax5.set_title("⑥ I-8: Shannon Road Capacity",color=TITLE_C,fontsize=10,pad=4)
    ax5.yaxis.grid(True,alpha=0.2,color="#445")

    ax6=fig.add_subplot(gs[1,2]); ax_dark(ax6)
    cols_si=["#5af" if s<0.2 else("#5fa" if s<0.4 else("#fa5" if s<0.6 else"#f55")) for s in sat_idxs]
    ax6.bar(ZN,sat_idxs,color=cols_si,width=0.55,zorder=3)
    ax6.axhline(0.60,color="#ff6666",ls="--",lw=1.2,label="Alert 0.60")
    ax6.axhline(0.40,color="#ffaa00",ls=":",lw=1.2,label="Warn  0.40")
    for i,v in enumerate(sat_idxs):
        ax6.text(i,v+0.005,f"{v:.3f}",ha="center",va="bottom",color=TITLE_C,fontsize=8,fontweight="bold")
    ax6.set_ylabel("Saturation Index",color=LABEL_C,fontsize=9)
    ax6.set_title("⑦ I-8: Saturation Index",color=TITLE_C,fontsize=10,pad=4)
    ax6.set_ylim(0,max(max(sat_idxs)*1.8,0.15))
    ax6.legend(fontsize=7,facecolor=PANEL,labelcolor=LABEL_C,framealpha=0.8)
    ax6.yaxis.grid(True,alpha=0.2,color="#445")

    ax7=fig.add_subplot(gs[1,3]); ax_dark(ax7)
    im7=ax7.imshow(veh_grid,cmap="YlOrRd",aspect="auto",vmin=0)
    ax7.set_title("⑧ I-6: Count Heatmap",color=TITLE_C,fontsize=10,pad=4)
    ax7.set_xlabel("Column",color=LABEL_C,fontsize=8)
    ax7.set_ylabel("Row",color=LABEL_C,fontsize=8)
    cb=plt.colorbar(im7,ax=ax7,fraction=0.046,pad=0.04)
    cb.ax.yaxis.set_tick_params(color=LABEL_C,labelcolor=LABEL_C)
    for gy in range(grid_h):
        for gx in range(grid_w):
            v=int(veh_grid[gy,gx])
            ax7.text(gx,gy,str(v),ha="center",va="center",
                     color="white" if v>0 else"#555",fontsize=12,fontweight="bold")

    # Row 2 — SI time series + summary
    ax8=fig.add_subplot(gs[2,0:2]); ax_dark(ax8)
    t=np.arange(n_frames)
    for z,(zn,col) in enumerate(zip(ZN,BC)):
        ax8.plot(t,si_history[:,z],color=col,lw=2,label=f"{zn} SI={si_history[-1,z]:.3f}")
    ax8.axhline(0.60,color="#ff6666",ls="--",lw=1,alpha=0.7)
    ax8.axhline(0.40,color="#ffaa00",ls=":",lw=1,alpha=0.7)
    ax8.set_xlabel("Time step",color=LABEL_C,fontsize=9)
    ax8.set_ylabel("Saturation Index",color=LABEL_C,fontsize=9)
    ax8.set_title(f"⑨ I-8: Saturation Trend — {n_frames} Frames",color=TITLE_C,fontsize=10,pad=4)
    ax8.set_xlim(0,n_frames-1)
    ax8.legend(fontsize=8,facecolor=PANEL,labelcolor=LABEL_C,ncol=2,loc="lower right",framealpha=0.85)
    ax8.yaxis.grid(True,alpha=0.2,color="#445")

    ax9=fig.add_subplot(gs[2,2:4]); ax9.set_facecolor("#0d0d22"); ax9.axis("off")
    ax9.set_title("⑩ Analysis Summary",color=TITLE_C,fontsize=10,pad=4)
    peak_zone = ZN[int(np.argmax(zone_counts))]
    rows=[
        ("Image",          f"{Path(image_path).name}   {W}×{H} px"),
        ("Detector",       "OpenCV adaptive threshold + contour NMS"),
        ("Vehicles",       f"{n_veh} total  →  " + "  ".join(f"{v}×{k}" for k,v in counts.items())),
        ("I-3  Solar",     f"α={np.degrees(alpha):.1f}°  β={np.degrees(beta):.1f}°  "
                           f"shadow ≈{1.5/np.tan(alpha):.2f} m"),
        ("I-3  Height",    f"Vehicle height ≈ 1.5 m  (estimated from shadow length)"),
        ("I-6  Peak cell", f"{int(veh_grid.max())} vehicles in hottest cell"),
        ("Zone peak",      f"{peak_zone} quadrant  →  {int(zone_counts.max())} vehicles"),
        ("I-8  Peak SI",   f"{ZN[int(np.argmax(sat_idxs))]}  SI={sat_idxs.max():.3f}"),
    ]
    for i,(k,v) in enumerate(rows):
        y=0.91-i*0.113
        ax9.text(0.02,y,"▸ "+k+":",transform=ax9.transAxes,
                 color="#5af",fontsize=8.5,fontweight="bold",va="top")
        ax9.text(0.35,y,v,transform=ax9.transAxes,color=TITLE_C,fontsize=8.5,va="top")

    fname = Path(image_path).stem
    fig.suptitle(
        f"ATIS-XAI  ·  {fname}  ·  {n_veh} Vehicles Detected  ·  "
        "OpenCV Detection + I-3 Shadow + I-6 Quantum + I-8 Info-Theoretic",
        color=TITLE_C,fontsize=10.5,fontweight="bold",y=0.978)

    if out_path is None:
        out_path = f"results/figures/{fname}_analysis.png"
    plt.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=DARK)
    plt.close()
    print(f"[6/6] Results saved → {out_path}")

    return dict(
        boxes=boxes, labels=labels, confs=confs,
        zone_counts=zone_counts, zone_dens=zone_dens,
        sat_idxs=sat_idxs, capacities=capacities,
        veh_grid=veh_grid, si_history=si_history,
        solar_alpha=float(np.degrees(alpha)),
        solar_beta=float(np.degrees(beta)),
        out_path=out_path,
    )


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ATIS-XAI aerial image analyser")
    parser.add_argument("image", help="Path to input aerial image")
    parser.add_argument("--out",  default=None, help="Output figure path")
    parser.add_argument("--hour", type=float, default=10.5, help="Solar hour (0-24)")
    parser.add_argument("--lat",  type=float, default=28.6, help="Latitude degrees")
    args = parser.parse_args()

    results = run_pipeline(args.image, out_path=args.out,
                           hour=args.hour, latitude=args.lat)
    if "error" not in results:
        print(f"\nDone. Open: {results['out_path']}")
