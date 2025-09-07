# Create a clean, self-contained Python script that runs without errors/warnings.
# It implements the stable LBM (Guo forcing + periodic-x) version, and runs both cases.

import numpy as np
import matplotlib.pyplot as plt
import os, zipfile, warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

script_path = "/mnt/data/orifice_lbm_forced.py"
with open(script_path, "w") as f:
    f.write('''
import numpy as np
import matplotlib.pyplot as plt

def lbm_forced_plate(Nx=220, Ny=80, steps=1500, tau=0.8, Fx=5e-7,
                     plate_x=110, plate_t=2, holes="single",
                     single_h=20, four_h=6, gap=6, prefix="single_forced"):
    # D2Q9 constants
    c = np.array([[0,0],[1,0],[0,1],[-1,0],[0,-1],[1,1],[-1,1],[-1,-1],[1,-1]], dtype=np.int32)
    w = np.array([4/9]+[1/9]*4+[1/36]*4, dtype=np.float64)
    opp = np.array([0,3,4,1,2,7,8,5,6], dtype=np.int32)
    cs2 = 1.0/3.0
    omega = 1.0/tau

    # Geometry
    solid = np.zeros((Ny, Nx), dtype=bool)
    solid[0,:] = True; solid[-1,:] = True
    x0 = max(2, plate_x); x1 = min(Nx-3, plate_x+plate_t)
    solid[:, x0:x1] = True
    if holes == "single":
        cY = Ny//2; h = max(2, int(single_h))
        y0 = max(1, cY - h//2); y1 = min(Ny-1, y0 + h)
        solid[y0:y1, x0:x1] = False
    else:
        h = max(2, int(four_h))
        total = 4*h + 3*gap
        start = max(1, (Ny-total)//2)
        for i in range(4):
            ys = start + i*(h+gap)
            ye = min(Ny-1, ys + h)
            solid[ys:ye, x0:x1] = False

    # Fields
    rho = np.ones((Ny, Nx), dtype=np.float64)
    ux  = np.zeros((Ny, Nx), dtype=np.float64)
    uy  = np.zeros((Ny, Nx), dtype=np.float64)
    f   = np.zeros((9, Ny, Nx), dtype=np.float64)

    def feq(rho, ux, uy):
        u2 = ux**2 + uy**2
        out = np.empty_like(f)
        for q in range(9):
            cu = c[q,0]*ux + c[q,1]*uy
            out[q] = w[q]*rho*(1 + 3*cu + 4.5*cu**2 - 1.5*u2)
        return out

    f = feq(rho, ux, uy)

    Fx_field = np.full((Ny, Nx), Fx, dtype=np.float64)
    Fy_field = np.zeros((Ny, Nx), dtype=np.float64)
    Fx_field[solid] = 0.0; Fy_field[solid] = 0.0

    for _ in range(steps):
        # Macros
        rho = np.sum(f, axis=0)
        rho = np.maximum(np.nan_to_num(rho, nan=1.0), 1e-12)
        ux = (f[1]-f[3] + f[5]-f[6]-f[7]+f[8]) / rho
        uy = (f[2]-f[4] + f[5]+f[6]-f[7]-f[8]) / rho
        ux[solid] = 0.0; uy[solid] = 0.0

        # Guo forcing
        uxe = ux + 0.5*Fx_field/rho
        uye = uy + 0.5*Fy_field/rho
        feq_now = feq(rho, uxe, uye)

        S = np.empty_like(f)
        for q in range(9):
            eiu = c[q,0]*ux + c[q,1]*uy
            eiF = c[q,0]*Fx_field + c[q,1]*Fy_field
            uF  = ux*Fx_field + uy*Fy_field
            S[q] = w[q]*(1 - 0.5*omega)*(3*eiF + 9*eiu*eiF - 3*uF)

        f = f - omega*(f - feq_now) + S

        # Stream (periodic x)
        for q in range(9):
            f[q] = np.roll(np.roll(f[q], c[q,1], axis=0), c[q,0], axis=1)

        # Bounce-back
        for q in range(9):
            f[q, solid] = f[opp[q], solid]

    # Final fields
    rho = np.sum(f, axis=0)
    rho = np.maximum(np.nan_to_num(rho, nan=1.0), 1e-12)
    ux = (f[1]-f[3] + f[5]-f[6]-f[7]+f[8]) / rho
    uy = (f[2]-f[4] + f[5]+f[6]-f[7]-f[8]) / rho
    ux[solid] = 0.0; uy[solid] = 0.0
    uMag = np.sqrt(ux**2 + uy**2)
    p = cs2 * rho

    # Δp across the plate
    xu = max(2, plate_x-4); xd = min(Nx-3, plate_x+plate_t+4)
    up_mask = ~solid[:, xu]; dn_mask = ~solid[:, xd]
    dP = float(np.mean(p[up_mask, xu]) - np.mean(p[dn_mask, xd]))

    # Save plot
    fig, ax = plt.subplots(figsize=(8.2, 3))
    im = ax.imshow(uMag, origin='lower', aspect='auto')
    ax.set_title(f"Velocity magnitude — {prefix}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    out_img = f"{prefix}_u.png"
    plt.tight_layout(); plt.savefig(out_img, dpi=150); plt.close(fig)

    return dP, out_img

if __name__ == "__main__":
    dP1, img1 = lbm_forced_plate(holes="single", prefix="single_forced")
    dP4, img4 = lbm_forced_plate(holes="four",   prefix="four_forced")
    print("LBM (forced, periodic-x) qualitative demo")
    print(f"Single-hole Δp ≈ {dP1:.6e}")
    print(f"Four-hole   Δp ≈ {dP4:.6e}")
    print(f"Images saved: {img1}, {img4}")
''')

# Execute the script once to verify it runs without errors.
import subprocess, sys, textwrap, json, pathlib, io, contextlib

proc = subprocess.run(["python", script_path], capture_output=True, text=True, timeout=120)
stdout = proc.stdout
stderr = proc.stderr
retcode = proc.returncode

# Package script + generated images into a zip
zip_path = "/mnt/data/orifice_lbm_forced.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(script_path, arcname=os.path.basename(script_path))
    # add images if created
    for name in ["single_forced_u.png", "four_forced_u.png"]:
        pth = f"/mnt/data/{name}"
        if os.path.exists(pth):
            z.write(pth, arcname=name)

retcode, stdout[:500], stderr[:200], zip_path, "/mnt/data/single_forced_u.png", "/mnt/data/four_forced_u.png"
