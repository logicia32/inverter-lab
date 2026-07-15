"""inverter_pwm.py の実験を図にする（4 枚）。ラベルは英語（フォント事情に依存しない）。

  onoff_to_sine.png : ハーフブリッジ。矩形の列（0/24V）から正弦波の電流が生まれる
  ripple.png        : 三相 PWM ＋ FOC。平均は理想電圧と同じ・残るのはリプル（f_sw で縮む）
  deadtime.png      : デッドタイムの歪み（オープンループでは素通し・FOC がかなりすくう）
  ceiling.png       : コモンモード注入で電圧の天井が +15%（最高速がそのぶん伸びる）
"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from inverter_pwm import (VDC, SQRT3, half_bridge_demo, simulate,
                          smooth_mean, fundamental_and_thd)

DPI = 140


def fig_onoff_to_sine():
    r1 = half_bridge_demo(f_sw=1e3, duration=0.10)
    r2 = half_bridge_demo(f_sw=10e3, duration=0.10)
    w = (r1["t"] >= 0.040) & (r1["t"] < 0.080)   # 定常の 50Hz 2 周期ぶん（端は避ける）
    t_ms = r1["t"][w] * 1e3

    fig, ax = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    ax[0].plot(t_ms, r1["v"][w], lw=0.5, color="0.65",
               label="switched output (0 / 24 V)")
    n_sw = int(round(1.0 / (1e3 * 5.0e-7)))
    ax[0].plot(t_ms, smooth_mean(r1["v"], n_sw)[w], lw=2.0, color="tab:blue",
               label="average over one carrier period")
    cmd = VDC / 2 + r1["duty_amp"] * VDC * np.sin(2 * np.pi * 50.0 * r1["t"][w])
    ax[0].plot(t_ms, cmd, lw=1.2, ls="--", color="tab:red", label="commanded average")
    ax[0].set_ylabel("voltage [V]")
    ax[0].set_title("Half-bridge, f_sw = 1 kHz: the output is only ever 0 V or 24 V")
    ax[0].legend(loc="upper right", fontsize=8)

    ax[1].plot(t_ms, r1["i"][w], lw=1.0, color="tab:orange",
               label="current, f_sw = 1 kHz")
    ax[1].plot(t_ms, r2["i"][w], lw=1.2, color="tab:green",
               label="current, f_sw = 10 kHz")
    ax[1].set_xlabel("time [ms]")
    ax[1].set_ylabel("current [A]")
    ax[1].set_title("The RL load answers with a sine (faster chopping -> smoother)")
    ax[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig("onoff_to_sine.png", dpi=DPI)
    plt.close(fig)


def fig_ripple():
    ideal = simulate(0.02, iq_ref=6.0, hold_speed=50.0, ideal=True)
    runs = {}
    for fsw in (2.5e3, 5e3, 10e3, 20e3):
        runs[fsw] = simulate(0.02, f_sw=fsw, iq_ref=6.0, hold_speed=50.0)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    t_ms = ideal["t"] * 1e3
    ax[0].plot(t_ms, runs[10e3]["iq"], lw=0.7, color="tab:orange",
               label="PWM inverter, f_sw = 10 kHz")
    ax[0].plot(t_ms, ideal["iq"], lw=1.4, color="tab:blue",
               label="ideal voltage (average model)")
    ax[0].axhline(6.0, color="0.7", lw=0.8, ls=":")
    ax[0].set_xlim(0, 10)
    ax[0].set_xlabel("time [ms]")
    ax[0].set_ylabel("iq [A]")
    ax[0].set_title("iq step 0 -> 6 A: the average follows the ideal response")
    ax[0].legend(loc="lower right", fontsize=8)

    zoom = (ideal["t"] >= 0.015) & (ideal["t"] < 0.017)
    for fsw, color in ((2.5e3, "tab:red"), (10e3, "tab:orange")):
        ax[1].plot(runs[fsw]["t"][zoom] * 1e3, runs[fsw]["iq"][zoom], lw=0.9,
                   color=color, label=f"f_sw = {fsw/1e3:.1f} kHz")
    ax[1].plot(ideal["t"][zoom] * 1e3, ideal["iq"][zoom], lw=1.4,
               color="tab:blue", label="ideal voltage")
    ax[1].set_xlabel("time [ms]")
    ax[1].set_ylabel("iq [A]")
    ax[1].set_title("Steady state zoom: what remains is switching ripple")
    ax[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig("ripple.png", dpi=DPI)
    plt.close(fig)


def fig_deadtime():
    f_e = 3 * 20.0 / (2 * math.pi)
    T_e = 1.0 / f_e
    open_runs = {td: simulate(0.45, f_sw=10e3, dead_time=td,
                              vf_amp=4.5, hold_speed=20.0)
                 for td in (0.0, 4e-6)}
    foc_run = simulate(0.45, f_sw=10e3, dead_time=4e-6, iq_ref=2.0,
                       hold_speed=20.0)

    fig, ax = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True)
    for (td, r), color, lw in zip(open_runs.items(),
                                  ("tab:blue", "tab:red"), (1.6, 1.1)):
        w = r["t"] >= r["t"][-1] - T_e
        fund, thd = fundamental_and_thd(r["ia"], r["t"], f_e)
        ax[0].plot((r["t"][w] - r["t"][w][0]) * 1e3, r["ia"][w], lw=lw, color=color,
                   label=f"Td = {td*1e6:.0f} us  (THD {thd*100:.1f} %)")
    ax[0].axhline(0.0, color="0.8", lw=0.8)
    ax[0].set_ylabel("phase current [A]")
    ax[0].set_title("Open loop (fixed voltage command): dead time distorts "
                    "the current around every zero crossing")
    ax[0].legend(loc="upper right", fontsize=8)

    w = foc_run["t"] >= foc_run["t"][-1] - T_e
    fund, thd = fundamental_and_thd(foc_run["ia"], foc_run["t"], f_e)
    ax[1].plot((foc_run["t"][w] - foc_run["t"][w][0]) * 1e3, foc_run["ia"][w],
               lw=1.1, color="tab:green",
               label=f"Td = 4 us with FOC current loop  (THD {thd*100:.1f} %)")
    ax[1].axhline(0.0, color="0.8", lw=0.8)
    ax[1].set_xlabel("time [ms]  (one electrical cycle)")
    ax[1].set_ylabel("phase current [A]")
    ax[1].set_title("Same dead time, current loop closed: "
                    "the loop absorbs much of it (not all)")
    ax[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig("deadtime.png", dpi=DPI)
    plt.close(fig)


def fig_ceiling():
    runs = {inj: simulate(0.25, f_sw=10e3, injection=inj, speed_target=170.0)
            for inj in ("none", "minmax")}

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for inj, color, label in (("none", "tab:blue", "plain sine PWM"),
                              ("minmax", "tab:red", "min-max injection")):
        r = runs[inj]
        ax[0].plot(r["t"] * 1e3, r["wm"], lw=1.4, color=color, label=label)
    lam_P = 0.03 * 3
    ax[0].axhline(VDC / 2 / lam_P, color="tab:blue", lw=0.8, ls=":",
                  label="12 V / (lambda*P) = 133 rad/s")
    ax[0].axhline(VDC / SQRT3 / lam_P, color="tab:red", lw=0.8, ls=":",
                  label="13.86 V / (lambda*P) = 154 rad/s")
    ax[0].set_xlabel("time [ms]")
    ax[0].set_ylabel("speed [rad/s]")
    ax[0].set_title("No-load speed vs the voltage ceiling")
    ax[0].legend(loc="lower right", fontsize=8)

    for inj, color, label in (("none", "tab:blue", "plain sine (clipped)"),
                              ("minmax", "tab:red", "min-max injection")):
        r = runs[inj]
        w_e = 3 * float(r["wm"][-1])
        T_e = 2 * math.pi / w_e
        w = r["t"] >= r["t"][-1] - T_e
        ax[1].plot((r["t"][w] - r["t"][w][0]) * 1e3, r["da"][w], lw=1.4,
                   color=color, label=label)
    for y in (0.0, 1.0):
        ax[1].axhline(y, color="0.8", lw=0.8)
    ax[1].set_xlabel("time [ms]  (one electrical cycle)")
    ax[1].set_ylabel("duty of leg a")
    ax[1].set_title("Duty of leg a: clipped sine vs saddle")
    ax[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig("ceiling.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    fig_onoff_to_sine()
    print("onoff_to_sine.png")
    fig_ripple()
    print("ripple.png")
    fig_deadtime()
    print("deadtime.png")
    fig_ceiling()
    print("ceiling.png")
