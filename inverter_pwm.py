"""PWM インバータ ―― オンとオフしかないスイッチから、モータに渡す電圧を作る。

前作（FOC）では「電圧指令 vd, vq を出せば、そのとおりの電圧がかかる」ことにしていた。
実物のインバータが持っているのは、直流の電源（DC バス）と 6 個のスイッチだけ。
スイッチは全開か全閉かしかできない。それでも、速く刻んで オン時間の割合（デューティ）を
変えれば「平均」は自由に作れる。その平均を、モータの巻線 L が積分して受け取る。
これが PWM（パルス幅変調）。

物理はぜんぶ時間領域の差分（オイラー法）。ラプラスも伝達関数も使わない。

  1 本のレッグ（上下スイッチ対）:
    上オン → 出力は Vdc、下オン → 出力は 0。
    切り替えの瞬間は上下同時オンで電源短絡になるので、両方オフの時間
    （デッドタイム）を必ず挟む。その間の出力はスイッチでなく、
    巻線電流の向き（どちらのダイオードが導通するか）が決める。

  三相:
    3 本のレッグの出力からモータの中性点電位（3 相の平均）を引いたものが
    相電圧。3 相共通のオフセット（コモンモード）は中性点ごと動くだけで
    相電圧には現れない ―― これが後半の「電圧のかさ上げ」の種になる。

モータは前作 foc-lab と同じ表面磁石 PMSM（R=0.5Ω, L=2mH, λ=0.03Wb, P=3）。
"""
from __future__ import annotations

import math

import numpy as np

SQRT3 = math.sqrt(3.0)
VDC = 24.0


# ---------------------------------------------------------------------------
# 座標変換（foc-lab と同じ。平衡三相前提・ゼロ相は保持しない）
# ---------------------------------------------------------------------------
def clarke(a, b, c):
    alpha = (2.0 * a - b - c) / 3.0
    beta = (b - c) / SQRT3
    return alpha, beta


def park(alpha, beta, th_e):
    c, s = math.cos(th_e), math.sin(th_e)
    return alpha * c + beta * s, -alpha * s + beta * c


def inv_park(d, q, th_e):
    c, s = math.cos(th_e), math.sin(th_e)
    return d * c - q * s, d * s + q * c


def inv_clarke(alpha, beta):
    a = alpha
    b = -0.5 * alpha + 0.5 * SQRT3 * beta
    c = -0.5 * alpha - 0.5 * SQRT3 * beta
    return a, b, c


# ---------------------------------------------------------------------------
# PI（foc-lab と同じ・簡易アンチワインドアップつき）
# ---------------------------------------------------------------------------
class PI:
    def __init__(self, Kp, Ki=0.0, dt=1.0, out_min=-np.inf, out_max=np.inf):
        if dt <= 0.0:
            raise ValueError("dt は正の値にしてください")
        if out_min > out_max:
            raise ValueError("out_min は out_max 以下にしてください")
        self.Kp, self.Ki, self.dt = Kp, Ki, dt
        self.out_min, self.out_max = out_min, out_max
        self.integral = 0.0

    def update(self, sp, meas, ff=0.0):
        err = sp - meas
        i_trial = self.integral + self.Ki * err * self.dt
        u_unsat = self.Kp * err + i_trial + ff
        u = min(self.out_max, max(self.out_min, u_unsat))
        sat_hi = u_unsat > self.out_max and err > 0
        sat_lo = u_unsat < self.out_min and err < 0
        if not (sat_hi or sat_lo):
            self.integral = i_trial
        return u


# ---------------------------------------------------------------------------
# PMSM（foc-lab と同じ表面磁石。dq 座標でオイラー積分）
# ---------------------------------------------------------------------------
class PMSM:
    def __init__(self, R=0.5, L=2.0e-3, lam=0.03, P=3,
                 J=1.0e-4, B=1.0e-4, dt=5.0e-7):
        if min(R, L, lam, J, dt) <= 0.0 or P < 1:
            raise ValueError("R, L, lam, J, dt は正、P（極対数）は 1 以上にしてください")
        self.R = R
        self.Ld = self.Lq = L
        self.lam = lam
        self.P = P
        self.J, self.B, self.dt = J, B, dt
        self.id = 0.0
        self.iq = 0.0
        self.wm = 0.0
        self.th_m = 0.0

    @property
    def we(self):
        return self.P * self.wm

    @property
    def th_e(self):
        return self.P * self.th_m

    def torque(self):
        return 1.5 * self.P * self.lam * self.iq

    def step(self, vd, vq, load=0.0):
        we = self.we
        did = (vd - self.R * self.id + we * self.Lq * self.iq) / self.Ld
        diq = (vq - self.R * self.iq - we * self.Ld * self.id - we * self.lam) / self.Lq
        self.id += did * self.dt
        self.iq += diq * self.dt
        dwm = (self.torque() - self.B * self.wm - load) / self.J
        self.wm += dwm * self.dt
        self.th_m += self.wm * self.dt

    def i_abc(self):
        al, be = inv_park(self.id, self.iq, self.th_e)
        return inv_clarke(al, be)


# ---------------------------------------------------------------------------
# レッグ 1 本（上下スイッチ対＋デッドタイム）
# ---------------------------------------------------------------------------
class PWMLeg:
    """gate=True で上スイッチを、False で下スイッチを入れたい、という指令を受け取り、
    デッドタイム（両方オフ）を挟んでから実際の出力電圧を返す。

    両方オフの間、巻線電流は行き場を失わない ―― 上下のダイオードのどちらかが
    受け持つ。出力から流れ出す向き（i_out > 0）なら下のダイオードが導通して 0 V、
    流れ込む向きなら上のダイオードが導通して Vdc に張り付く。
    つまりデッドタイム中の電圧は、スイッチでなく電流の向きが決める。
    """

    def __init__(self, Vdc=VDC, dead_time=0.0, dt=5.0e-7):
        if Vdc <= 0.0 or dt <= 0.0 or dead_time < 0.0:
            raise ValueError("Vdc, dt は正、dead_time は 0 以上にしてください")
        self.Vdc, self.Td, self.dt = Vdc, dead_time, dt
        self.on_upper = False      # いま導通しているのが上側か
        self.pending = False       # デッドタイム明けに入る側
        self.dead_left = 0.0

    def step(self, gate_upper, i_out):
        if self.dead_left <= 0.0 and gate_upper != self.on_upper:
            if self.Td <= 0.0:
                self.on_upper = gate_upper
            else:
                self.dead_left = self.Td
                self.pending = gate_upper
        if self.dead_left > 0.0:
            self.dead_left -= self.dt
            if self.dead_left <= 0.0:
                self.on_upper = self.pending
            return self.Vdc if i_out < 0.0 else 0.0
        return self.Vdc if self.on_upper else 0.0


def carrier(frac):
    """三角キャリア。周期の端で 1、中央で 0（デューティとの比較でパルスが中央に寄る）。"""
    return abs(1.0 - 2.0 * frac)


def duties_from_abc(va, vb, vc, Vdc=VDC, injection="none"):
    """相電圧指令 [V] → 各レッグのデューティ [0..1]。

    injection="minmax" は 3 相の最大と最小の真ん中をゼロに寄せるオフセットを
    3 相共通で足す（コモンモード注入）。中性点ごと動くので相電圧は変わらないが、
    デューティの振れ幅に余裕ができ、正弦波のままより大きな相電圧まで出せる。
    """
    if injection == "minmax":
        off = -(max(va, vb, vc) + min(va, vb, vc)) / 2.0
        va, vb, vc = va + off, vb + off, vc + off
    clip = lambda x: min(1.0, max(0.0, x))
    return (clip(0.5 + va / Vdc), clip(0.5 + vb / Vdc), clip(0.5 + vc / Vdc))


# ---------------------------------------------------------------------------
# FOC 電流ループ（foc-lab と同じ設計。制御周期＝キャリア周期）
# ---------------------------------------------------------------------------
class FOC:
    def __init__(self, motor, dt, i_bw_hz=500.0, V_max=VDC / 2.0, I_max=10.0):
        if min(dt, i_bw_hz, V_max, I_max) <= 0.0:
            raise ValueError("dt, i_bw_hz, V_max, I_max は正の値にしてください")
        self.m = motor
        self.V_max, self.I_max = V_max, I_max
        w = 2.0 * math.pi * i_bw_hz
        self.pi_d = PI(motor.Ld * w, motor.R * w, dt=dt, out_min=-V_max, out_max=V_max)
        self.pi_q = PI(motor.Lq * w, motor.R * w, dt=dt, out_min=-V_max, out_max=V_max)

    def update(self, id_ref, iq_ref, id_meas, iq_meas, we):
        ff_d = -we * self.m.Lq * iq_meas
        ff_q = we * self.m.Ld * id_meas + we * self.m.lam
        vd = self.pi_d.update(id_ref, id_meas, ff=ff_d)
        vq = self.pi_q.update(iq_ref, iq_meas, ff=ff_q)
        v = math.hypot(vd, vq)
        if v > self.V_max:
            vd *= self.V_max / v
            vq *= self.V_max / v
        return vd, vq


# ---------------------------------------------------------------------------
# シミュレーション本体：fine な時間刻みでスイッチを回し、キャリア周期ごとに制御
# ---------------------------------------------------------------------------
def simulate(duration, f_sw=10e3, dead_time=0.0, injection="none",
             iq_ref=None, hold_speed=None,
             speed_target=None, spd_bw_hz=40.0, load=0.0,
             vf_amp=None,
             ideal=False, dt=5.0e-7, V_max=None, i_bw_hz=500.0):
    """PWM インバータ＋FOC で PMSM を回す。

    iq_ref を与えると電流ループ単体（hold_speed で回転数固定可）、
    speed_target を与えると外側に速度ループを重ねる。
    vf_amp を与えると電流ループなしのオープンループ（回転子角に同期した
    振幅一定の三相電圧をそのまま指令する）。三つのうちどれか一つ。
    ideal=True はスイッチを使わず指令電圧をそのままかける「平均モデル」
    （デューティのクリップだけは同じに効かせる）。
    """
    if duration <= 0.0 or dt <= 0.0 or f_sw <= 0.0:
        raise ValueError("duration, dt, f_sw は正の値にしてください")
    n_modes = sum(x is not None for x in (iq_ref, speed_target, vf_amp))
    if n_modes != 1:
        raise ValueError("iq_ref / speed_target / vf_amp のどれか一つを指定してください")
    steps_per_sw = int(round(1.0 / (f_sw * dt)))
    if steps_per_sw < 20:
        raise ValueError("dt が粗すぎます（キャリア 1 周期に 20 分割以上）")

    m = PMSM(dt=dt)
    if V_max is None:
        V_max = VDC / SQRT3 if injection == "minmax" else VDC / 2.0
    foc = FOC(m, dt=steps_per_sw * dt, i_bw_hz=i_bw_hz, V_max=V_max, I_max=10.0)
    spd = None
    if speed_target is not None:
        Kt = 1.5 * m.P * m.lam
        w = 2.0 * math.pi * spd_bw_hz
        spd = PI(m.J * w / Kt, m.J * w / Kt * w / 15.0, dt=steps_per_sw * dt,
                 out_min=-foc.I_max, out_max=foc.I_max)

    legs = [PWMLeg(VDC, dead_time, dt) for _ in range(3)]
    n = int(round(duration / dt))
    t = np.arange(n) * dt
    rec = {k: np.zeros(n) for k in
           ("id", "iq", "wm", "ia", "ib", "ic", "va_pole", "va", "iq_ref", "da")}
    duty = (0.5, 0.5, 0.5)
    v_cmd = (0.0, 0.0, 0.0)
    iq_cmd = 0.0

    for k in range(n):
        if hold_speed is not None:         # 回転数固定＝負荷側で速度を握られている状況
            m.wm = hold_speed
            m.th_m = hold_speed * t[k]
        if k % steps_per_sw == 0:          # キャリアの山＝スイッチの切れ目でサンプル＆更新
            id_meas, iq_meas = m.id, m.iq  # 実機なら ia,ib,ic を測って dq へ畳む
            if vf_amp is not None:         # オープンループ：q 軸向きの一定振幅をそのまま
                vd, vq = 0.0, vf_amp
            else:
                if spd is not None:
                    iq_cmd = spd.update(speed_target, m.wm)
                else:
                    iq_cmd = iq_ref(t[k]) if callable(iq_ref) else iq_ref
                vd, vq = foc.update(0.0, iq_cmd, id_meas, iq_meas, m.we)
            al, be = inv_park(vd, vq, m.th_e)
            v_cmd = inv_clarke(al, be)
            duty = duties_from_abc(*v_cmd, injection=injection)

        ia, ib, ic = m.i_abc()
        if ideal:
            poles = tuple((d - 0.5) * VDC + VDC / 2.0 for d in duty)
        else:
            frac = ((k % steps_per_sw) + 0.5) / steps_per_sw
            c = carrier(frac)
            poles = (legs[0].step(duty[0] > c, ia),
                     legs[1].step(duty[1] > c, ib),
                     legs[2].step(duty[2] > c, ic))
        vn = sum(poles) / 3.0
        va, vb, vc = poles[0] - vn, poles[1] - vn, poles[2] - vn
        al, be = clarke(va, vb, vc)
        vd_app, vq_app = park(al, be, m.th_e)
        m.step(vd_app, vq_app, load=load)
        if hold_speed is not None:
            m.wm = hold_speed

        rec["id"][k], rec["iq"][k], rec["wm"][k] = m.id, m.iq, m.wm
        rec["ia"][k], rec["ib"][k], rec["ic"][k] = ia, ib, ic
        rec["va_pole"][k], rec["va"][k] = poles[0], va
        rec["iq_ref"][k], rec["da"][k] = iq_cmd, duty[0]
    rec["t"] = t
    return rec


# ---------------------------------------------------------------------------
# ハーフブリッジ単体のデモ：矩形の列が、RL を通ると正弦波の電流になる
# ---------------------------------------------------------------------------
def half_bridge_demo(f_sw=10e3, f_sine=50.0, duty_amp=0.35,
                     R=0.5, L=2.0e-3, duration=0.04, dt=5.0e-7):
    """レッグ 1 本＋RL 負荷（もう一端はバス中点 Vdc/2）。
    デューティを 50Hz の正弦波で振ると、出力は 0/Vdc の矩形の列のまま、
    電流はほぼ正弦波になる。"""
    if not 0.0 < duty_amp <= 0.5:
        raise ValueError("duty_amp は 0 より大きく 0.5 以下にしてください")
    if min(f_sw, f_sine, R, L, duration, dt) <= 0.0:
        raise ValueError("f_sw, f_sine, R, L, duration, dt は正の値にしてください")
    steps_per_sw = int(round(1.0 / (f_sw * dt)))
    leg = PWMLeg(VDC, 0.0, dt)
    n = int(round(duration / dt))
    t = np.arange(n) * dt
    v = np.zeros(n)
    i = np.zeros(n)
    cur = 0.0
    duty = 0.5
    for k in range(n):
        if k % steps_per_sw == 0:
            duty = 0.5 + duty_amp * math.sin(2.0 * math.pi * f_sine * t[k])
        frac = ((k % steps_per_sw) + 0.5) / steps_per_sw
        vk = leg.step(duty > carrier(frac), cur)
        cur += (vk - VDC / 2.0 - R * cur) / L * dt
        v[k], i[k] = vk, cur
    return dict(t=t, v=v, i=i, duty_amp=duty_amp, f_sw=f_sw, f_sine=f_sine)


# ---------------------------------------------------------------------------
# 計測ヘルパ
# ---------------------------------------------------------------------------
def ripple_pp(x, t, t_from):
    """t_from 以降（定常部）のピークピーク。"""
    w = t >= t_from
    return float(x[w].max() - x[w].min())


def settle_ms(t, x, target, band_frac=0.02):
    band = band_frac * abs(target)
    out = np.where(np.abs(x - target) > band)[0]
    return float(t[out[-1]] * 1e3) if len(out) else 0.0


def fundamental_and_thd(x, t, f0, n_harm=20):
    """整数周期を切り出して基本波振幅と THD を返す（矩形窓 DFT）。"""
    T = 1.0 / f0
    n_cyc = int((t[-1] - t[0]) / T) - 1
    if n_cyc < 1:
        raise ValueError("信号が短すぎます（基本波 2 周期以上必要）")
    dt = t[1] - t[0]
    n = int(round(n_cyc * T / dt))
    seg = x[-n:]
    tt = np.arange(n) * dt
    amps = []
    for h in range(1, n_harm + 1):
        c = 2.0 / n * np.abs(np.sum(seg * np.exp(-2j * np.pi * h * f0 * tt)))
        amps.append(c)
    fund = amps[0]
    thd = math.sqrt(sum(a * a for a in amps[1:])) / fund if fund > 0 else float("nan")
    return fund, thd


def sine_and_ripple(x, t, f0):
    """整数周期を切り出し、f0 の正弦波成分の振幅と、それを除いた残り（リプル）の
    ピークピークを返す。"""
    T = 1.0 / f0
    n_cyc = int((t[-1] - t[0]) / T) - 1
    if n_cyc < 1:
        raise ValueError("信号が短すぎます（基本波 2 周期以上必要）")
    dt = t[1] - t[0]
    n = int(round(n_cyc * T / dt))
    seg = x[-n:]
    tt = np.arange(n) * dt
    c = 2.0 / n * np.sum(seg * np.exp(-2j * np.pi * f0 * tt))
    fit = np.real(c * np.exp(2j * np.pi * f0 * tt)) + seg.mean()
    resid = seg - fit
    return float(np.abs(c)), float(resid.max() - resid.min())


def smooth_mean(x, n):
    """幅 n の移動平均（キャリア 1 周期ぶんを均して「平均の電流」を見る用）。"""
    if n < 1:
        raise ValueError("n は 1 以上にしてください")
    return np.convolve(x, np.ones(n) / n, mode="same")


# ---------------------------------------------------------------------------
# 実験（__main__）：数値は plot_inverter.py の図と同じ計算から出る
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 66)
    print("0. 自己検査：平均は本当にデューティどおりか（レッグ単体・デッドタイムなし）")
    print("-" * 66)
    leg = PWMLeg(VDC, 0.0, 5.0e-7)
    steps = 200                      # 10kHz キャリア 1 周期 = 200 ステップ
    for d in (0.25, 0.50, 0.75):
        vs = [leg.step(d > carrier((k % steps + 0.5) / steps), 1.0)
              for k in range(steps * 50)]
        print(f"   duty={d:.2f} → 平均 {np.mean(vs):6.3f} V（理論 {d * VDC:6.3f} V）")

    print("=" * 66)
    print("1. ハーフブリッジ＋RL：矩形の列から正弦波の電流が生まれる")
    print("-" * 66)
    for fsw in (1e3, 10e3):
        r = half_bridge_demo(f_sw=fsw, duration=0.08)
        w = r["t"] >= 0.02
        amp, rip = sine_and_ripple(r["i"][w], r["t"][w], r["f_sine"])
        print(f"   f_sw={fsw/1e3:4.0f}kHz : 50Hz 成分の振幅 {amp:5.2f} A, "
              f"それを除いたリプル {rip:5.2f} A(pp)")

    print("=" * 66)
    print("2. 三相 PWM ＋ FOC：iq ステップは理想電圧とほぼ同じ・残るのはリプル")
    print("-" * 66)
    ideal = simulate(0.02, iq_ref=6.0, hold_speed=50.0, ideal=True)
    print(f"   理想電圧（平均モデル）: iq 整定 "
          f"{settle_ms(ideal['t'], ideal['iq'], 6.0):.2f} ms, "
          f"定常 iq リプル {ripple_pp(ideal['iq'], ideal['t'], 0.015)*1e3:.1f} mA(pp)")
    for fsw in (2.5e3, 5e3, 10e3, 20e3):
        r = simulate(0.02, f_sw=fsw, iq_ref=6.0, hold_speed=50.0)
        nsw = int(round(1.0 / (fsw * 5.0e-7)))
        iq_avg = smooth_mean(r["iq"], nsw)[nsw:-nsw]   # 移動平均の端は捨てる
        print(f"   f_sw={fsw/1e3:5.1f}kHz : iq(平均) 整定 "
              f"{settle_ms(r['t'][nsw:-nsw], iq_avg, 6.0):5.2f} ms, "
              f"定常 iq リプル {ripple_pp(r['iq'], r['t'], 0.015)*1e3:6.1f} mA(pp), "
              f"id リプル {ripple_pp(r['id'], r['t'], 0.015)*1e3:6.1f} mA(pp)")

    print("=" * 66)
    print("3. デッドタイム：短絡よけの数 µs が、低速の電流波形をゆがめる")
    print("-" * 66)
    f_e = 3 * 20.0 / (2 * math.pi)     # 電気周波数 = P·ωm/2π ≈ 9.5 Hz
    print("   [オープンループ（振幅 4.5V 固定）＝歪みが素通しで見える]")
    for td in (0.0, 2e-6, 4e-6):
        r = simulate(0.45, f_sw=10e3, dead_time=td, vf_amp=4.5, hold_speed=20.0)
        fund, thd = fundamental_and_thd(r["ia"], r["t"], f_e)
        dv = VDC * td * 10e3
        print(f"     Td={td*1e6:3.1f}µs : 相電流 基本波 {fund:5.3f} A, THD {thd*100:5.1f} %"
              f"   （電圧の食われ幅の目安 Vdc·Td·f_sw = {dv:4.2f} V）")
    print("   [FOC 電流ループあり（iq=2A 指令）＝ループが歪みをかなり吸収する]")
    for td in (0.0, 2e-6, 4e-6):
        r = simulate(0.45, f_sw=10e3, dead_time=td, iq_ref=2.0, hold_speed=20.0)
        fund, thd = fundamental_and_thd(r["ia"], r["t"], f_e)
        print(f"     Td={td*1e6:3.1f}µs : 相電流 基本波 {fund:5.3f} A, THD {thd*100:5.1f} %")

    print("=" * 66)
    print("4. 電圧のかさ上げ：コモンモード注入で最高速の天井が +15% 上がる")
    print("-" * 66)
    for inj, name in (("none", "正弦波のまま  "), ("minmax", "minmax 注入")):
        r = simulate(0.25, f_sw=10e3, injection=inj, speed_target=170.0)
        w_final = float(r["wm"][r["t"] >= 0.20].mean())
        print(f"   {name} : 到達速度 {w_final:6.1f} rad/s "
              f"（電圧上限 {VDC/2 if inj == 'none' else VDC/SQRT3:5.2f} V）")
    print("   （理論値: 12.00V/(λ·P)=133, 13.86V/(λ·P)=154 rad/s 付近・摩擦と R·i で少し下がる）")
