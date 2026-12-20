"""
golf_rules.py  (새 파일) - 화면 표시용 골프 규칙. 모델 입력·학습·예측에는 쓰지 않는다 (Unity/viser 데모 전용).

MediaPipe 좌표를 캐릭터에 입히면 골프에서 당연한 것들이 지켜지지 않았다 (테스트 영상 39개에서 잰 값).
  - 앞발(오른손잡이의 왼발)이 스윙 중 3~46 cm 움직임            -> 규칙 1
  - 얼굴 점의 방향을 믿을 수 없어 머리가 제멋대로 돎             -> 규칙 2
  - 피니시 자세가 손이 가려져 흔들리거나 바로 풀림               -> 규칙 3
측정값이 아니라 골프 지식으로 넣는 규칙이므로, 원래 좌표와 다르다는 점을 보고서에 적는다.

규칙 1 (발)   앞발은 처음부터 끝까지 바닥의 같은 자리. 뒷발은 임팩트까지 같은 자리, 임팩트 뒤에는 발끝을 바닥에 둔 채
              좌표가 가리키는 만큼만 뒤꿈치가 들림.
규칙 2 (머리) 임팩트까지 공을 본다. 임팩트 뒤에는 손이 피니시로 올라가는 만큼 목표 방향으로 돌아간다
              (손이 안 올라가는 퍼트는 끝까지 공을 봄). 얼굴 점 11개(0~10)는 이 방향으로 새로 만든다.
규칙 4 (척추) 어드레스에서 숙인 상체 각도를 임팩트까지 유지한다 (앞뒤 방향만. 좌우 움직임과 회전은 좌표 그대로).
규칙 5 (팔)   앞팔은 임팩트까지 곧게 편다. 뒷손은 그 옆에 붙는다.
규칙 6 (피니시 팔) 손이 어깨보다 높이 올라가는 피니시에서 손을 앞어깨 위·머리 뒤로 당기고 팔꿈치를 접는다.
규칙 3 (피니시) 임팩트 뒤 손이 가장 높은 순간의 자세를 0.5초 유지한 뒤 원래 좌표로 돌아간다 (프레임 수는 그대로).
입력/출력: (T, 33, 3), y가 위(+), 단위 m. vis_postprocess.process(golf=True)에서 부른다.
"""
import numpy as np
from scipy.signal import medfilt, savgol_filter

L_FOOT, R_FOOT = [27, 29, 31], [28, 30, 32]      # 발목, 뒤꿈치, 발끝
ADDRESS = 15                                      # 어드레스로 보는 첫 프레임 수


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _smooth_track(x, k=9):
    x = np.stack([medfilt(x[:, c], k) for c in range(x.shape[1])], 1)
    return savgol_filter(x, 9, 2, axis=0) if len(x) >= 9 else x


def _rot(axis, ang):
    """축-각 회전 행렬 (Rodrigues)"""
    a = axis / max(np.linalg.norm(axis), 1e-9)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def swing_info(m, fps=30.0):
    """임팩트 프레임, 목표 방향(수평), 앞발이 왼발인지. 임팩트 = 두 손이 가장 빠른 프레임 근처에서 손이 어드레스 위치에 가장 가까운 프레임."""
    hands = _smooth_track((m[:, 15] + m[:, 16]) / 2, 5)
    v = np.gradient(hands, axis=0)
    speed = np.linalg.norm(v, axis=1)
    speed[:10] = 0
    peak = int(speed.argmax())
    r = max(2, int(round(5 * fps / 30)))
    lo, hi = max(0, peak - r), min(len(m), peak + r + 1)
    addr = np.median(hands[:ADDRESS], 0)
    impact = lo + int(np.linalg.norm(hands[lo:hi] - addr, axis=1).argmin())
    t = v[max(0, impact - 2):impact + 3].mean(0)
    t[1] = 0
    target = _unit(t)
    feet_lr = np.median(m[:ADDRESS, L_FOOT].mean(1) - m[:ADDRESS, R_FOOT].mean(1), 0)
    lead_left = bool(np.dot(feet_lr, target) > 0)   # 목표 쪽에 있는 발이 앞발
    return impact, target, lead_left


def body_axes(m, impact, fps=30.0):
    """어드레스 프레임들, 사람의 오른쪽·앞 방향(수평), 좌표계의 좌우 규칙(sign).
    어드레스 = 임팩트 전, 손이 느리고(최고 속도의 15% 미만) 낮은(가장 낮을 때 +15 cm 안) 프레임 중 마지막 15개."""
    hands = _smooth_track((m[:, 15] + m[:, 16]) / 2, 5)
    speed = np.linalg.norm(np.gradient(hands, axis=0), axis=1)
    end = max(ADDRESS, impact - int(round(0.3 * fps)))
    ok = (speed[:end] < 0.15 * speed.max()) & (hands[:end, 1] < hands[:end, 1].min() + 0.15)
    idx = np.flatnonzero(ok)[-ADDRESS:]
    if len(idx) < 5:
        idx = np.arange(min(ADDRESS, len(m)))
    ear = np.median(m[:, 8] - m[:, 7], 0)
    nose = np.median(m[:, 0] - (m[:, 7] + m[:, 8]) / 2, 0)
    sign = 1.0 if np.dot(np.cross(ear, [0, 1.0, 0]), nose) > 0 else -1.0
    right = np.median(m[idx, 24] - m[idx, 23], 0)
    right[1] = 0
    right = _unit(right)
    fwd = sign * np.cross(right, [0, 1.0, 0])
    return dict(addr=idx, right=right, fwd=fwd, sign=sign)


def finish_weight(m, impact):
    """임팩트 뒤 피니시로 넘어간 정도 0~1 = 손이 임팩트 높이에서 어깨 높이까지 올라간 정도 (되돌아가지 않음). 임팩트 전은 0."""
    hands = _smooth_track((m[:, 15] + m[:, 16]) / 2, 5)
    sh = (m[:, 11] + m[:, 12]) / 2
    rise = (hands[:, 1] - hands[impact, 1]) / max(sh[impact, 1] - hands[impact, 1], 0.05)
    w = np.zeros(len(m))
    w[impact:] = np.maximum.accumulate(np.clip(rise[impact:], 0, 1))
    return w * w * (3 - 2 * w)


def address_lean(m, fps=30.0):
    """어드레스 때 상체가 앞으로 숙인 각도(도). m은 despike + anchor_feet까지 한 좌표."""
    impact, _, _ = swing_info(m, fps)
    ax = body_axes(m, impact, fps)
    idx = ax["addr"]
    v = _smooth_track((m[:, 11] + m[:, 12]) / 2)[idx] - _smooth_track((m[:, 23] + m[:, 24]) / 2)[idx]
    return float(np.degrees(np.median(np.arctan2(v @ ax["fwd"], v[:, 1]))))


def fix_spine(m, ax, w, lean_ref=None):
    """규칙 4 (척추 각도). 골프는 어드레스에서 숙인 상체 각도를 임팩트까지 유지한다. 그런데 앞으로 숙인 정도는 카메라에서 보면
    깊이 방향이라 추정이 크게 흔들린다(정면 영상 하나에서 어드레스 43도 -> 백스윙 중 5도). 그래서 임팩트까지는
    골반이 발보다 앞에 나온 거리와 어깨가 골반보다 앞에 나온 거리를 어드레스 값으로 고정하고(상체 길이도 유지),
    임팩트 뒤에는 피니시로 넘어가는 만큼(w) 원래 좌표로 돌아간다. 좌우 움직임과 회전은 그대로 둔다."""
    fwd, idx = ax["fwd"], ax["addr"]
    feet = m[idx][:, L_FOOT + R_FOOT].mean((0, 1))
    hip = _smooth_track((m[:, 23] + m[:, 24]) / 2)
    sh = _smooth_track((m[:, 11] + m[:, 12]) / 2)
    a_hip = np.median((hip[idx] - feet) @ fwd)
    a_sh = np.median((sh[idx] - hip[idx]) @ fwd)
    L = np.median(np.linalg.norm(sh[idx] - hip[idx], axis=1))
    # lean_ref(도)를 주면 이 영상의 추정값 대신 그 각도로 고정한다. 숙인 각도는 측면에서 찍어야 화면에 그대로 보이므로
    # 정면·사선 영상에는 측면 영상에서 잰 값을 넣는다
    if lean_ref is not None:
        a_sh = L * np.sin(np.radians(lean_ref))
    out = m.copy()
    k = (1 - w)[:, None]
    d_hip = (a_hip - (hip - feet) @ fwd)[:, None] * fwd[None] * k
    out[:, :27] += d_hip[:, None, :]
    v = sh - hip
    f_now = v @ fwd
    side = v - f_now[:, None] * fwd[None]
    side[:, 1] = 0
    up_new = np.sqrt(np.maximum(L * L - a_sh * a_sh - (side ** 2).sum(1), 0.01))
    d_sh = ((a_sh - f_now)[:, None] * fwd[None] + (up_new - v[:, 1])[:, None] * np.array([0, 1.0, 0])[None]) * k
    out[:, :23] += d_sh[:, None, :]
    return out


def fix_arms(m, ax, w, lead_left, grip=0.12):
    """규칙 5 (팔). 골프는 앞팔(오른손잡이의 왼팔)을 어드레스부터 임팩트까지 편 채로 휘두르고 뒷팔이 접힌다.
    좌표의 팔꿈치는 깊이 오차로 프레임마다 접히는 방향이 바뀌어 팔이 채찍처럼 보였다. 그래서 임팩트까지는
    앞팔을 어깨→손 방향으로 곧게 펴고(팔 길이는 어드레스 값), 뒷손은 그 옆(grip m)에 둔다. 뒷팔꿈치는 좌표 그대로.
    임팩트 뒤에는 피니시로 넘어가는 만큼(w) 원래 좌표로 돌아간다."""
    (ls, le, lw, lh), (ts, te, tw, th) = ((11, 13, 15, [17, 19, 21]), (12, 14, 16, [18, 20, 22]))
    if not lead_left:
        (ls, le, lw, lh), (ts, te, tw, th) = (ts, te, tw, th), (ls, le, lw, lh)
    idx = ax["addr"]
    Lu = np.median(np.linalg.norm(m[idx, le] - m[idx, ls], axis=1))
    Lf = np.median(np.linalg.norm(m[idx, lw] - m[idx, le], axis=1))
    out = m.copy()
    k = (1 - w)[:, None]
    d = _unit(_smooth_track((m[:, lw] + m[:, tw]) / 2 - m[:, ls], 5))
    new_e = m[:, ls] + d * Lu
    new_w = m[:, ls] + d * (Lu + Lf) * 0.98
    dw = (new_w - m[:, lw]) * k
    out[:, le] += (new_e - m[:, le]) * k
    out[:, [lw] + lh] += dw[:, None, :]
    g = _unit(m[:, tw] - m[:, lw])
    dt = (out[:, lw] + g * grip - m[:, tw]) * k
    out[:, [tw] + th] += dt[:, None, :]
    return out


def fix_feet(m, impact, lead_left, fps=30.0):
    """규칙 1. 반환: 고친 좌표 (바닥 y=0)"""
    lead, trail = (L_FOOT, R_FOOT) if lead_left else (R_FOOT, L_FOOT)
    T = len(m)
    # 1) 몸 전체를 옮겨 앞발 중심을 한 자리에. 임팩트 전에는 두 발이 모두 고정이므로 두 발 평균으로(더 안정적) 맞춘다.
    both = _smooth_track(m[:, lead + trail].mean(1))
    one = _smooth_track(m[:, lead].mean(1))
    ramp = np.clip((np.arange(T) - impact) / max(1.0, 6 * fps / 30), 0, 1)[:, None]
    pre = slice(0, max(impact, ADDRESS))
    shift = (1 - ramp) * (both - np.median(both[pre], 0)) + ramp * (one - np.median(one[pre], 0))
    out = m - shift[:, None, :]
    # 2) 앞발 세 점은 임팩트 전 중앙값으로 고정
    ref_lead = np.median(out[pre][:, lead], 0)
    ref_trail = np.median(out[pre][:, trail], 0)
    floor = min(ref_lead[:, 1].min(), ref_trail[:, 1].min())
    for ref in (ref_lead, ref_trail):                 # 뒤꿈치와 발끝을 같은 높이(바닥)에
        ref[1:, 1] = floor
    out[:, lead] = ref_lead
    # 3) 뒷발: 발끝 고정. 임팩트 뒤에는 발끝→발목 방향이 어드레스에서 돌아간 만큼만 발 전체를 발끝 둘레로 돌림
    toe = ref_trail[2]
    d0 = _unit(ref_trail[0] - toe)
    d = _unit(_smooth_track(out[:, trail[0]] - out[:, trail[2]]))
    new = np.repeat(ref_trail[None], T, 0)
    dead = np.radians(8.0)                            # 이보다 작은 변화는 좌표의 떨림으로 봄
    for t in range(impact, T):
        ang = np.arccos(np.clip(np.dot(d0, d[t]), -1, 1))
        ang = max(0.0, ang - dead) * ramp[t, 0]
        if ang <= 0:
            continue
        R = _rot(np.cross(d0, d[t]), ang)
        p = toe + (ref_trail - toe) @ R.T
        p[:, 1] = np.maximum(p[:, 1], ref_trail[:, 1])   # 바닥 아래로는 안 감
        new[t] = p
    # 4) 스윙이 끝나고 걸어 나가면(뒷발 끝이 제자리에서 30 cm 넘게 5프레임 이상 벗어남) 그때부터 뒷발은 좌표를 따른다
    far = np.linalg.norm((_smooth_track(out[:, trail[2]]) - toe)[:, [0, 2]], axis=1) > 0.30
    run = np.convolve(far.astype(float), np.ones(5), "same") >= 5
    run[:impact] = False
    fix_feet.walk = None                              # 걸어 나가기 시작한 프레임 (없으면 None). apply()가 읽어 감
    if run.any():
        r0 = int(run.argmax())
        fix_feet.walk = r0
        rw = np.clip((np.arange(T) - r0) / max(1.0, 9 * fps / 30), 0, 1)
        rw = (rw * rw * (3 - 2 * rw))[:, None, None]
        data = out[:, trail].copy()
        data[:, :, 1] = np.maximum(data[:, :, 1], floor)
        new = (1 - rw) * new + rw * data
    out[:, trail] = new
    out[:, :, 1] -= floor
    return out


def _two_bone(s, p, Lu, Lf, hint):
    """어깨 s, 손목 목표 p, 위팔·아래팔 길이로 팔꿈치 위치를 구한다. 팔꿈치는 hint 쪽으로 굽는다."""
    v = p - s
    D = np.clip(np.linalg.norm(v), 1e-6, (Lu + Lf) * 0.999)
    d = v / max(np.linalg.norm(v), 1e-9)
    p = s + d * D
    a = (Lu * Lu - Lf * Lf + D * D) / (2 * D)
    h = np.sqrt(max(Lu * Lu - a * a, 0.0))
    n = hint - np.dot(hint, d) * d
    n = n / max(np.linalg.norm(n), 1e-9)
    return s + d * a + n * h, p


def fix_finish_arms(m, ax, impact, lead_left, target, grip=0.12, strength=0.85):
    """규칙 6 (피니시 팔). 풀 스윙 피니시에서 손은 앞어깨 위·머리 뒤로 넘어가고 두 팔꿈치가 접힌다. 정면 영상에서는 이
    '머리 뒤로'가 깊이 방향이라 좌표에 거의 안 잡혀, 손이 머리 위로 곧게 뻗은(만세) 자세가 됐다 (팔꿈치 115~160도).
    손이 어깨보다 높이 올라간 만큼만(어깨 높이 0 -> 어깨 위 20 cm 1) 손을 앞어깨 위·뒤쪽 자리로 당기고 팔꿈치를 접는다.
    손이 어깨 높이에서 끝나는 하프·어프로치·퍼트는 건드리지 않는다. 측정값이 아니라 골프 지식으로 넣은 자세."""
    (ls, le, lw, lh), (ts, te, tw, th) = ((11, 13, 15, [17, 19, 21]), (12, 14, 16, [18, 20, 22]))
    if not lead_left:
        (ls, le, lw, lh), (ts, te, tw, th) = (ts, te, tw, th), (ls, le, lw, lh)
    idx = ax["addr"]
    med = lambda a, b: np.median(np.linalg.norm(m[idx, a] - m[idx, b], axis=1))
    T = len(m)
    up = np.array([0, 1.0, 0])
    hands = _smooth_track((m[:, lw] + m[:, tw]) / 2, 5)
    shc = _smooth_track((m[:, ls] + m[:, ts]) / 2, 5)
    wf = np.clip((hands[:, 1] - shc[:, 1]) / 0.20, 0, 1)
    wf = wf * wf * (3 - 2 * wf)
    wf[:impact + 1] = 0
    if wf.max() <= 0:
        return m
    # 방향은 프레임마다 어깨에서 구하지 않고 고정한다 (피니시에서 어깨선의 깊이가 흔들려 손 자리가 프레임마다 튀었음).
    # 피니시에서는 가슴이 목표를 향하므로: 가슴 방향 = 목표 방향, 앞어깨 쪽 = 어드레스 때 몸의 뒤쪽
    tg = np.array([target[0], 0.0, target[2]])
    cf = np.repeat(_unit(tg)[None], T, 0)
    across = np.repeat(-ax["fwd"][None], T, 0)
    out = m.copy()
    for t in np.flatnonzero(wf > 0):
        k = wf[t] * strength
        goal = m[t, ls] + 0.25 * up - 0.22 * cf[t] - 0.05 * across[t]
        p = m[t, lw] + k * (goal - m[t, lw])
        e, p = _two_bone(m[t, ls], p, med(le, ls), med(lw, le), -up + 0.5 * cf[t] + 0.3 * across[t])
        out[t, le] = e
        out[t, [lw] + lh] += p - m[t, lw]
        g = m[t, tw] - m[t, lw]
        g = g / max(np.linalg.norm(g), 1e-9)
        q = p + g * grip
        e2, q = _two_bone(m[t, ts], q, med(te, ts), med(tw, te), -up + cf[t])
        out[t, te] = m[t, te] + k * (e2 - m[t, te])
        out[t, [tw] + th] += q - m[t, tw]
    return out


def hold_finish(m, impact, fps=30.0, hold_s=0.5, blend_s=0.25, min_rise=0.30):
    """규칙 3. 손이 임팩트보다 min_rise(m) 넘게 올라간 스윙에서만."""
    hy = _smooth_track((m[:, 15] + m[:, 16]) / 2, 5)[:, 1]
    if impact >= len(m) - 3:
        return m, None
    pk = impact + int(hy[impact:].argmax())
    if hy[pk] - hy[impact] < min_rise:
        return m, None
    # 손이 가장 높은 순간에는 몸이 아직 돌고 있어서 거기서 멈추면 동작이 끊겨 보였다.
    # 그 뒤 상체(어깨·팔·골반)의 움직임이 임팩트 뒤 최고 속도의 25% 아래로 내려온 첫 프레임을 피니시로 본다. 없으면 유지하지 않음
    body = [11, 12, 13, 14, 15, 16, 23, 24]
    sp = np.linalg.norm(np.gradient(savgol_filter(m[:, body], 7, 2, axis=0) if len(m) >= 7 else m[:, body], axis=0), axis=2).mean(1)
    calm = np.flatnonzero(sp[pk:] < 0.25 * sp[impact:].max())
    if len(calm) == 0:
        return m, None
    pk = pk + int(calm[0])
    out = m.copy()
    H, Bn = int(round(hold_s * fps)), max(1, int(round(blend_s * fps)))
    for t in range(pk, len(m)):
        w = np.clip((t - pk - H) / Bn, 0, 1)
        w = w * w * (3 - 2 * w)
        out[t] = (1 - w) * m[pk] + w * m[t]
    return out, pk


# 머리 틀 안에서의 얼굴 점 위치 (오른쪽, 위, 앞) m. 왼쪽 = 사람의 왼쪽
_FACE = {0: (0, -0.01, 0.10), 1: (-0.015, 0.03, 0.08), 2: (-0.03, 0.03, 0.075), 3: (-0.045, 0.03, 0.065),
         4: (0.015, 0.03, 0.08), 5: (0.03, 0.03, 0.075), 6: (0.045, 0.03, 0.065),
         7: (-0.075, 0, 0), 8: (0.075, 0, 0), 9: (-0.025, -0.045, 0.075), 10: (0.025, -0.045, 0.075)}


def fix_head(m, impact, target, fps=30.0, ax=None, w=None):
    """규칙 2. 얼굴 점 0~10을 새로 만든다. 머리 위치(두 귀의 가운데)는 좌표 그대로(부드럽게만) 쓴다."""
    T = len(m)
    c = _smooth_track((m[:, 7] + m[:, 8]) / 2)
    sh = (m[:, 11] + m[:, 12]) / 2
    hands = _smooth_track((m[:, 15] + m[:, 16]) / 2, 5)
    idx, right, fwd, sign = ax["addr"], ax["right"], ax["fwd"], ax["sign"]
    feet = m[idx][:, L_FOOT + R_FOOT].mean((0, 1))
    # 공(추정): 바닥 위, 발 중심에서 몸 앞으로 '손이 발보다 앞에 나온 거리의 2배'(0.25~1.0 m), 좌우는 손과 같게.
    #   다만 머리 바로 아래보다 30 cm는 더 앞에 둔다 (상체를 많이 숙인 자세에서 시선이 발밑을 향하지 않게)
    d = np.median(hands[idx], 0) - feet
    ahead = max(np.clip(2 * np.dot(d, fwd), 0.25, 1.0), np.median((c[idx] - feet) @ fwd) + 0.30)
    ball = feet + fwd * ahead + right * np.dot(d, right)
    ball[1] = 0.0
    look_t = _unit(target + np.array([0, -0.10, 0]))          # 목표 쪽, 살짝 아래
    out = m.copy()
    for t in range(T):
        f0 = _unit(ball - c[t])
        ang = np.arccos(np.clip(np.dot(f0, look_t), -1, 1)) * w[t]
        ax = np.cross(f0, look_t)
        f = f0 if ang < 1e-6 or np.linalg.norm(ax) < 1e-6 else _rot(ax, ang) @ f0
        up = (1 - w[t]) * _unit(c[t] - sh[t]) + w[t] * np.array([0, 1.0, 0])   # 임팩트 전엔 목 방향, 피니시에선 똑바로
        r = sign * np.cross(up, f)
        r = _unit(r if np.linalg.norm(r) > 1e-6 else right)
        u = _unit(sign * np.cross(f, r))
        for j, (a, b, cc) in _FACE.items():
            out[t, j] = c[t] + a * r + b * u + cc * f
    return out, ball, w


def apply(m, fps=30.0, lean_ref=None):
    """발 -> 척추 각도 -> 팔 -> 피니시 팔 -> 피니시 유지 순서. 머리는 부드럽게 한 뒤에 만들어야 해서 vis_postprocess가 따로 부른다."""
    impact, target, lead_left = swing_info(m, fps)
    ax = body_axes(m, impact, fps)
    w = finish_weight(m, impact)
    out = fix_feet(m, impact, lead_left, fps)
    walk = fix_feet.walk
    out = fix_spine(out, ax, w, lean_ref)
    out = fix_arms(out, ax, w, lead_left)
    out = fix_finish_arms(out, ax, impact, lead_left, target)
    out, finish = hold_finish(out, impact, fps)
    return out, dict(impact=impact, target=target, lead_left=lead_left, finish=finish, ax=ax, w=w, walk=walk)
