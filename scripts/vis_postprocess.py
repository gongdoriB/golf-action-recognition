"""
vis_postprocess.py  (새 파일) - 화면 표시용 키포인트 후처리 (모델 입력에는 쓰지 않음)

diag_jitter.py 진단에 맞춘 3단계
  1) despike  : 좌표가 5프레임 중앙값에서 5 cm 넘게 벗어난 프레임만 중앙값으로 바꿈 (한 프레임 튐 제거, 나머지는 그대로)
  2) anchor   : MediaPipe world 좌표는 원점이 엉덩이 -> 발이 미끄러져 보임. 골프는 스윙 중 발이 고정이므로
                발 6점(27~32) 중심(9프레임 중앙값으로 안정화)을 매 프레임 같은 자리에 맞춤 -> 발 고정, 엉덩이가 움직임
                그리고 바닥(발 y의 중앙값)을 y=0으로
  3) smooth   : Savitzky-Golay(창 7, 2차). Unity 기본 5프레임 이동평균보다 빠른 동작(임팩트)을 덜 뭉갬
  +) join_hands (선택, Unity 데모용): 손목 간격이 12 cm를 넘는 프레임에서 두 손을 가운데로 당김
입력/출력: (T, 33, 3), y가 위(+)인 p1 좌표
"""
import numpy as np
from scipy.signal import medfilt, savgol_filter

FEET = [27, 28, 29, 30, 31, 32]


def despike(m, thr=0.05, k=5):
    med = np.stack([np.stack([medfilt(m[:, j, c], k) for c in range(3)], 1) for j in range(m.shape[1])], 1)
    bad = np.linalg.norm(m - med, axis=2) > thr
    out = m.copy()
    out[bad] = med[bad]
    return out, int(bad.sum())


def anchor_feet(m, k=9):
    feet = m[:, FEET].mean(1)
    feet = np.stack([medfilt(feet[:, c], k) for c in range(3)], 1)
    out = m - feet[:, None, :]
    out[:, :, 1] -= np.median(out[:, FEET, 1])
    return out


def smooth(m, win=7, order=2):
    if len(m) < win:
        return m.copy()
    return savgol_filter(m, win, order, axis=0)


LEFT_HAND = [15, 17, 19, 21]    # 왼 손목과 그 손의 점들
RIGHT_HAND = [16, 18, 20, 22]


def join_hands(m, grip=0.12):
    """골프는 두 손이 클럽 하나를 잡으므로 손목 사이가 멀 수 없다. 그런데 추정된 좌표는 손목 간격이
    30 cm를 넘는 프레임이 많다(깊이 오차). 손목 간격이 grip(12 cm)을 넘는 프레임만 두 손목을 가운데로 당겨
    간격을 grip으로 맞추고, 손의 점들도 손목과 같이 옮긴다. 팔꿈치는 그대로 둔다.
    한계: 스윙 뒤 한 손을 놓은 구간도 손이 붙어 보인다."""
    out = m.copy()
    d = m[:, 16] - m[:, 15]
    dist = np.linalg.norm(d, axis=1)
    far = dist > grip
    mid = (m[:, 15] + m[:, 16]) / 2
    unit = d / np.maximum(dist, 1e-9)[:, None]
    new_l = mid - unit * grip / 2
    new_r = mid + unit * grip / 2
    out[far[:, None] & np.isin(np.arange(33), LEFT_HAND)[None, :]] += np.repeat((new_l - m[:, 15])[far], len(LEFT_HAND), axis=0)
    out[far[:, None] & np.isin(np.arange(33), RIGHT_HAND)[None, :]] += np.repeat((new_r - m[:, 16])[far], len(RIGHT_HAND), axis=0)
    return out, int(far.sum())


def process(m, hands=False, golf=False, fps=30.0, lean_ref=None):
    """hands=True면 두 손 붙이기까지 한다 (Unity 데모용). 기본값은 이전과 같은 3단계.
    golf=True면 골프 규칙(golf_rules.py: 척추 각도 유지, 앞발 고정, 뒷발은 임팩트 뒤 뒤꿈치만, 피니시 유지, 머리는 공→목표)을 넣는다."""
    d, n_spike = despike(m)
    d = anchor_feet(d)
    if hands:
        d, _ = join_hands(d)
    if not golf:
        return smooth(d), n_spike
    import golf_rules as gr
    d, info = gr.apply(d, fps, lean_ref)
    d = smooth(d)
    process.last_info = info                          # 임팩트·피니시·걸어 나간 프레임
    d, _, _ = gr.fix_head(d, info["impact"], info["target"], fps, info["ax"], info["w"])
    return d, n_spike
