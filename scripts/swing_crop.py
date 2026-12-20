"""
swing_crop.py  (새 파일) - 스윙 시작 전 어드레스(준비) 구간 잘라내기

영상 하나(T, 33, 3)에서
  1. 양 손목(15, 16)의 프레임 간 이동 거리 = 손 속도, 5프레임 이동평균으로 부드럽게
  2. 그 영상 최대 손 속도의 THR(20%)을 처음 넘는 프레임 = 스윙 시작
     (퍼터처럼 작은 동작도 잡히도록 '그 영상 기준' 상대값 사용)
  3. 시작 MARGIN(10)프레임 전부터 끝까지 남김. 피니시 이후는 자르지 않음
     (하프/풀을 가르는 '피니시' 증거를 지키기 위해)
  처음 SKIP(10)프레임은 무시: MediaPipe 추적이 자리 잡기 전 좌표가 튀어서 가짜 '시작'이 잡힘
  남는 길이가 30프레임보다 짧으면 30프레임이 되도록 앞쪽을 덜 자름
"""
import numpy as np

THR = 0.20
MARGIN = 10
SMOOTH = 5
MIN_LEN = 30
SKIP = 10


def hand_speed(motion):
    v = np.linalg.norm(np.diff(motion[:, [15, 16]], axis=0), axis=2).mean(1)
    v = np.concatenate([[v[0]], v])
    return np.convolve(v, np.ones(SMOOTH) / SMOOTH, mode="same")


def swing_start(motion):
    s = hand_speed(motion)
    if len(s) > SKIP + MIN_LEN:
        s = s.copy()
        s[:SKIP] = 0
    idx = np.flatnonzero(s > THR * s.max())
    start = int(idx[0]) if len(idx) else 0
    start = max(0, start - MARGIN)
    return min(start, max(0, len(motion) - MIN_LEN))


def crop_address(motion):
    return motion[swing_start(motion):]
