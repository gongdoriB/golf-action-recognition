"""
view_compare.py  (새 파일) - viser로 '원본 vs 후처리' 뼈대를 나란히 보고, 프레임마다 예측을 확인하는 점검용 뷰어

교수님 p4는 그대로 두고, 화면 확인용으로만 만든 파일. 모델·예측 계산은 p4와 같음
(checkpoints/best_mlp.pth, 잘라내기 + 창 60, 창별 softmax).

화면
  왼쪽(파랑)  : 원본 키포인트 (지금 p4 viser와 Unity에 들어가는 것, 바닥만 한 번 맞춤)
  오른쪽(색)  : 후처리 (vis_postprocess: 튐 제거 + 발 고정 + Savitzky-Golay). 색 = 그 프레임의 예측 클래스
  왼쪽 패널   : 정답, 영상 전체 예측, 지금 프레임 예측·확신도, 4클래스 확률, 재생/일시정지, 프레임 슬라이더, 속도
프레임별 예측: 그 프레임을 포함하는 창(1프레임 간격)들의 확률 평균. 잘라낸 준비 구간은 '예측 안 함(잘라낸 구간)'.
재생 속도: 영상의 원래 fps (fps_table.csv / test2 매니페스트, 없으면 30).

실행 (VS Code에서 이 파일을 열고 실행 버튼, 또는 터미널):
    python scripts/view_compare.py                      -> 아래 VIDEO 기본값
    python scripts/view_compare.py test2/putt/side__ext_IMG_7460_2
그 다음 브라우저에서 http://localhost:8080 열기. 끝낼 때는 터미널에서 Ctrl+C.
"""
from pathlib import Path
import sys
import csv
import json
import time

import numpy as np
import torch
import viser

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from importlib import import_module

p2 = import_module("p2_create_dataset")
p3 = import_module("p3_train_mlp")
sc = import_module("swing_crop")
vp = import_module("vis_postprocess")
from utils.viser_test import POSE_CONNECTIONS

# ---- 여기서 볼 영상을 고르세요 (세트/클래스/파일이름, .npz 빼고) ----
#   test2 = 외부 테스트(여자 프로·일반인), test = 본인 테스트, train = 학습 데이터
VIDEO = "test2/putt/side__ext_IMG_7460_2"      # 외부 테스트에서 틀린 퍼트
# VIDEO = "test2/full/front__ext_KakaoTalk_Video_2026_12_13_15_46_22"
# VIDEO = "test/half/front__IMG_9549"           # 본인 테스트에서 틀린 하프
# VIDEO = "train/full/side__IMG_1842"          # 60fps 영상 (재생 속도 확인용)

SETS = {"train": ROOT / "data" / "raw_keypoints", "test": ROOT / "data" / "test_keypoints",
        "test2": ROOT / "data" / "test2_keypoints"}
SEQ = 60
OFFSET = 1.4   # 두 뼈대 사이 간격 (m)
COLORS = {"approach": (0.88, 0.54, 0.17), "full": (0.18, 0.43, 0.71), "half": (0.23, 0.60, 0.36),
          "putt": (0.54, 0.36, 0.72)}


def video_fps(set_name, cls, name):
    if set_name == "train":
        for r in csv.DictReader(open(ROOT / "data" / "fps_table.csv", encoding="utf-8")):
            if r["keypoint_file"] == f"{cls}/{name}":
                return float(r["fps"])
    if set_name == "test2":
        for r in csv.DictReader(open(ROOT / "data" / "test2_manifest.csv", encoding="utf-8")):
            if r["keypoint_file"] == f"{name}.npz" and "24fps" in r["note"]:
                return 24.0
    return 30.0


def frame_predictions(motion, model):
    """프레임마다 4클래스 확률 (잘라낸 앞부분은 NaN)과 영상 전체 확률 (p4와 같은 stride 15 창 평균)"""
    sc.MIN_LEN = SEQ
    start = sc.swing_start(motion)
    cut = motion[start:].reshape(len(motion) - start, 99).astype(np.float32)
    W = np.asarray([cut[s:s + SEQ] for s in range(0, len(cut) - SEQ + 1)])
    with torch.no_grad():
        P = torch.softmax(model(torch.from_numpy(W)), 1).numpy()
    per = np.full((len(motion), P.shape[1]), np.nan)
    acc = np.zeros((len(cut), P.shape[1])); cnt = np.zeros(len(cut))
    for s in range(len(W)):
        acc[s:s + SEQ] += P[s]; cnt[s:s + SEQ] += 1
    per[start:] = acc / np.maximum(cnt, 1)[:, None]
    video = P[::15].mean(0)   # p4와 같은 창(간격 15) 평균
    return per, video, start


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else VIDEO
    set_name, cls, name = key.split("/")
    path = SETS[set_name] / cls / f"{name}.npz"
    labels = json.load(open(ROOT / "data" / "dataset" / "labels.json", encoding="utf-8"))
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    model = p3.ActionMLP(input_size=SEQ * 99, num_classes=len(names))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / "best_mlp.pth", map_location="cpu", weights_only=True))
    model.eval()

    motion = p2.load_raw_keypoints(path)
    per, video, start = frame_predictions(motion, model)
    fps = video_fps(set_name, cls, name)

    raw = motion.astype(np.float32).copy()
    raw[:, :, 1] -= np.median(raw[:, vp.FEET, 1])          # p4와 같은 방식 (바닥 한 번)
    proc, n_spike = vp.process(motion)
    for seq in (raw, proc):
        seq[:, :, 2] *= -1                                  # p4와 같은 방향 (좌우 반전 없이)
    proc = proc.astype(np.float32)
    proc[:, :, 0] += OFFSET

    vid_pred = names[int(video.argmax())]
    print(f"\n영상: {key}  ({len(motion)}프레임, {fps:g}fps, 잘라내기 시작 {start}프레임 = {start / fps:.1f}초)")
    print(f"정답 {cls} / 영상 전체 예측 {vid_pred} " + " ".join(f"{n}:{p:.2f}" for n, p in zip(names, video)))
    print(f"후처리로 바꾼 좌표 {n_spike}개 ({n_spike / (len(motion) * 33) * 100:.1f}%)")

    server = viser.ViserServer(host="127.0.0.1", port=8080)
    server.scene.set_up_direction("+y")
    print("브라우저에서 http://localhost:8080 을 여세요. 끝내려면 Ctrl+C\n")

    g = 2.0
    xs = np.arange(-g, g + OFFSET + 0.2, 0.2); zs = np.arange(-g, g + 0.2, 0.2)
    grid = np.concatenate([[[[x, 0, -g], [x, 0, g]] for x in xs], [[[-g, 0, z], [g + OFFSET, 0, z]] for z in zs]])
    server.scene.add_line_segments("/grid", points=grid, colors=np.full((len(grid), 2, 3), 0.85), line_width=1.0)

    def skel(prefix, color):
        pts = server.scene.add_point_cloud(f"/{prefix}_pts", points=np.zeros((33, 3)),
                                           colors=np.tile(np.array([[0.1, 0.1, 0.1]]), (33, 1)), point_size=0.025)
        lines = server.scene.add_line_segments(f"/{prefix}_lines", points=np.zeros((len(POSE_CONNECTIONS), 2, 3)),
                                               colors=np.tile(np.array(color), (len(POSE_CONNECTIONS), 2, 1)),
                                               line_width=4.0)
        return pts, lines

    raw_pts, raw_lines = skel("raw", (0.4, 0.6, 0.9))
    proc_pts, proc_lines = skel("proc", (0.5, 0.5, 0.5))
    server.scene.add_label("/raw_label", "원본", position=(0.0, 2.1, 0.0))
    server.scene.add_label("/proc_label", "후처리 (색 = 예측)", position=(OFFSET, 2.1, 0.0))

    gui = server.gui
    gui.add_markdown(f"**영상** `{name}`  \n**정답** {cls}  \n**영상 전체 예측** {vid_pred} ({video.max():.2f})")
    t_frame = gui.add_text("지금 프레임 예측", initial_value="", disabled=True)
    t_conf = gui.add_number("확신도", initial_value=0.0, disabled=True)
    bars = {n: gui.add_slider(n, min=0.0, max=1.0, step=0.01, initial_value=0.0, disabled=True) for n in names}
    playing = gui.add_checkbox("재생", initial_value=True)
    speed = gui.add_slider("속도 배율", min=0.1, max=2.0, step=0.1, initial_value=1.0)
    frame = gui.add_slider("프레임", min=0, max=len(motion) - 1, step=1, initial_value=0)

    def show(t):
        p = per[t]
        if np.isnan(p).any():
            text, conf, color = "예측 안 함 (잘라낸 준비 구간)", 0.0, (0.6, 0.6, 0.6)
            for n in names:
                bars[n].value = 0.0
        else:
            k = int(p.argmax()); conf = float(p[k])
            text = f"{names[k]}" + ("" if names[k] == cls else f"  ← 틀림 (정답 {cls})")
            color = COLORS[names[k]]
            for n, v in zip(names, p):
                bars[n].value = round(float(v), 2)
        t_frame.value = f"{t / fps:5.2f}초 | {text}"
        t_conf.value = round(conf, 2)
        for seq, pts, lines in ((raw, raw_pts, raw_lines), (proc, proc_pts, proc_lines)):
            pts.points = seq[t]
            lines.points = np.array([[seq[t][a], seq[t][b]] for a, b in POSE_CONNECTIONS])
        proc_lines.colors = np.tile(np.array(color), (len(POSE_CONNECTIONS), 2, 1))

    try:
        while True:
            t = int(frame.value)
            show(t)
            if playing.value:
                frame.value = (t + 1) % len(motion)
            time.sleep(1.0 / (fps * speed.value))
    except KeyboardInterrupt:
        print("종료")


if __name__ == "__main__":
    main()
