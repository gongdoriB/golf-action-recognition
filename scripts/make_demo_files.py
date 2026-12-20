"""
make_demo_files.py - Unity 데모용 파일 만들기. 모델·학습에는 영향 없음 (표시 전용)

테스트 영상(직접 찍은 30개 + 다른 사람 9개)마다 두 파일을 data/demo/{세트}/ 에 만든다.
  {클래스}__{이름}_post.csv : Unity가 읽는 형식(frame,landmark,x,y,z,visibility)의 후처리 뼈대
                              (vis_postprocess: 튐 제거 + 발 고정 + Savitzky-Golay)
  {클래스}__{이름}_pred.csv : 프레임별 예측 (시간, 예측 클래스, 확신도, 4클래스 확률, 영상 전체 예측, 정답)
예측 계산은 view_compare.py / p4와 같음 (checkpoints/best_mlp.pth, 잘라내기 + 창 60).

실행: python scripts/make_demo_files.py
"""
from pathlib import Path
import sys
import csv
import json

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import view_compare as vc

OUT = ROOT / "data" / "demo"


def side_lean_reference(names):
    """동작별 '어드레스에서 상체를 숙인 각도'의 기준값: 학습 영상 중 측면에서 찍은 것들의 중간값.
    숙인 각도는 측면에서 보면 화면에 그대로 보이지만 정면·사선에서는 깊이 방향이라 추정이 과장된다
    (본인 테스트 영상: 측면 28~36도, 정면 38~44도). 화면 표시에만 쓴다."""
    import golf_rules as gr
    ref = {}
    for cls in names:
        vals = []
        for path in sorted((ROOT / "data" / "raw_keypoints" / cls).glob("side__*.npz")):
            m = vc.p2.load_raw_keypoints(path)
            d, _ = vc.vp.despike(m)
            vals.append(gr.address_lean(vc.vp.anchor_feet(d), vc.video_fps("train", cls, path.stem)))
        ref[cls] = dict(median=round(float(np.median(vals)), 1), n=len(vals),
                        q25=round(float(np.percentile(vals, 25)), 1), q75=round(float(np.percentile(vals, 75)), 1))
    json.dump(ref, open(OUT / "side_lean_ref.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return ref


def main():
    labels = json.load(open(ROOT / "data" / "dataset" / "labels.json", encoding="utf-8"))
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    model = vc.p3.ActionMLP(input_size=vc.SEQ * 99, num_classes=len(names))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / "best_mlp.pth", map_location="cpu", weights_only=True))
    model.eval()

    OUT.mkdir(parents=True, exist_ok=True)
    lean = side_lean_reference(names)
    print("측면 기준 숙임 각도:", lean)
    summary = []
    for set_name in ("test", "test2"):
        (OUT / set_name).mkdir(parents=True, exist_ok=True)
        for path in sorted(vc.SETS[set_name].glob("*/*.npz")):
            cls, name = path.parent.name, path.stem
            if cls not in names:
                continue                                   # _unlabeled 폴더는 건너뜀
            motion = vc.p2.load_raw_keypoints(path)
            per, video, start = vc.frame_predictions(motion, model)
            fps = vc.video_fps(set_name, cls, name)
            base = OUT / set_name / f"{cls}__{name}"
            vid_pred = names[int(video.argmax())]
            # 측면 영상은 자기 추정값을 쓰고, 정면·사선은 측면 기준값으로 고정. 기준은 정답이 아니라 '모델이 예측한 동작'의 값
            # (데모는 정답을 모르는 영상에서도 돌아가야 하므로)
            ref = None if name.startswith("side__") else lean[vid_pred]["median"]
            proc, _ = vc.vp.process(motion, hands=True, golf=True, fps=fps, lean_ref=ref)   # 두 손 붙이기 + 골프 규칙 (화면용)

            # 스윙이 끝나고 걸어 나가는 영상은 거기서 화면용 뼈대를 끝낸다. 골프 규칙(앞발 고정 등)은 스윙에만 맞는 규칙이라
            # 걷는 구간에 적용되면 한 발이 붙은 채 몸이 돌아 크게 흔들렸다. 피니시 유지(0.5초)와 그 뒤 0.3초는 남긴다.
            # 예측 CSV는 자르지 않는다 (영상 전체의 예측 그대로).
            info = vc.vp.process.last_info
            if info["walk"] is not None:
                end = info["walk"] if info["finish"] is None else max(info["walk"], info["finish"] + int(round(0.8 * fps)))
                proc = proc[:max(end, info["impact"] + 5)]
            with open(f"{base}_post.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["frame", "landmark", "x", "y", "z", "visibility"])
                for t in range(len(proc)):
                    for j in range(33):
                        w.writerow([t, j, *(f"{v:.6f}" for v in proc[t, j]), 1.0])

            with open(f"{base}_pred.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["frame", "time_s", "pred", "conf", *[f"p_{n}" for n in names], "video_pred", "truth"])
                for t, p in enumerate(per):
                    if np.isnan(p).any():
                        w.writerow([t, f"{t / fps:.3f}", "", "", *[""] * len(names), vid_pred, cls])
                    else:
                        k = int(p.argmax())
                        w.writerow([t, f"{t / fps:.3f}", names[k], f"{p[k]:.3f}", *(f"{v:.3f}" for v in p), vid_pred, cls])

            ok = ~np.isnan(per).any(1)
            frame_acc = float((per[ok].argmax(1) == names.index(cls)).mean())
            summary.append([set_name, cls, name, len(motion), fps, start, vid_pred, f"{video.max():.2f}",
                            int(vid_pred == cls), f"{frame_acc:.2f}"])
            print(*summary[-1])

    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set", "truth", "name", "frames", "fps", "crop_start", "video_pred", "video_conf", "correct",
                    "frame_acc"])
        w.writerows(summary)


if __name__ == "__main__":
    main()
