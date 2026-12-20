"""
제출한 모델(checkpoints/best_mlp.pth)로 테스트 영상 전체를 예측해 맞힌 수를 센다.
전처리와 예측 방법은 p4_predict.py와 같다 (준비 구간 잘라내기, 60프레임 창, 창 확률 평균).

    python scripts/test_eval.py            # 직접 찍은 테스트 30개 (data/test_keypoints)
    python scripts/test_eval.py --test2    # 다른 사람 · 다른 장소 9개 (data/test2_keypoints)
"""
from pathlib import Path
import sys
import json

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import p4_predict as p4

TEST_DIR = ROOT / "data" / ("test2_keypoints" if "--test2" in sys.argv else "test_keypoints")


def main():
    with open(p4.LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}

    model = p4.ActionMLP(input_size=p4.SEQ_LENGTH * 99, num_classes=len(labels))
    model.load_state_dict(torch.load(p4.MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    correct, total = 0, 0
    for path in sorted(TEST_DIR.glob("*/*.npz")):
        truth = path.parent.name
        motion = p4.load_raw_keypoints(path)
        p4.swing_crop.MIN_LEN = p4.SEQ_LENGTH
        motion = p4.swing_crop.crop_address(motion)
        X = torch.from_numpy(p4.create_sequences(motion))
        with torch.no_grad():
            prob = torch.softmax(model(X), dim=1).mean(dim=0)
        pred = id_to_label[prob.argmax().item()]
        mark = "" if pred == truth else "   <- 틀림"
        print(f"{truth:9s} {path.stem:45s} 예측 {pred:9s} {prob.max().item():.2f}{mark}")
        correct += pred == truth
        total += 1

    print(f"\n{TEST_DIR.name}: {correct} / {total}")


if __name__ == "__main__":
    main()
