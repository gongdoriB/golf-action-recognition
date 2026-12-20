
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import os

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.viser_test import PoseViser
from importlib import import_module

# Import the same model used during training
ActionMLP = import_module("p3_train_mlp").ActionMLP
swing_crop = import_module("swing_crop")   # [변경]

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

# Change this to the keypoint file you want to test
INPUT_PATH = ROOT / "data" / "raw_keypoints" / "half" / "front__IMG_9453.npz"
if len(sys.argv) > 1:   # [변경] 다른 파일로 실행: python scripts/p4_predict.py data/test_keypoints/half/front__IMG_9549.npz
    INPUT_PATH = (ROOT / sys.argv[1]) if not Path(sys.argv[1]).is_absolute() else Path(sys.argv[1])

SEQ_LENGTH = 60   # [변경] p2와 같게
USE_CROP = True   # [변경] p2와 같게
STRIDE = 15


def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)



def create_sequences(motion):
    """Convert (T, 33, 3) to (N, 30, 99)."""

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    if not sequences:
        raise ValueError("Video is shorter than 30 detected frames.")

    return np.asarray(sequences, dtype=np.float32)

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    output: Unity-compatible CSV
    """
    rows = []

    T, n_bones, _ = motion.shape

    for t in range(T):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t, b, x, y, z, 1.0])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")

def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load class labels
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    id_to_label = {v: k for k, v in labels.items()}

    # Load trained model
    model = ActionMLP(input_size=SEQ_LENGTH * 99, num_classes=len(labels)).to(device)   # [변경] 창 길이에 맞춘 입력 크기
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    model.eval()

    # Load and prepare input
    motion = load_raw_keypoints(INPUT_PATH)
    if USE_CROP:   # [변경] 학습(p2)과 같은 전처리
        swing_crop.MIN_LEN = SEQ_LENGTH
        motion = swing_crop.crop_address(motion)
    sequences = create_sequences(motion)

    X = torch.from_numpy(sequences).to(device)

    # Predict
    with torch.no_grad():
        logits = model(X)
        probabilities = torch.softmax(logits, dim=1)

    # Average probabilities across all windows
    avg_probabilities = probabilities.mean(dim=0)

    predicted_id = avg_probabilities.argmax().item()
    predicted_label = id_to_label[predicted_id]

    print(f"\nInput: {INPUT_PATH.name}")
    print(f"Frames: {len(motion)}")
    print(f"Sequences: {len(sequences)}")

    print("\nPrediction probabilities:")
    for i, probability in enumerate(avg_probabilities):
        print(f"  {id_to_label[i]}: {probability.item():.4f}")

    print(f"\nPredicted action: {predicted_label}")


    # Export keypoints for Unity
    OUTPUT_PATH = (
        ROOT / "data" / "output" /
        f"{INPUT_PATH.stem}_{predicted_label}.csv"
    )

    export_unity_csv(motion, OUTPUT_PATH)

    vis = PoseViser(fps=30)

    vis.server.gui.add_text(
        "Predicted Action",
        initial_value=predicted_label,
        disabled=True
    )

    vis.server.gui.add_number(
        "Confidence",
        initial_value=float(avg_probabilities[predicted_id].item()),
        disabled=True
    )

    # [변경] 보기 편하게: 버튼으로 시점 바꾸기 (화면 표시용으로만 바꿈. 예측·CSV에는 영향 없음)
    # - z를 뒤집어 좌우 반전 없이 보이게 하고, 발이 바닥 격자(y=0)에 닿도록 내림
    show = motion.astype(np.float32).copy()
    show[:, :, 2] *= -1
    show[:, :, 1] -= np.median(show[:, [31, 32], 1])
    vis.server.scene.set_up_direction("+y")

    def set_view(position):
        for client in vis.server.get_clients().values():
            client.camera.up_direction = (0.0, 1.0, 0.0)
            client.camera.position = position
            client.camera.look_at = (0.0, 0.8, 0.0)

    views = {
        "원래 카메라 방향": (0.0, 0.8, 3.0),
        "카메라 반대편": (0.0, 0.8, -3.0),
        "옆 (오른쪽)": (3.0, 0.8, 0.0),
        "옆 (왼쪽)": (-3.0, 0.8, 0.0),
        "위에서": (0.0, 4.0, 0.01),
    }
    for label, pos in views.items():
        button = vis.server.gui.add_button(label)
        button.on_click(lambda _, p=pos: set_view(p))

    vis.play_sequence(show)


if __name__ == "__main__":
    main()
