# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url):
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data", max_sec=None):
    # [변경] 영상마다 MediaPipe를 새로 만듦: 여러 영상을 한 번에 돌릴 때 앞 영상의 추적 상태가 다음 영상 첫 프레임에 섞이지 않게
    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)  # [변경] 아이폰 세로 영상 회전 보정
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        if max_sec is not None and frame_idx >= max_sec * fps:  # [변경] 앞 max_sec초만 사용
            break
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()
    pose_model.close()  # [변경] 영상마다 만든 MediaPipe 정리

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

# [변경] 내 영상 폴더(videos_v2/{클래스}/{각도}/)에서 키포인트를 뽑는 main
VIDEO_ROOT = os.path.join(ROOT, "videos")   # 영상은 레포에 올리지 않음. videos/{클래스}/{각도}/ 에 두고 실행
MAX_SEC = {"IMG_7485": 9.0}   # 얼굴 구간 제외: 앞 9초만 사용
TEST_ONLY = False              # True면 클래스마다 영상 1개씩만 (시험 실행). 확인 후 False로


def main():
    if not os.path.isdir(VIDEO_ROOT):
        print(f"영상 폴더가 없습니다: {VIDEO_ROOT}\n키포인트(data/raw_keypoints)는 레포에 들어 있으니 p1_2 또는 p2부터 실행하세요.")
        return
    for cls in ["putt", "approach", "half", "full"]:
        out_dir = os.path.join(RAW_KEYPOINT_DIR, cls)   # p2가 폴더 이름을 라벨로 씀
        os.makedirs(out_dir, exist_ok=True)
        done_one = False
        for view in ["front", "side", "diagonal"]:
            if TEST_ONLY and done_one:
                break
            folder = os.path.join(VIDEO_ROOT, cls, view)
            for fname in sorted(os.listdir(folder)):
                if not fname.lower().endswith((".mov", ".mp4")):
                    continue
                stem = os.path.splitext(fname)[0].replace(" ", "_")
                name = f"{view}__{stem}"                    # 각도를 파일 이름 앞에 기록
                if os.path.exists(os.path.join(out_dir, name + ".npz")):
                    continue                                 # 이미 뽑은 건 건너뜀
                if TEST_ONLY and done_one:
                    break
                max_sec = next((v for k, v in MAX_SEC.items() if fname.startswith(k)), None)
                print(f"[{cls}/{view}] {fname}")
                extract_3d_keypoints(os.path.join(folder, fname), out_dir, name, max_sec)
                done_one = True


def main_youtube():  # 교수님 원본 main (유튜브용, 지금은 안 씀)
    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    #url_list=["https://youtube.com/shorts/ogufY7Ak7dU?si=QnjmZOwAR0nAhRn-"]
    # url_list=["https://youtube.com/shorts/-5LhNSMBrEs?si=2QPPzJ2rRr5jDduz",
    #           "https://youtube.com/shorts/bT2iY8IjEU0?si=oeAC9nITvjEihN4N",
    #           "https://youtube.com/shorts/pILmKQe5V94?si=NxizuiMq1_wAk0oW"]
    # url_list=["https://youtube.com/shorts/636IhyuvN-4?si=mbA9cwv1UcDXlG-_",
    #           "https://youtube.com/shorts/4Ntle88WdKU?si=CaS2ZVKJzPsHAEHr",
    #           "https://youtube.com/shorts/p8eMhRdeX4g?si=Rn84gSdaR0aLualY",]
    url_list=["https://youtube.com/shorts/ATYX9LAbpdY?si=ZYhnxaaltSJROsCA"]
    for url in url_list:
        video_path, name = download_youtube(url)
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
        # Optional : Diverse Types of Data

if __name__ == "__main__":
    main()
