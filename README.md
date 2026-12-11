# [2026-2] Computer Vision Term Project — Panorama Stitching

스마트폰으로 직접 촬영한 영상에서 프레임을 추출하고, **NumPy 기반**으로 핵심 컴퓨터 비전 파이프라인(특징점 검출, 기술자 생성, 매칭, RANSAC 호모그래피 추정, 체이닝, 워핑, 블렌딩)을 구현하여 파노라마를 생성하고 비교 실험을 수행하는 프로젝트입니다.

## 1. 파일 구성
- `extract_frames.py`: 영상에서 프레임 추출 및 촬영 규격 검증 (`summary.json` 생성)
- `test_pairs.py`: 축소/회전된 테스트 쌍 생성 및 정답 매칭 채점
- `pipeline.py`: 핵심 파이프라인 단계별 함수 구현 (Harris, SIFT, Ratio Test, DLT+RANSAC, Chaining, Forward/Inverse Warping, Alpha Blending)
- `experiments.py`: 비교 실험(E1a ~ E9) 실행 및 CSV 표 / PNG 그래프 저장
- `main.py`: 단일 명령줄 플래그로 모든 실험 및 스티칭을 재현하는 실행 파일
- `pick_checkpoints.py`: E3 재투영 오차 측정을 위한 수동 체크 포인트 입력 도구

## 2. 설치 및 실행 방법

```bash
pip install -r requirements.txt
```

### (1) 프레임 추출
```bash
python extract_frames.py set1.mp4 -o set1_frames
python extract_frames.py set2.mp4 --set 2 -o set2_frames

# E7 프레임 간격 실험용
python extract_frames.py set1.mp4 --every 5  -o set1_every5
python extract_frames.py set1.mp4 --every 15 -o set1_every15
python extract_frames.py set1.mp4 --every 30 -o set1_every30
python extract_frames.py set1.mp4 --every 60 -o set1_every60
```

### (2) 체크 포인트 수동 지정 (E3)
```bash
python pick_checkpoints.py --frames set1_frames --out checkpoints.json
```

### (3) 비교 실험 및 파노라마 생성
```bash
python main.py --exp E1a --frames set1_frames
python main.py --exp E1b --frames set1_frames
python main.py --exp E2  --frames set1_frames
python main.py --exp E3  --frames set1_frames --checkpoints checkpoints.json
python main.py --exp E4  --frames set1_frames
python main.py --exp E5  --frames set1_frames
python main.py --exp E6  --frames set1_frames
python main.py --exp E7  --frames set1_every15
python main.py --exp E8  --frames set1_frames
python main.py --exp E9  --frames set1_frames --set2-frames set2_frames
python main.py --exp stitch --frames set1_frames --ref middle
```
