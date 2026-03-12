# Computer Vision Test

ローカルで動作するカメラ監視 + 物体検出 + 顔認識 デスクトップアプリ。
すべての ML 推論は Rust 側（ONNX Runtime）でネイティブ実行し、外部サーバーへのデータ送信は一切ない。

## 機能

- **リアルタイムカメラ監視** — WebView 内で `getUserMedia` によるカメラ映像表示
- **人物検出** — YOLOv8n (ONNX) で人物を検出し、バウンディングボックスを描画
- **顔検出** — SCRFD で顔領域 + 5点ランドマーク（両目・鼻・両口角）を検出
- **視線推定** — 5点ランドマークから頭部姿勢（yaw/pitch/roll）を推定し、カメラ注視判定
- **顔認識** — ArcFace MobileFaceNet で 512次元埋め込みベクトルを抽出し、コサイン距離で照合
- **顔登録** — アプリ内 UI から名前を入力してカメラで登録。データはローカルに永続保存
- **検出ログ** — 入室や視線検出のイベントをタイムスタンプ付きでリアルタイム表示

## アーキテクチャ

```
┌─────────────────────────────────────────────────┐
│  Frontend (React + TypeScript)                  │
│                                                 │
│  Camera → base64 JPEG → Tauri invoke            │
│                         ↓                       │
│  Canvas overlay ← JSON ← Tauri response         │
└─────────────────────────────────────────────────┘
                         │ IPC
┌─────────────────────────────────────────────────┐
│  Backend (Rust + Tauri v2)                      │
│                                                 │
│  VisionPipeline                                 │
│    ├─ YOLOv8n      (人物検出)                    │
│    ├─ SCRFD        (顔検出 + 5点ランドマーク)     │
│    ├─ Gaze         (視線推定)                    │
│    └─ ArcFace      (顔認識 - 512次元埋め込み)     │
│                                                 │
│  ONNX Runtime (ort crate) でネイティブ推論        │
└─────────────────────────────────────────────────┘
```

## 技術スタック

| レイヤー | 技術 |
|---|---|
| フレームワーク | [Tauri v2](https://tauri.app/) |
| フロントエンド | React 19 + TypeScript + Vite 7 |
| ML 推論 | [ort 2.0.0-rc.12](https://github.com/pykeio/ort) (ONNX Runtime Rust バインディング) |
| 人物検出 | YOLOv8n (ONNX) |
| 顔検出 | SCRFD 2.5G (ONNX) — 5点ランドマーク付き |
| 顔認識 | ArcFace MobileFaceNet w600k (ONNX) — 512次元埋め込み |
| 画像処理 | image 0.25 + ndarray 0.17 |
| バックエンド | Rust (Tauri コマンドで推論 + ローカルファイル I/O) |
| Lint / Format | ESLint + Prettier |

### ML モデル

| モデル | 用途 | サイズ | 入力サイズ | 正規化 |
|--------|------|--------|-----------|--------|
| `yolov8n.onnx` | 人物検出 | 12MB | 640×640 | [0, 1] |
| `scrfd_2.5g_bnkps.onnx` | 顔検出 + 5点ランドマーク | 3MB | 640×640 | mean=127.5, std=128 |
| `w600k_mbf.onnx` | 顔認識 (512次元埋め込み) | 13MB | 112×112 | (pixel-127.5)/127.5 |

## プロジェクト構造

```
computer-vision-test/
├── src/                              # フロントエンド (React + TypeScript)
│   ├── App.tsx                       # メインコンポーネント
│   ├── App.css                       # スタイル
│   ├── main.tsx                      # エントリポイント
│   ├── components/
│   │   ├── Camera.tsx                # カメラ映像 + Canvas オーバーレイ描画
│   │   ├── DetectionLog.tsx          # 検出イベントのログ表示
│   │   └── FaceRegistration.tsx      # 顔登録 UI
│   └── hooks/
│       ├── useRustVision.ts          # Rust ビジョンパイプライン連携フック
│       ├── useObjectDetection.ts     # (旧) TensorFlow.js 人物検出
│       ├── useGazeDetection.ts       # (旧) MediaPipe 視線推定
│       └── useFaceRecognition.ts     # (旧) face-api.js 顔認識
├── src-tauri/                        # バックエンド (Rust)
│   ├── Cargo.toml                    # Rust 依存関係
│   ├── tauri.conf.json               # Tauri 設定
│   ├── Info.plist                    # macOS カメラ権限
│   ├── models/                       # ONNX モデルファイル (.gitignore)
│   │   ├── yolov8n.onnx
│   │   ├── scrfd_2.5g_bnkps.onnx
│   │   └── w600k_mbf.onnx
│   └── src/
│       ├── lib.rs                    # Tauri コマンド定義・状態管理
│       ├── main.rs                   # エントリポイント
│       └── vision/
│           ├── mod.rs                # VisionPipeline オーケストレータ
│           ├── types.rs              # 共有型定義
│           ├── yolo.rs               # YOLOv8n 人物検出
│           ├── face.rs               # SCRFD 顔検出
│           ├── gaze.rs               # 視線推定（頭部姿勢推定）
│           ├── recognize.rs          # ArcFace 顔認識
│           └── preprocess.rs         # 画像前処理ユーティリティ
├── scripts/
│   └── download_models.sh            # ONNX モデルダウンロードスクリプト
├── eslint.config.js
├── .prettierrc
├── package.json
└── tsconfig.json
```

## セットアップ

### 前提条件

- **Node.js** 20.19+ または 22.12+
- **Rust** (rustup でインストール)
- **Xcode Command Line Tools** (macOS)

### 1. リポジトリをクローン

```bash
git clone <repository-url>
cd computer-vision-test
```

### 2. 依存関係をインストール

```bash
npm install
```

### 3. ONNX モデルのダウンロード

```bash
./scripts/download_models.sh
```

3つのモデル（YOLOv8n, SCRFD, ArcFace）が `src-tauri/models/` にダウンロードされる。

### 4. 起動

```bash
# モデルディレクトリを指定して起動
VISION_MODELS_DIR=$(pwd)/src-tauri/models npm run tauri dev
```

初回は Rust のビルドに数分かかる。カメラのアクセス許可を求められたら許可する。

### 5. プロダクションビルド

```bash
npm run tauri build
```

## 処理パイプライン

1. **フレームキャプチャ** — フロントエンドが `<video>` から JPEG を base64 エンコードして Rust に送信
2. **人物検出 (YOLOv8n)** — レターボックスリサイズ → 推論 → NMS → バウンディングボックス
3. **顔検出 (SCRFD)** — 顔領域 + 5点ランドマーク（両目・鼻・両口角）を検出
4. **視線推定** — 5点ランドマークから頭部姿勢（yaw/pitch/roll）を推定し、カメラ注視判定（閾値 0.55）
5. **顔認識 (ArcFace)** — ランドマークで顔をアライメント（112×112）→ 512次元埋め込みベクトル → コサイン距離で照合（閾値 0.4）

## Tauri コマンド (IPC API)

| コマンド | 説明 |
|----------|------|
| `vision_status` | ロード済みモデルの状態とモデルディレクトリを返す |
| `process_frame` | base64 画像を受け取り、全パイプラインを実行して結果を返す |
| `register_face_rust` | 顔を名前付きで登録（埋め込みベクトルを保存） |
| `load_faces_rust` | 保存済みの顔データを読み込み |
| `save_faces` | 顔データを JSON で永続化（`{app_data_dir}/registered_faces.json`） |

## コマンド一覧

| コマンド | 内容 |
|---|---|
| `npm run tauri dev` | デスクトップアプリとして起動 |
| `npm run dev` | フロントエンドのみ (ブラウザで開発) |
| `npm run build` | プロダクションビルド |
| `npm run lint` | ESLint チェック |
| `npm run lint:fix` | ESLint 自動修正 |
| `npm run format` | Prettier フォーマット |
| `npm run format:check` | Prettier チェックのみ |

## 使い方

1. アプリを起動するとカメラ映像が表示される
2. 人物がカメラに映ると緑枠のバウンディングボックスが表示される
3. 右パネルの「顔登録」から名前を入力し、カメラに顔を向けて「登録」
4. 登録済みの人物が映ると青枠 + 名前が表示される
5. こちらを見ている場合は赤枠 + 「こちらを見ている」と表示される
6. すべての検出イベントはログに記録される

## 更新履歴

### 2026-03-09 `55ffe76` — SCRFD パース修正 + カメラエラーハンドリング
- SCRFD モデルの出力テンソルが型グループ順（scores→bboxes→kps）であることに対応
  - 旧: ストライドごとにグループ化を想定 → パニック発生
  - 新: 型ごとにグループ化（outputs[0..3]=scores, [3..6]=bboxes, [6..9]=kps）
- 2D テンソル形状（`[N, C]`）に対応（3D `[1, N, C]` を想定していた）
- `navigator.mediaDevices` の存在チェック追加（セキュアコンテキスト外でのクラッシュ防止）
- カメラアクセスエラー時のユーザー向けメッセージ表示
- macOS 用 `Info.plist`（`NSCameraUsageDescription`）追加

### 2026-03-09 `d865c06` — モデルダウンロード URL 修正
- ダウンロード URL を動作確認済みのものに更新
  - YOLOv8n: HuggingFace Kalray/yolov8
  - SCRFD (det_2.5g): GitHub yakhyo/face-reidentification
  - ArcFace (w600k_mbf): GitHub yakhyo/face-reidentification
- ファイルサイズ検証（> 1MB）を追加し、不正ダウンロード（HTML エラーページ等）を検出

### 2026-03-09 `6ca3ec3` — Rust ONNX Runtime への全面移行
**ブラウザベースの ML 推論をすべて Rust ネイティブに移行した大規模リファクタリング。**

- **人物検出**: TensorFlow.js (COCO-SSD) → **YOLOv8n** (ONNX)
  - `src-tauri/src/vision/yolo.rs` — レターボックスリサイズ、NMS、person class フィルタリング
- **顔検出**: face-api.js (TinyFaceDetector) → **SCRFD 2.5G** (ONNX)
  - `src-tauri/src/vision/face.rs` — アンカーベースデコード、3ストライド（8/16/32）、5点ランドマーク
- **顔認識**: face-api.js 128次元 → **ArcFace MobileFaceNet** 512次元
  - `src-tauri/src/vision/recognize.rs` — 類似変換によるアライメント、コサイン距離照合
  - 精度向上: 埋め込み次元が 128 → 512 に拡大
- **視線推定**: MediaPipe WASM → **Rust ランドマークベース**
  - `src-tauri/src/vision/gaze.rs` — yaw/pitch/roll 推定、複合スコアリング
- **画像前処理**: `src-tauri/src/vision/preprocess.rs`
  - base64 デコード、レターボックスリサイズ、CHW テンソル変換、NMS
  - 類似変換推定（ガウス消去法）、アフィンワーピング（バイリニア補間）
- **パイプラインオーケストレータ**: `src-tauri/src/vision/mod.rs`
  - 各モデルはオプショナル（ファイルがなければスキップ）
  - `process_frame()` で全パイプラインを一括実行
- **フロントエンド簡素化**:
  - 3つの旧フック → `useRustVision` 1つに統合
  - フロントエンドは映像キャプチャ（base64 JPEG）+ 結果描画のみ
- **Rust 依存関係追加**: ort 2.0.0-rc.12, image 0.25, ndarray 0.17, base64 0.22, anyhow 1
- **モデルダウンロードスクリプト**: `scripts/download_models.sh` を追加

### 2026-03-05 `c4803a8` — MediaPipe Face Landmarker への移行
- face-api.js の視線検出を MediaPipe Face Landmarker に置換
- WASM ベースの高精度ランドマーク検出

### 2026-03-04 `6ef27b9` — face-api.js ランドマークへの切り替え
- Face Mesh から face-api.js のランドマークに切り替え
- ランドマーク検出の統一による処理効率化

### 2026-03-04 `eb4296d` — 視線推定の改善
- 頭部姿勢推定（yaw/pitch/roll）を追加
- デバッグ UI の追加（視線スコア、頭部角度の数値表示）
- 視線判定の精度向上

### 2026-03-04 `f20a1f0` — 初期リリース
- カメラ監視アプリの初期実装
- **TensorFlow.js** (COCO-SSD lite_mobilenet_v2) による人物検出
- **face-api.js** (TinyFaceDetector) による顔検出・顔認識（128次元埋め込み）
- **MediaPipe Face Mesh** による視線推定
- React フロントエンドでの ML 推論（ブラウザ実行）
- 顔登録・永続保存、検出ログ、バウンディングボックス描画

## 既知の問題

- カメラ映像と Canvas オーバーレイのサイズが一致しない場合がある（ウィンドウリサイズ時）
- 顔登録時に複数人が映っていると意図しない顔が登録される可能性がある
- 照明条件や角度によって顔認識の精度が低下する
- 旧ブラウザベースフック（useObjectDetection, useGazeDetection, useFaceRecognition）がまだコードベースに残っている

## 今後の改善案

- 顔登録時の複数ショット対応（複数角度から撮影して精度向上）
- 登録済み顔の削除機能
- 検出インターバルの UI からの調整（現在は 500ms 固定）
- 通知機能 — 未登録の人物が検出された際にシステム通知を送る
- 検出ログの Rust 側での永続化（JSON/SQLite）
- 旧ブラウザベースフックと関連 npm 依存の削除

## 推奨 IDE 設定

- [VS Code](https://code.visualstudio.com/)
  - [Tauri](https://marketplace.visualstudio.com/items?itemName=tauri-apps.tauri-vscode)
  - [rust-analyzer](https://marketplace.visualstudio.com/items?itemName=rust-lang.rust-analyzer)
  - [ESLint](https://marketplace.visualstudio.com/items?itemName=dbaeumer.vscode-eslint)
  - [Prettier](https://marketplace.visualstudio.com/items?itemName=esbenp.prettier-vscode)

## ライセンス

Private
