# Computer Vision Test

ローカルで動作するカメラ監視 + 物体検出 + 顔認識 デスクトップアプリ。
すべての推論はローカルで完結し、外部サーバーへのデータ送信は一切ない。

## 機能

- **リアルタイムカメラ監視** — WebView 内で `getUserMedia` によるカメラ映像表示
- **人物検出** — TensorFlow.js + COCO-SSD で人物を検出し、バウンディングボックスを描画
- **視線推定** — MediaPipe Face Mesh の虹彩ランドマークから視線方向を推定
- **顔認識** — face-api.js で顔の特徴量を抽出し、登録済みの人物と照合
- **顔登録** — アプリ内 UI から名前を入力してカメラで登録。データはローカルに永続保存
- **検出ログ** — 入室や視線検出のイベントをタイムスタンプ付きでリアルタイム表示

## 技術スタック

| レイヤー | 技術 |
|---|---|
| フレームワーク | [Tauri v2](https://tauri.app/) |
| フロントエンド | React 19 + TypeScript + Vite |
| 人物検出 | [@tensorflow-models/coco-ssd](https://github.com/tensorflow/tfjs-models/tree/master/coco-ssd) |
| 視線推定 | [@tensorflow-models/face-landmarks-detection](https://github.com/tensorflow/tfjs-models/tree/master/face-landmarks-detection) (MediaPipe Face Mesh) |
| 顔認識 | [@vladmandic/face-api](https://github.com/vladmandic/face-api) |
| バックエンド | Rust (Tauri コマンドでローカルファイル I/O) |
| Lint / Format | ESLint + Prettier |

## プロジェクト構造

```
computer-vision-test/
├── src/                          # フロントエンド (React + TypeScript)
│   ├── App.tsx                   # メインアプリ
│   ├── App.css                   # スタイル
│   ├── components/
│   │   ├── Camera.tsx            # カメラ映像 + バウンディングボックス描画
│   │   ├── DetectionLog.tsx      # 検出イベントのログ表示
│   │   └── FaceRegistration.tsx  # 顔登録 UI
│   └── hooks/
│       ├── useObjectDetection.ts # COCO-SSD による人物検出
│       ├── useGazeDetection.ts   # Face Mesh による視線推定
│       └── useFaceRecognition.ts # face-api.js による顔認識
├── public/
│   └── models/                   # face-api.js のモデルファイル
├── src-tauri/                    # バックエンド (Rust)
│   ├── src/
│   │   ├── lib.rs                # Tauri コマンド (顔データ保存/読込)
│   │   └── main.rs               # エントリーポイント
│   ├── Cargo.toml
│   └── tauri.conf.json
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

### 3. Rust ツールチェーンの確認

```bash
rustc --version
cargo --version
```

未インストールの場合:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
```

### 4. Xcode ライセンスの同意 (macOS)

```bash
sudo xcodebuild -license accept
```

### 5. 起動

```bash
npm run tauri dev
```

初回は Rust のビルドに数分かかる。カメラのアクセス許可を求められたら許可する。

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

## 既知の問題

- [ ] カメラ映像と Canvas オーバーレイのサイズが一致しない場合がある (ウィンドウリサイズ時)
- [ ] 顔登録時に複数人が映っていると意図しない顔が登録される可能性がある
- [ ] 照明条件や角度によって顔認識の精度が低下する
- [ ] COCO-SSD と face-api.js のバウンディングボックスのマッチングが座標ベースの近似
- [ ] 登録データの保存タイミングに `setTimeout` を使用しており、厳密ではない

## 今後の改善案

### 短期

- [ ] 顔登録時の複数ショット対応 (複数角度から撮影して精度向上)
- [ ] 登録済み顔の削除機能
- [ ] ウィンドウリサイズ対応の改善
- [ ] 検出インターバルの UI からの調整 (現在は 500ms 固定)

### 中期

- [ ] 通知機能 — 未登録の人物が検出された際にシステム通知を送る
- [ ] 検出ログの Rust 側での永続化 (JSON/SQLite)
- [ ] 録画機能 — 検出イベント前後の映像を自動保存
- [ ] 複数カメラ対応

### 長期

- [ ] Rust + ONNX Runtime (ort) への推論移行 — フロントエンドの TF.js から Rust バックエンドに移行してパフォーマンス向上
- [ ] 行動認識 — 「歩いている」「座っている」「手を振っている」などの動作認識
- [ ] ダッシュボード — 時間帯別の入退室統計、頻度分析
- [ ] マルチプラットフォームビルド (Windows / Linux)

## 推奨 IDE 設定

- [VS Code](https://code.visualstudio.com/)
  - [Tauri](https://marketplace.visualstudio.com/items?itemName=tauri-apps.tauri-vscode)
  - [rust-analyzer](https://marketplace.visualstudio.com/items?itemName=rust-lang.rust-analyzer)
  - [ESLint](https://marketplace.visualstudio.com/items?itemName=dbaeumer.vscode-eslint)
  - [Prettier](https://marketplace.visualstudio.com/items?itemName=esbenp.prettier-vscode)

## ライセンス

Private
