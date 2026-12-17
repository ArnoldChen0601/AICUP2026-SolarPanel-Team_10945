# SolarPanel：太陽能模組 EO／IR 瑕疵定位與根因分析

AI CUP 2026 太陽能板瑕疵檢測與根因分析比賽的參賽系統（TEAM_10945）。輸入同一場景的可見光（EO）與熱影像（IR），輸出每片模組的多邊形與狀態（EO：正常／破裂；IR：正常／熱斑），為異常模組附上根因文字（reason），寫成主辦單位規定的提交 JSON。

## 方法概要

系統依序由五個模組組成：

| 模組 | 做法 |
|---|---|
| 模組定位 | EO、IR 各 5 個 YOLO26m-seg 實例分割（只換種子），只學「模組」一個類別。 |
| 狀態判定 | EO 以 3 個 DINOv2-small、IR 以 3 個 ResNet-50 分類器判定，加上先驗校正與影像內相對門檻；EO 另以最近鄰驗證改回不像破裂的判定，以分布外偵測刪除不像模組的破裂框。Training 沒有的偽彩色熱像以直推式自我訓練處理：偽標籤取自 Testing 影像本身，不用標註。 |
| 幾何精修 | 遮罩輪廓擬合成四邊形，相鄰模組的共用邊以邊界精修 CNN 修正，5 個偵測器逐頂點平均集成；依模組格點補框、切框、刪框；由標註遮罩（主辦單位把標註多邊形以外填黑後的非黑區域）讀出標註頂點所在的整數格，讓邊接近官方分數下的最適位置。 |
| 跨影像一致化 | 同一片模組在不同影像中的實例連成軌跡、整條一起判定；破裂另以重識別與影像拼接補判。 |
| 根因文字 | 不訓練生成模型：依模態與配對的另一模態有無異常分組。EO 破裂與配對 EO 沒有破裂的 IR 熱斑用串接句（各由兩句 Training 根因文字串接），配對 EO 有破裂的 IR 熱斑以最小貝氏風險（期望 BERTScore 最高）選句。 |

完整的方法見 [docs/method.md](docs/method.md)。

## 重現

需求：Linux x86_64、Python 3.10、NVIDIA GPU（可用顯示記憶體約 24 GB，驅動支援 CUDA 12.4）、每張 GPU 至少 8 個邏輯 CPU、記憶體約 21 GB、磁碟約 11 GiB；安裝套件與下載權重時需要網路。

```bash
python3.10 -m venv .venv && . .venv/bin/activate
PIP_NO_CACHE_DIR=1 python -m pip install -r requirements.txt
```

官方資料不隨專案散布。把 4 個官方壓縮檔以原檔名放到 `inputs/official/`（取得方式與核對用的 SHA-256 見 [docs/reproduction.md](docs/reproduction.md) 第 3 節），`reproduce.sh` 第一步會自動解開並建立輸入連結資料夾：

```text
inputs/
├── official/          放 4 個官方壓縮檔；執行時解開到同名資料夾
│   ├── 9_16_train_set.zip                Training：1,046 組 EO／IR 影像與標註
│   ├── 9_30_test_set.zip                 Testing：696 組 EO／IR 影像
│   ├── SolarDefectDataset_supplement.zip 資料集說明與 train_groups.csv
│   └── evaluation_kit.zip                官方格式檢查器與評分說明
├── pretrained/        預訓練權重（自動下載）
└── view/              輸入連結資料夾（自動建立的 3 個連結）
```

接著擇一執行：

**從頭訓練並推論**（約 6.4 小時）

```bash
bash scripts/reproduce.sh
```

**用附上的權重只推論**（約 2.6 小時）

```bash
curl -LO https://github.com/ArnoldChen0601/AICUP2026-SolarPanel-Team_10945/releases/download/v1.0.0/SolarPanel_weights.zip    # 約 1.8 GB
unzip SolarPanel_weights.zip    # 在專案根目錄解開，模型放進 outputs/reproduce/
bash scripts/reproduce.sh
```

`reproduce.sh` 不需要任何選項（預設設定就是最終設定），依序解開資料、下載預訓練權重、訓練（已有訓練好的模型時直接沿用）與推論，最後以官方檢查器核對格式，並比對 sha256 是否等於最終提交檔。

- 輸出 `outputs/submission.json`：1,392 張影像、64,770 個物件，sha256 `48b20d541f9c7bff0957aad3533abfd97e7e932720aff41bca6c82fdd4bec686`。最後一行印出 `identical to the final submission file` 才表示與最終提交檔逐位元相同。
- 上面的時間是在 RTX 4090 24 GB 上的實測（不含安裝套件），兩種做法的提交檔都與最終提交檔逐位元相同；需求與實測用的機器見 [docs/reproduction.md](docs/reproduction.md) 第 1 節。
- 只推論也要約 2.6 小時，是因為時間大多花在模型輸出之後：13 個偵測器的推論只占約 6 分鐘，逐片模組的幾何與同一案場內跨影像的一致化就占約 1 小時 50 分。這些處理在單一程序中依序執行；為了結果逐位元相同，BLAS 也固定為單執行緒（見 [docs/reproduction.md](docs/reproduction.md) 第 6 節）。

安裝、資料放置、逐位元相同的條件、續跑與環境變數見 [docs/reproduction.md](docs/reproduction.md)。

## 預訓練權重

`scripts/download_weights.py`（`reproduce.sh` 會呼叫）自原始發布處下載到 `inputs/pretrained/`，並核對模型檔的 SHA-256；之後的執行不連網。

| 檔案（在 `inputs/pretrained/` 內） | 用途 | 來源 | 授權 |
|---|---|---|---|
| `yolo26m-seg.pt` | EO／IR 模組分割的初始化 | Ultralytics YOLO26（assets v8.4.0） | AGPL-3.0 |
| `yolo26n.pt` | Ultralytics 訓練時的混合精度自我檢查 | Ultralytics YOLO26（assets v8.4.0） | AGPL-3.0 |
| `torchvision/checkpoints/resnet50-11ad3fa6.pth` | IR 狀態分類器與自我訓練學生的初始化 | torchvision `ResNet50_Weights.IMAGENET1K_V2` | torchvision 程式為 BSD-3-Clause，未替這組權重另附授權；權重以 ImageNet-1k 訓練，可能受其條款約束 |
| `dinov2-small-ed25f3a/` | EO 狀態分類器的初始化；破裂框分布外偵測與破裂最近鄰驗證的特徵 | Hugging Face `facebook/dinov2-small`（revision `ed25f3a`） | Apache-2.0 |
| `bert-base-chinese/` | 根因文字選擇（BERTScore） | Hugging Face `google-bert/bert-base-chinese`（revision `8f23c25`） | Apache-2.0 |

授權以各發布頁的最新條款為準。

## 訓練好的權重

訓練好的權重另附在 `SolarPanel_weights.zip`，發布在本專案的 Release v1.0.0：用法見上方「重現」，內容與 SHA-256 見 [docs/reproduction.md](docs/reproduction.md) 第 5 節。

## 文件

| 文件 | 內容 |
|---|---|
| [docs/method.md](docs/method.md) | 方法：任務與評分、系統總覽，依執行順序描述每一步的做法與參數，以及模型與訓練設定 |
| [docs/reproduction.md](docs/reproduction.md) | 重現：需求與實測環境、安裝、資料放置、執行、訓練好的權重、逐位元相同的條件、續跑、環境變數 |
| [docs/compliance.md](docs/compliance.md) | 合規：官方要求對照、聲明、預先產生的固定檔、授權 |

## 專案結構

```text
AICUP2026-SolarPanel-Team_10945/
├── solarpanel/          系統本體
│   ├── pipeline.py      入口：依序執行每個階段與步驟
│   ├── submission.py    組成提交檔、寫出官方 JSON、格式檢查
│   ├── reasons.py       根因文字
│   ├── common/          路徑、資料讀取、色盤、裁切分類器、跨影像軌跡、IoU 配對（選 IR 門檻用，不是官方評分）
│   ├── geometry/        YOLO 偵測、逐影像幾何、多邊形與去重、邊界精修、偵測器集成、由標註遮罩反推頂點、格點結構規則、無效多邊形修復
│   ├── eo/              EO 破裂判定、破裂重識別與影像拼接、欄線擬合與接點角點、邊的位移
│   ├── ir/              IR 熱斑判定、直推式自我訓練、k 近鄰異常分數、熱斑改判、灰階熱像補框與邊外移
│   ├── falsecolor/      偽彩色熱像：遮罩像素格與不可見邊、陣列層級高斯潛變數模型、熱斑形狀規則、跨影像對應與一致化
│   └── assets/          四個以 Training 預先產生的固定檔
├── tests/               單元測試
├── scripts/             prepare_data.py、download_weights.py、reproduce.sh、fit_hotspot_local_peak.py；asset_provenance/ 是其他固定檔的產生程式
├── docs/                method.md、reproduction.md、compliance.md
├── inputs/official/     官方壓縮檔放這裡（見 docs/reproduction.md）
├── outputs/             流程輸出：提交檔 submission.json；訓練好的模型與中間結果在 reproduce/
├── README.md            本文件
├── requirements.txt     固定版本的套件清單
├── .gitignore           inputs/、outputs/ 只保留資料夾與佔位檔，內容不進版本控制
└── LICENSE              GNU AGPL-3.0
```

## 測試

```bash
python -m unittest discover -s tests
```

在專案根目錄、已安裝的環境中執行；不需要官方資料、權重或網路。

## 合規

- 提交檔完全由 `scripts/reproduce.sh` 自動產生，沒有任何人工標註或逐筆修改；系統不讀任何 Testing 標註檔。
- 系統自動使用 Testing 影像本身（直推式自我訓練、無標註的統計量），也把標註遮罩當作幾何的觀測，並依它增刪少數框；部分步驟依 Public 分數決定是否採用，部分規則在檢視 Testing 的預測後修改。
- 官方要求的逐項對照、預先產生的固定檔與授權見 [docs/compliance.md](docs/compliance.md)。

## 授權

Copyright (C) 2026 TEAM_10945

以 [GNU AGPL-3.0-only](LICENSE) 授權釋出（Ultralytics YOLO 本身即為 AGPL-3.0）。官方競賽資料與預訓練權重不在本授權範圍內。
