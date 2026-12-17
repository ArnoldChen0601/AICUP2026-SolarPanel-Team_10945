# 合規

本文件把競賽規則（競賽頁面的「第五階段：成績公布與文件審查」與競賽規範第 4、5、7、8、9、15 條）逐項對到本專案的作法，並列出必要的聲明、預先產生的固定檔與所用資源的授權。

## 1. 官方要求對照

括號內是競賽規範的條次（不是最終報告撰寫說明的章節）。

| 要求 | 狀態 | 在哪裡 |
|---|---|---|
| 模型架構與演算法說明（7.2） | 有 | [method.md](method.md) |
| 資料前處理、模型訓練及推論之原始程式碼與操作說明（7.3） | 部分 | 程式：`scripts/prepare_data.py`、`solarpanel/`（入口 `pipeline.py`）、`scripts/fit_hotspot_local_peak.py`、`scripts/asset_provenance/`；操作說明：[README.md](../README.md)、[reproduction.md](reproduction.md)。`solarpanel/assets/` 另外三個固定檔的產生程式附在 `scripts/asset_provenance/`，但它們讀的中間輸入沒有保存，不能直接重產；由 Training 擬合或選出、或在 Testing 影像上量出的常數，計算它們的程式不在交出檔內（第 3 節） |
| 模型權重（7.4、第五階段） | 有 | 預訓練權重由 `scripts/download_weights.py` 自原始發布處下載並核對模型檔的 SHA-256；訓練好的權重在另附的 `SolarPanel_weights.zip`，發布在本專案的 Release v1.0.0（[reproduction.md](reproduction.md) 第 5 節） |
| 參數設定（7.4） | 有 | 程式內的預設值就是最終設定，執行時不需任何選項；[method.md](method.md) 附錄 A；每次執行寫出的 `run_report.json` |
| 執行環境（7.4） | 有 | `requirements.txt`（全部套件固定版本）；[reproduction.md](reproduction.md) 第 1 節 |
| 額外使用之資料、模型、套件及其他資源說明（4.2、7.5） | 有 | 系統使用的外部資料與模型只有五個公開的預訓練權重（[README.md](../README.md) 的預訓練權重表）；套件見 `requirements.txt`（重新擬合 `hotspot_local_peak.json` 時另需 scikit-learn）；授權見第 4 節 |
| 自行製作之訓練資料（7.6） | 有 | 自製的訓練資料只有邊界精修 CNN 的訓練樣本 `solarpanel/assets/edge_cnn_starts.json.gz`；其餘三個固定檔是驗證分組與預先擬合的係數。產生程式見 `scripts/asset_provenance/` 與 `scripts/fit_hotspot_local_peak.py`（第 3 節） |
| 引用他人方法、模型、程式與資料，並遵守授權（9） | 有 | [method.md](method.md) 的參考文獻；第 4 節 |
| 不得以人工方式標註、修改、補正或調整測試資料及預測結果，結果須由系統自動產生（5） | 有 | 提交檔完全由 `scripts/reproduce.sh` 自動產生（第 2 節） |
| 能在主辦單位指定環境或 Google Colab 執行並重現（8） | 部分 | 在實測環境從頭執行，與最終提交檔逐位元相同；Google Colab 與其他 GPU 未實測（[reproduction.md](reproduction.md) 第 1、6 節） |
| 參賽隊伍成員資料（7.1）、指導教授或業師（15） | 不在程式庫 | 寫在最終報告 |

## 2. 聲明

- 提交檔完全由 `scripts/reproduce.sh` 自動產生，沒有任何人工標註或逐筆修改；系統不讀任何 Testing 標註檔。
- 系統自動使用 Testing 影像本身：直推式自我訓練（學生模型以 Training 標註加上由 Testing 影像產生的偽標籤訓練）、由 Testing 影像估計的統計量（部分已寫成程式中的常數），以及把多張 Testing 影像一起處理的軌跡、影像拼接與跨影像對應（[method.md](method.md) 第 4、5、7 節）。
- 系統把標註遮罩（主辦單位把標註多邊形以外填黑後的非黑區域）當作幾何的觀測，用來放置模組的邊，並依它增刪少數框（[method.md](method.md) 第 3、4.5、6、7 節）。
- 部分步驟依 Public Leaderboard 的分數決定是否採用。
- 部分規則的條件（例如格點結構規則）是在檢視 Testing 的預測之後修改的；檢視的判斷不直接進入提交檔，也不用來逐筆改判。
- 根因文字的串接句各由兩句 Training 原句串接而成，由程式依最終類別與配對影像的狀態自動選用；廣義中位字串搜尋從程式內寫定的起點句開始（`reasons.py`），起點句本身不出現在提交檔（[method.md](method.md) 第 8 節）。

## 3. 預先產生的固定檔

`solarpanel/assets/` 的四個檔只用 Training 預先產生，隨程式發布，執行時不重新產生；產生程式見 `scripts/asset_provenance/README.md`。其中只有 `edge_cnn_starts.json.gz` 是訓練資料：

| 檔案 | 類別 | 內容 | 產生方式 | 能否以交出的檔案重產 |
|---|---|---|---|---|
| `folds.csv` | 驗證分組 | Training 影像組的近似重複群組；程式只讀 `scene_id`、`component_id`、`anomaly_stratum`、`eo_crack`、`ir_hotspot` 五欄，每次執行據此切成 3 折分組交叉驗證（檔內另存研究期間的五折欄） | Training 近似重複影像配對的連通分量 | 部分：由近似重複配對可以重算群組與五折欄（`scripts/asset_provenance/`）；算出配對的程式與門檻沒有保存 |
| `hotspot_local_peak.json` | 模型係數 | 灰階局部亮點的邏輯迴歸（標準化參數與係數） | 以 Training 的 IR 標註擬合 | 可以：`scripts/fit_hotspot_local_peak.py`（[reproduction.md](reproduction.md) 第 4 節） |
| `edge_refinement.json` | 模型係數 | 邊界精修嶺迴歸的係數（EO、IR 各一組） | 以 Training 五折交叉驗證的折外預測框擬合 | 擬合程式在 `scripts/asset_provenance/` 的程式快照中；要先以快照的程式重跑五折交叉驗證 |
| `edge_cnn_starts.json.gz` | 訓練資料 | 邊界精修 CNN 的訓練樣本：折外預測框的共用邊，以及隨機擾動的標註邊 | 同上 | 否：同上 |

寫在程式裡、由 Training 擬合或選出、或在 Testing 影像上量出的常數，計算或選擇它們的程式不在交出檔內。

## 4. 授權

**預訓練權重**：系統只用 [README.md](../README.md) 預訓練權重表中的五個公開權重，由 `scripts/download_weights.py` 下載並核對模型檔的 SHA-256。

- YOLO26（`yolo26m-seg.pt`、`yolo26n.pt`）：Ultralytics 表示 YOLO26 的程式與模型以 AGPL-3.0 或 Ultralytics Enterprise License 授權；以它訓練出的偵測器同樣適用 AGPL-3.0。
- DINOv2-small、bert-base-chinese：模型卡標示 Apache-2.0。
- ResNet-50（torchvision `IMAGENET1K_V2`）：torchvision 的程式為 BSD-3-Clause，未替這組權重另附授權，並說明預訓練模型可能受訓練資料（ImageNet）的條款約束。

**直接相依的套件**（安裝時的授權資訊）：

| 套件 | 授權 |
|---|---|
| torch、torchvision、numpy、scipy、networkx、shapely | BSD-3-Clause（shapely 內含的 GEOS 為 LGPL-2.1） |
| ultralytics | AGPL-3.0 |
| transformers、opencv-python | Apache-2.0（opencv-python 的封裝部分為 MIT） |
| bert-score、PyYAML | MIT |
| Pillow | MIT-CMU |
| matplotlib | Matplotlib License（PSF 系） |
| scikit-learn（只有 `scripts/fit_hotspot_local_peak.py` 使用；不在 `requirements.txt`） | BSD-3-Clause |

間接相依的 NVIDIA CUDA 套件（如 cuDNN、cuBLAS）適用 NVIDIA 的專有授權。

**本專案**：以 GNU AGPL-3.0-only 釋出（Ultralytics YOLO 本身即為 AGPL-3.0）。官方競賽資料與預訓練權重不在本授權範圍內，也不隨專案散布。
