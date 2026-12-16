# 重現

`bash scripts/reproduce.sh` 從零產生最終提交檔：解開官方資料、下載預訓練權重、訓練模型、推論並組出提交檔，最後以官方檢查器核對格式，並比對 sha256 是否等於最終提交檔（1,392 張影像、64,770 個物件，sha256 `48b20d541f9c7bff0957aad3533abfd97e7e932720aff41bca6c82fdd4bec686`）。預設設定就是最終設定，不需要任何選項。`solarpanel/assets/` 的四個固定檔隨程式附上，執行時不重新產生（[compliance.md](compliance.md) 第 3 節）。

## 1. 需求與實測環境

| 項目 | 需求 | 實測 |
|---|---|---|
| 作業系統 | Linux x86_64，glibc ≥ 2.28 | Ubuntu 22.04.2 LTS，kernel 6.8，glibc 2.35 |
| Python | 3.10（`requirements.txt` 固定的是 Python 3.10 的套件） | 3.10.12，新建 venv，只裝 `requirements.txt` |
| GPU | NVIDIA，可用顯示記憶體約 24 GB；計算能力在 PyTorch 2.6.0+cu124 支援的 sm_50–sm_90 之內 | RTX 4090 24 GB |
| 驅動 | 支援 CUDA 12.4（Linux 550.54.14 以上）；不需要安裝 CUDA toolkit | 550.144.03 |
| CPU | 每張可見的 GPU 至少 8 個邏輯 CPU（第 6 節） | i7-13700K，24 個邏輯 CPU |
| 記憶體 | 約 21 GB（含檔案快取） | 31 GiB |
| 磁碟 | 約 11 GiB：環境 5.8、官方資料與解開的檔案 1.9、預訓練權重 0.6、輸出 2.7 | — |
| 網路 | 只在安裝套件（約 3.2 GB）與下載預訓練權重（約 0.66 GB）時需要 | — |
| 系統函式庫 | `opencv-python` 需要 `libgl1`、`libglib2.0-0`、`libxcb1`、`zlib1g` | — |

在上表的實測環境從頭執行一次約 6.4 小時（不含安裝套件），提交檔與最終提交檔逐位元相同。沒有在 Google Colab 上實測；在 Colab 上執行同樣需要上表的條件。

## 2. 安裝

```bash
python3.10 -m venv .venv && . .venv/bin/activate
PIP_NO_CACHE_DIR=1 python -m pip install -r requirements.txt
```

## 3. 資料放置

競賽資料不隨專案散布。請依競賽頁面 <https://www.aidea-web.tw/topic/3c8ec48b-0dff-4b14-9b5e-d91bbb98c699> 的指示取得以下 4 個檔案，以原檔名放到 `inputs/official/`。這是最終提交檔所用的檔案，可用 `sha256sum` 核對：

| 檔案 | 內容 | SHA-256 |
|---|---|---|
| `9_16_train_set.zip` | Training：1,046 組 EO／IR 影像與標註 | `fbeb9e51f1b3eae1bae88220a0029f04d6eca92f72f22398ff87ce3fd679fb58` |
| `9_30_test_set.zip` | Testing：696 組 EO／IR 影像 | `b70a46329114cdf4c06b5714a8ee1f9cde1d9aa202ce03c301de958fa028df4a` |
| `SolarDefectDataset_supplement.zip` | 資料集說明與 `train_groups.csv` | `efaa01cfce29cdaa7a1c95bc1c356326c324e1ac86ea1b1d445dd87fea61dd4e` |
| `evaluation_kit.zip` | 官方格式檢查器、Testing 影像清單、評分說明 | `130bd491c28fa9076439e7d7f5ff0b541e24d56cb45a5f7d2cdefec7413778a5` |

`scripts/prepare_data.py`（`reproduce.sh` 的第一步，重跑安全）：

- 把每個壓縮檔照原樣解開到同名資料夾（`evaluation_kit.zip` 的頂層資料夾 `author-kit_1012/` 解到 `evaluation_kit/`），逐檔核對大小與 CRC-32；缺檔時停下並指出應放的位置。
- 建立輸入連結資料夾 `inputs/view/`：以 3 個相對連結 `train/`、`test/`、`supplement/` 統一三個壓縮檔層次不同的資料，流程經由它讀 Training、Testing 與補充檔；官方格式檢查器與 Testing 影像清單直接讀 `inputs/official/evaluation_kit/`。

```text
inputs/
├── official/                          官方檔案
│   ├── *.zip                          上述 4 個壓縮檔
│   ├── 9_16_train_set/                Training
│   ├── 9_30_test_set/                 Testing
│   ├── SolarDefectDataset_supplement/ 資料集說明與 train_groups.csv
│   └── evaluation_kit/                官方 evaluation kit
├── pretrained/                        預訓練權重（scripts/download_weights.py 下載）
└── view/                              輸入連結資料夾（3 個相對連結）
```

## 4. 執行

```bash
bash scripts/reproduce.sh [WORK_DIR]    # 預設 outputs/reproduce
```

`reproduce.sh` 依序執行 `[1/4]` 解開資料（第 3 節）、`[2/4]` 下載預訓練權重（`scripts/download_weights.py`）、`[3/4]` 管線（訓練、推論、組出提交檔並以官方檢查器核對格式）、`[4/4]` 比對 sha256。成功時的最後幾行：

```text
格式檢查通過：評分程式會接受這個檔案。
  檔案大小    7.21 MB（上限 50 MB）
  影像        1392 / 1392 張
  物件        64770 個（solar_panel 63300、hotspot 1416、crack 54）
通過格式檢查只代表可以被正常評分，不代表分數高低。
[4/4] result
submission: <專案>/outputs/submission.json
48b20d541f9c7bff0957aad3533abfd97e7e932720aff41bca6c82fdd4bec686  <專案>/outputs/submission.json
identical to the final submission file
```

- 請以最後一行判斷結果：雜湊不同時，腳本印出 `differs from the final submission file (expected …)`，但結束碼仍是 0；只有在沒有產生 `submission.json` 時以 1 結束，前面的步驟失敗時以各自的結束碼停下。
- 提交檔寫在 `outputs/submission.json`，每次執行都會覆寫；訓練好的模型、預測與 `run_report.json`（每一步的設定與計數）在 `WORK_DIR`；Ultralytics 的設定檔另放在 `outputs/cache/`。
- 單獨檢查任一提交檔的格式：`python -m solarpanel.submission FILE`。
- `scripts/fit_hotspot_local_peak.py`（不在管線中）由 Training 重新擬合固定檔 `solarpanel/assets/hotspot_local_peak.json`（灰階局部亮點的邏輯迴歸），印出與附上的檔的最大差，超過 1e-9 時以 1 結束；預設不寫檔，加 `--output FILE` 才把結果寫到 FILE（不能是附上的檔）。它不需要預訓練權重，也不必跑完 `reproduce.sh`：先以 `python scripts/prepare_data.py` 建好 `inputs/view/`，另裝管線本身不用的 scikit-learn（`python -m pip install scikit-learn==1.7.2`），再執行 `python scripts/fit_hotspot_local_peak.py`。

## 5. 訓練好的權重

另附的 `SolarPanel_weights.zip` 收錄一次從頭建置訓練出的權重（該次提交檔與最終提交檔逐位元相同）：13 個 YOLO26m-seg 偵測器、3 個 EO 與 3 個 IR 狀態分類器、7 個邊界精修 CNN，以及 5 個自我訓練學生。它發布在本專案的 Release v1.0.0（1,814,789,610 bytes，sha256 `c48bbaa7c90f8e3e1a6ee452304aa2611c710d26b1ff266d4e2f78abd710ea0a`）。

```bash
curl -LO https://github.com/ArnoldChen0601/AICUP2026-SolarPanel-Team_10945/releases/download/v1.0.0/SolarPanel_weights.zip
echo "c48bbaa7c90f8e3e1a6ee452304aa2611c710d26b1ff266d4e2f78abd710ea0a  SolarPanel_weights.zip" | sha256sum -c -
unzip SolarPanel_weights.zip    # 在專案根目錄解開，檔案進到 outputs/reproduce/
bash scripts/reproduce.sh
```

- 管線沿用解開的偵測器、分類器與邊界精修 CNN（第 7 節），只重新產生預測與後續步驟；實測約 2.6 小時，提交檔與最終提交檔逐位元相同。
- 自我訓練學生的紀錄綁定原建置的絕對路徑，所以放在管線不讀的 `ir_cotrain_students/`；管線會在 `ir_cotrain/` 以確定性的方式重新訓練學生（約 4 分鐘），結果與附上的相同。
- YOLO 檢查點中記錄的建置路徑已改成相對路徑，張量未變。
- 使用其他 `WORK_DIR` 時，把解開的 `outputs/reproduce/` 內容放到該資料夾。

## 6. 逐位元相同的條件

以下幾項不同時，提交檔可能與最終提交檔不同（但仍是合法的提交檔）：

- **CPU 數量**：Ultralytics 把 YOLO 資料載入的 worker 數（8 個）限制在「邏輯 CPU 數除以可見 GPU 數」以內，worker 數不同時，資料增強的抽樣就不同。多 GPU 的機器請以 `CUDA_VISIBLE_DEVICES` 只留一張 GPU。
- **顯示記憶體**：YOLO 訓練實測保留到 23.1 GiB。不足時，Ultralytics 在第一個 epoch 會把 batch 減半重來（結果不同），之後的 epoch 則直接停止。
- **GPU 與驅動**：實測只有 RTX 4090 與第 1 節的驅動；其他型號可能因浮點運算順序而略有差異。
- **套件版本**：`requirements.txt` 的版本全部固定；程式只檢查 Ultralytics 的版本，其他套件換成不同版本時結果可能不同。

以下幾項由程式在啟動或訓練前檢查，不符時停下並說明原因，不會產生提交檔：

- **單執行緒 BLAS**：偽彩色陣列層級高斯潛變數模型的期望傳播（[method.md](method.md) 第 7.2 節）在多執行緒 BLAS 下會收斂到不同的結果。`reproduce.sh` 把 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 設為 1；直接執行 `python -m solarpanel.pipeline` 而沒有設定時，程式會停下。
- **Ultralytics 版本**：YOLO 訓練要求 8.4.156。
- **暫存目錄**：`TMPDIR` 的路徑不得超過 75 個字元，否則資料載入的 worker（以 AF_UNIX socket 溝通，路徑上限 107 個字元）會卡住。
- **權重路徑**：bert_score 0.3.13 會把路徑中含有 `t5` 的模型當成 T5 載入，所以專案路徑（或 `SOLARPANEL_PRETRAINED`）不得含有 `t5`。

## 7. 中斷後續跑與模型的沿用

以同一個 `WORK_DIR` 重跑即可接續：

| 項目 | 沿用的條件 | 不符時 |
|---|---|---|
| YOLO 的預測檔、IR 交叉驗證的折外預測框、門檻選擇、EO 與 IR 狀態模型、文字與軌跡快取 | 檔案存在（不核對內容） | 重新產生 |
| YOLO 的訓練 | `last.pt` 存在，且完成標記記錄的種子相符 | 從頭重新訓練；未完成的舊資料夾改名為 `*.incomplete`（成功後可刪除） |
| 自我訓練學生 | 訓練紀錄（含絕對影像路徑）與來源紀錄（教師權重、輸入影像，以及 `ir/cotrain.py` 與其相依模組原始碼的雜湊）都相符 | 停下 |
| 邊界精修 CNN | 簽章（固定檔的雜湊與超參數，不含路徑）相符 | 停下 |

改過程式或 `solarpanel/assets/` 之後，請改用新的 `WORK_DIR`，否則大部分舊模型會被直接沿用。專案搬到其他路徑後，學生的紀錄不再相符而停下；刪除 `WORK_DIR/ir_cotrain/full_student_*.pt` 後會重新訓練學生（確定性的，約 4 分鐘）。

## 8. 環境變數

| 變數 | 預設 | 作用 |
|---|---|---|
| `WORK_DIR`（`reproduce.sh` 的第一個參數） | `${SOLARPANEL_OUTPUT:-<專案>/outputs}/reproduce` | 工作資料夾：訓練好的模型、預測與 `run_report.json`；相對路徑以呼叫時的目錄為準 |
| `PYTHON` | `python3` | `reproduce.sh` 使用的直譯器 |
| `SOLARPANEL_OUTPUT` | `<專案>/outputs` | 輸出的根目錄：提交檔 `submission.json` 與 Ultralytics 設定的 `cache/`；經 `reproduce.sh` 執行時，相對路徑以呼叫時的目錄為準 |
| `SOLARPANEL_PRETRAINED` | `<專案>/inputs/pretrained` | 預訓練權重的位置 |
| `TMPDIR` | `/tmp` | 暫存目錄，至多 75 個字元 |
| `CUDA_VISIBLE_DEVICES` | — | 多 GPU 時只留一張 |

`reproduce.sh` 另外固定設定單執行緒 BLAS、`PYTHONUTF8=1`、`TOKENIZERS_PARALLELISM=false`，並在下載權重後設定 Hugging Face 離線模式，之後不需要網路。直接執行 `python -m solarpanel.pipeline --work DIR` 或 `python -m solarpanel.submission FILE` 時，`DIR` 與 `FILE` 的相對路徑以專案根目錄為準；這時若要設定 `SOLARPANEL_OUTPUT`，請用絕對路徑。

## 9. 測試

```bash
python -m unittest discover -s tests
```

在專案根目錄、已安裝的環境中執行；不需要官方資料、權重或網路，沒有 CUDA 時有一項略過。輸出中夾雜的自我訓練進度（JSON）與「official checker not found」訊息是正常的。測試檢查的是程式的行為，不是重現結果本身。
