# 固定檔的產生程式

`solarpanel/assets/` 的四個固定檔只用 Training 預先產生，隨程式發布，執行時不重新產生。本資料夾附上產生它們的程式。

| 固定檔 | 產生程式 | 輸入 | 重產 |
|---|---|---|---|
| `folds.csv` | `write_folds_csv.py` 寫出；五折欄由快照內 `solarpanel/common/folds.py` 的 `grouped_folds` 指定（以群組為單位平衡，種子 20260927） | 快照內 `Dataset/9_16_train_set_5_folds/duplicate_edges.csv`：1,524 對近似重複影像組（pHash 漢明距離、128 px 灰階相關、正規化平均絕對誤差），758 個群組是這些配對的連通分量 | 由近似重複配對可以重算群組與五折；`write_folds_csv.py` 讀取的更早期衍生資料，以及算出近似重複配對的程式與門檻，沒有保存 |
| `hotspot_local_peak.json` | `scripts/fit_hotspot_local_peak.py` | Training 的 IR 標註與 `train_groups.csv` | 可以直接執行，重新擬合與附上的檔逐位元相同 |
| `edge_refinement.json` | 快照內 `scripts/fit_edge_refinement.py` | 快照內 `scripts/run_cv.py` 在 Training 五折交叉驗證的折外輸出 | 要先以快照的程式重跑五折交叉驗證 |
| `edge_cnn_starts.json.gz` | 快照內 `scripts/fit_edge_cnn_starts.py` | 同上 | 同上 |

- `generation_code_snapshot.tar.gz`：產生上述固定檔時的程式快照，包含當時的 `solarpanel/`、`scripts/`、`requirements.txt` 與 `Dataset/9_16_train_set_5_folds/`。它是較早的版本，只用來產生固定檔；本專案的系統是上一層的 `solarpanel/`。兩個邊界精修固定檔的擬合程式要在這份快照上執行，現行的 `solarpanel/` 沒有它們用到的模組。
- 四個固定檔與快照內的副本逐位元相同。
- 檔案的 SHA-256：`generation_code_snapshot.tar.gz` 為 `5f17feceb3bd5abf8cb90677d51bca6501fa103e3e0301e89f8fc074f3c59899`，`write_folds_csv.py` 為 `be12a12b630cf2c5515cec4116e7662ec5a702fa4de1819bdefc8760e9ec3871`。
