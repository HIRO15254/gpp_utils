# 平滑化パイロット v1 実装仕様

2026-12-02 作成。非線形・問題例レベルの解空間平滑化を、本体エンジン（`src/solvers`）と条件IDに一切触れずに試すためのパイロット。
結果はパイロット品質であり、ベースライン（AGENTS.md）の run とは別物として扱う。ただしグラフ・初期解・ステップ数・計測点・ベイスン定義はベースラインにそろえる。

## 0. 背景（なぜこの4手法か）

GPP の目的関数 `f = cut + alpha*(|A|-|B|)^2` は ±1 スピンの2次形式＋定数なので、Flip 近傍でも Swap 近傍でも
「全近傍平均」は f の一次変換になる（Flip: `avg = c + (1-4/n)(f-c)`, `c = m/2 + alpha*n`。数値で確認済み）。
したがって既存の `all_average` / `weighted_average` は温度の読み替えと等価、`random_k_average` はそれに評価ノイズを足しただけになる。
意味のある平滑化は (a) f について非線形、(b) 問題例そのものを変える、(c) 探索履歴に依存する、のいずれかである。
本パイロットは次の4つを同じハーネスで比較する。

| 名前 | 種別 | 探索用目的関数 Φ | 平滑度 |
|---|---|---|---|
| `none` | — | `Φ = f` | — |
| `softmin` | (a) 非線形の近傍平均 | Flip 球上の Boltzmann 重み付き平均（局所自由エネルギー） | `beta` |
| `twohop` | (b) 問題例の平滑化 | 隣接行列を `(1-lam)*A + lam*kappa2*P2` に置き換えたカット | `lam` |
| `refpull` | (c) 参照解への引力 | `f + gamma * dist(x, r)`（r は暫定解） | `gamma` |
| `stun` | (a) 単調な非線形変換 | `1 - exp(-g*(f - f0))`（f0 は暫定解の値） | `g` |

## 1. 配置と不変条件

- 新規モジュール `src/pilot/`（`lib.rs` に `#[doc(hidden)] pub mod pilot;` を1行追加）と、新規バイナリ `gpp-pilot`（`src/bin/gpp_pilot/main.rs`、`Cargo.toml` に `[[bin]]` を追加）。
- 既存ファイルの変更はこの2箇所の追記だけ。`src/solvers`・`src/smoothing`・`src/experiment`・`src/storage`・`src/export` の挙動、`pinned_versions`、条件ID、既存テストを変えない。
  クレート内部の `pub(crate)` API（`PartitionState::cuts_at`、`graph_partition::descent::BestImprovement`、`optimization::rng::rng_for` など）は読み取り利用してよい。可視性を広げる必要があれば `pub(crate)` までにとどめ、報告に明記する。
- 依存クレートは増やさない（`rand`・`rand_mt`・`rayon`・`serde`・`serde_json`・`toml`・`clap`・`anyhow` は既にある）。
- `cargo fmt`、`cargo clippy --all-targets --locked -- -D warnings`、`cargo test --locked --lib pilot`、`cargo build --release --bin gpp-pilot` が通ること。

## 2. 問題・状態

- 実問題: グラフ G（`Graph::generate(&GraphSpec)`、ベースラインと同一グラフ）、`f(x) = cut_G(x) + alpha*(size_a - size_b)^2`、`alpha = 0.05`。
- 実状態は `PartitionState` で保持し、実評価値・暫定解・計測はすべて実目的関数 f で行う。
- 初期分割は本体エンジンと同じ導出（`Engine::new` 参照）: `rng_for(&[hash, nlabel, seed_le, b"initial"])`、Flip は各頂点 `init.gen::<bool>()`、Swap は前半 true の配列を `shuffle`。
- 暫定解 x*: 訪問した現行解のうち実評価値 f が最小のもの（同点は先着）。初期解も含む。

## 3. SA ループ（全平滑化に共通）

本体 `sa_real_flip` / `sa_real_swap` と同じ提案・判定・乱数消費にする。

- 乱数: `select_rng = rng_for(&[hash, nlabel, seed_le, alpha_bits_le, solver_json, b"", b"algorithm-v1", b"select"])`。
  `solver_json` は `serde_json::to_vec(&SolverSpec::Sa { temperature, smoothing: SmoothingSpec::None })`。
  **全平滑化で同じ select ストリームを使う**（共通乱数。`none` では本体とビット一致させる）。
- Flip: `v = select_rng.gen_range(0..n)`。Swap: 本体 `random_swap` と同じ（A に当たるまで・B に当たるまで一様に引く）。
- 判定: `delta = Φ(x') - Φ_cur`、`accept = delta < 0.0 || (T > 0.0 && select_rng.gen::<f64>() < (-delta / T).exp())`（u は右辺を評価するときだけ引く）。
- 受理したら実状態を更新し `Φ_cur = Φ(x')`。受理時に実評価値が暫定解より厳密に小さければ暫定解を更新。
- `none` のとき、`Φ(x')` は `flip_score` / `swap_score_across` と同じ式・同じビットにする。
  → **受入条件**: `none` で本体 `run_one`（同じグラフ・近傍・T・seed・10^4〜10^5 ステップ）と終了時の現行解・暫定解の分割が完全一致するテストを `src/pilot` に入れる（Flip/Swap、T>0 と T=0）。
- 参照解や f0 が変わって Φ の定義が変わる平滑化（`refpull`・`stun`）は、変化の直後に `Φ_cur` を新しい定義で再計算する。

## 4. 平滑化の定義

記法: `g_v = deg(v) - 2*cuts_at[v]`（Flip のカット差分）、`d = size_a - size_b`。
Flip の実差分は `Δ_v = g_v + alpha*(4 - 4d)`（v∈A）、`g_v + alpha*(4 + 4d)`（v∈B）。

### 4.1 `softmin { beta }`（beta > 0、または `inf`）

```
Φ_beta(x) = f(x) - (1/beta) * ln( (1 + Σ_{v=0..n-1} exp(-beta * Δ_v(x))) / (n + 1) )
Φ_inf(x)  = f(x) + min(0, min_v Δ_v(x))
```

- 平滑化に使う球は **近傍の種類によらず Flip 球（自分自身を含む n+1 点）**。Swap-SA でも同じ Φ を使う。
- beta→0 で全近傍平均（= f の一次変換、効果なし）、beta→∞ で「自分と Flip 近傍の最小値」。
- 実装: 側ごと・g の値ごとの頂点数ヒストグラム `cnt[side][g + G]`（整数）を保持し、`H_side = Σ_g cnt[side][g] * exp(-beta*g)` から `S = e^{-beta*alpha*(4-4d)} H_A + e^{-beta*alpha*(4+4d)} H_B` を得る。
  候補 x' の評価は、反転頂点とその隣接頂点の g の変化だけを反映して O(deg) で行う（Swap は a を仮適用→b を評価→棄却なら戻す、でもよい）。
  浮動小数点の累積誤差を残さない（H は整数ヒストグラムから計算するか、4096 受理ごとにヒストグラムから再計算）。
  `beta * g` が大きくても溢れないよう log-sum-exp（最大項でシフト）で計算する。
- **受入条件**: ランダムな小グラフ（n=30〜60、random/geometric）とランダム状態・SA途中状態で、(i) Φ(x) が全 n 近傍を列挙した素朴計算と相対 1e-9 以内で一致、(ii) Flip/Swap 候補の Φ(x') が「実際に適用して素朴計算」と一致、を beta ∈ {0.25, 1, 4, 16, inf} で確認するテスト。

### 4.2 `twohop { lam }`（0 ≤ lam ≤ 1）

`P2[i][j]` = i と j の共通隣接頂点数（i≠j）。`cut_P2(x) = Σ_{i<j} P2[i][j]*[x_i≠x_j] = Σ_k a_k*b_k`（a_k, b_k = 頂点 k の A 側・B 側の隣接数）。

```
kappa2 = m / Σ_{i<j} P2[i][j]          # = m / Σ_k C(deg(k), 2)。総重みを m にそろえる
Φ_lam(x) = (1-lam) * cut_G(x) + lam * kappa2 * cut_P2(x) + alpha * d^2
```

- lam=0 で `none` と同じ値（ビット一致までは不要）、lam=1 で直接の辺を無視した 2-hop グラフのカット。
- Flip 差分: `Δcut_P2(v) = Σ_{k∈N(v)} (2*same_k(v) - deg(k) - 1)`、`same_k(v)` = k の隣接頂点のうち v と同じ側の数（v 自身を含む）。
  k が v と同じ側なら `same_k(v) = deg(k) - cuts_at[k]`、反対側なら `same_k(v) = cuts_at[k]`。追加の状態は不要で O(deg(v))。
- Swap は a を反転した後の状態で b を評価する（仮適用→評価→棄却なら戻す）。
- 孤立頂点・次数1の頂点（P2 に寄与しない）でも動くこと。`Σ_k C(deg,2) = 0` のグラフはエラー。
- **受入条件**: 小グラフで P2 を陽に作った素朴計算と Φ・Flip差分・Swap差分が一致するテスト。

### 4.3 `refpull { gamma }`（gamma ≥ 0）

```
h(x, r)   = ハミング距離（x と r で側が異なる頂点数）
dist(x,r) = min(h, n - h)                 # 補集合の対称性を除く
Φ(x) = f(x) + gamma * dist(x, r)          # r = 現在の暫定解 x*
```

- h は差分更新する。暫定解が更新されたら r を差し替え、h を 0 に、`Φ_cur` を再計算する（暫定解は現行解なので h=0）。
- Swap では h が -2, 0, +2 変化する。
- **受入条件**: 素朴計算との一致テスト（r 更新をまたぐ軌跡で、毎ステップ Φ_cur を素朴計算と比較）。

### 4.4 `stun { g }`（g > 0）

```
f0 = 暫定解の実評価値 f(x*)
Φ(x) = 1 - exp(-g * (f(x) - f0))
```

- 設定の温度 T は「実効温度」として解釈し、Metropolis 判定には `T_stun = g * T` を使う（f ≈ f0 付近で `Φ ≈ g*(f-f0)` なので、g→0 で `none` の温度 T と一致する）。出力には設定値 T を記録する。
- 暫定解が更新されたら f0 を差し替え、`Φ_cur = 0` に再計算する。
- **受入条件**: 素朴計算との一致テスト。g=1e-9 で `none` と同じ受理列になること（同じ select ストリームなので、短い軌跡で分割が一致）。

### 4.5 `uniform { lam0 }`（0 ≤ lam0 ≤ 1。パイロット後の対照実験で追加）

全頂点対にスコアを付け、辺は `w1 = 1 - lam/2`、辺でない対は `w0 = lam/2` とする（lam = 1 で全対 0.5、lam = 0 で元のグラフ）。`lam` は探索中に `lam0` から 0 へ線形に下げる（`i` ステップ完了後の次の手では `lam = lam0 * (1 - i / max_steps)`）。

```
d = size_a - size_b,  |A||B| = (n^2 - d^2) / 4
Φ_lam(x) = (w1 - w0) * cut(x) + w0 * |A||B| + alpha * d^2
         = (1 - lam) * f(x) + lam * (alpha - 1/8) * d^2 + lam * n^2 / 8
```

- Swap（d が一定）では `Φ_lam = (1 - lam) * f + 定数` で、温度 `T / (1 - lam)` の SA と同じになる。Flip ではさらに不均衡の係数が `(alpha - lam/8) / (1 - lam)` に変わる（lam > 8 * alpha で負）。
- Φ がステップ数に依存するので、Φ の値を保持せず、手ごとに `ΔΦ = (1 - lam) * Δf + lam * (alpha - 1/8) * Δ(d^2)` を計算して Metropolis 判定（温度 T）に使う。提案と乱数は 3 節と同じ。`phi_cur` には定数項 `lam * n^2 / 8` を除いた値を記録する。
- **受入条件**: 全対の定義どおりの素朴計算と `ΔΦ` が一致すること。`lam0 = 0` で `none` と計測系列がビット単位で一致すること。

### 4.6 `cool { lam0 }`（0 ≤ lam0 ≤ 1）

`uniform` の温度の成分だけを残す。`Φ_lam = (1 - lam) * f`、すなわち温度を `T / (1 - lam0)` から `T` まで下げる徐冷である（`lam` の予定は 4.5 と同じ）。Swap では `uniform` と同じ計測系列になる。

## 5. 計測

- 計測点: ベースラインと同じ対数スケジュール（`experiment::measurement::checkpoints` の Logarithmic。0, 1..9, 10..90, …, max_steps）。
- 各計測点で記録: `f_cur`（現行解の実評価値）、`f_best`（暫定解の実評価値）、`phi_cur`、`basin_cur = f(y(x_n))`、`basin_best = f(y(x*))`、`size_diff = |size_a - size_b|`、`applied`（累積受理数）。
- ベイスン値は実目的関数・ジョブの近傍での最良改善山登り（`BestImprovement`、`max_basin_steps = 10000`、同点は tie RNG で一様）。本体 `runner.rs::basin`（`spec = None`）と同じ手順。
  tie RNG は本体と同じラベルにする（`measure_basins` / `measure_best_basin` を読んで同じ導出にする。`none` で本体の `basin_real`・`basin_best` と一致することをテストで確認できれば望ましい。できなければ報告に書く）。
  暫定解が前の計測点から変わっていなければ `basin_best` は再利用する。
- 計測は探索の乱数・状態に影響させない。

## 6. ジョブ・入出力

CLI: `gpp-pilot run --spec <pilot.toml> --out <dir> [--threads N]`

```toml
alpha = 0.05
max_steps = 1000000
run_seeds = [0, 1, 2, 3]
neighborhoods = ["flip"]            # "flip" / "swap"
thetas = [-1.0, -0.9, -0.8]         # 対数温度。T = 10^round(theta, 2)（make_baseline_v1.py と同じ式・同じビット）
# temperatures = [0.1, 1.0]         # thetas の代わりに T を直接指定してもよい（どちらか一方）

[[graphs]]
kind = "geometric"                  # "random" / "geometric"
node_count = 500
expected_degree = 5.0
seed = 0

[[smoothers]]
kind = "none"
[[smoothers]]
kind = "softmin"
beta = 1.0                          # または beta = "inf"
[[smoothers]]
kind = "twohop"
lam = 0.5
[[smoothers]]
kind = "refpull"
gamma = 0.02
[[smoothers]]
kind = "stun"
g = 0.05
[[smoothers]]
kind = "uniform"                    # または "cool"
lam0 = 0.39
```

- ジョブ = graphs × neighborhoods × thetas × smoothers × run_seeds の直積。rayon で並列実行、結果はスレッド数に依存しない。
- 出力: `<dir>/results.jsonl` に1ジョブ1行（完了順、ロックして追記・行ごとに flush）。
  ```json
  {"key":"<一意なジョブキー>","graph":{"kind":"geometric","n":500,"d":5.0,"seed":0,"hash":"..."},"neighborhood":"flip",
   "solver":"sa","theta":-0.5,"temperature":0.31622776601683794,"smoother":{"kind":"softmin","beta":1.0},"seed":0,
   "max_steps":1000000,"steps":[0,1,...],"f_cur":[...],"f_best":[...],"phi_cur":[...],"basin_cur":[...],"basin_best":[...],
   "size_diff":[...],"applied":[...],"elapsed_ms":123}
  ```
- 再開: 起動時に `results.jsonl` を読み、`key` が既にあるジョブは飛ばす（壊れた最終行は無視）。`key` はグラフ hash・近傍・T のビット・平滑化の種類とパラメータのビット・seed・max_steps・alpha から作る。
- `--max-seconds S`（任意）: 経過が S を超えたら新しいジョブを開始せず正常終了する。
- 進捗は stderr に「完了数/総数」を数秒おきに出す。

## 7. 性能の目安

n=500・10^6 ステップ・56 計測点で、`none` は本体 `gpp` の SA と同程度（1ジョブ 0.1〜0.2 秒/コア）、`softmin`・`twohop` はその 5 倍以内。

## 8. EO（第2段。SA 側の実装が済んでから別担当が `src/pilot/eo.rs` に追加）

- Swap 近傍の τ-EO を、重み付き問題例 `W = (1-lam)*A + lam*kappa2*P2` 上の適応度 `λ_i = good_W(i) / deg_W(i)` で動かす（lam=0 が通常の `default` 適応度の Swap-EO）。
  `good_W(i) = (1-lam)*(deg(i) - cuts_at[i]) + lam*kappa2*Σ_{k∈N(i)} (same_k(i) - 1)`、`deg_W(i) = (1-lam)*deg(i) + lam*kappa2*Σ_{k∈N(i)} (deg(k) - 1)`、`deg_W(i) = 0` の頂点は λ=1。
- 順位選択: 適応度の昇順に順位 r=1..n、重み `r^(-tau)`、同点は一様。1頂点目は全頂点から、2頂点目は「反対側の頂点が出るまで引き直す」。
- 常に受理。暫定解・計測・出力は SA と同じ（`"solver":"eo"`、`"tau"` を記録）。設定は `taus = [...]` と `[[eo_smoothers]]`（`none` / `twohop`）。
- 受入条件: lam=0 で本体 Swap-EO と統計的に整合（同じグラフ・τ・32 seed の `basin_best` 平均が標準誤差の範囲で一致）。適応度の差分更新が全再計算と一致するテスト。
