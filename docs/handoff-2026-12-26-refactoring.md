# ハンドオフ資料: リファクタリング（2026-12-26 作成）

新しいセッションで続きを始めるための資料。見た目の作業は [`handoff-2026-12-25.md`](handoff-2026-12-25.md)、ルールと仕様は [`specification.md`](specification.md)、コマンドとコミットの書き方は [`../AGENTS.md`](../AGENTS.md) を参照。

行番号と行数は `4354b6e`（バージョン 0.1.0 の直後）のもの。作業が進むとずれるので、名前で探す。

## 1. 目的と範囲

- **ゲームの挙動と見た目を変えずに**、`world.py` と `main.py` を直しやすくする。
- 挙動を変える修正（4のバグの候補など）は、リファクタリングのコミットに混ぜず、`fix` として分ける。
- ほかのモジュールは役割ごとに分かれているので、急いで直さない。

| 場所 | 規模 |
|---|---|
| `world.py` | 10,352行。モジュール直下の定数の代入が約400個 |
| `GameWorld`（`world.py:4064`） | 6,289行。全6ステージの規則が1つのクラスにある |
| `GameWorld.update`（`world.py:4591`） | 295行 |
| `GameWindow.on_draw`（`main.py:2246`） | 906行。描画の全パスが1つの関数にある |

## 2. 計画と進み具合

上から順に進め、項目ごとにコミットする。終わったら「状態」を更新する。

| # | 項目 | 状態 |
|---|---|---|
| 1 | `GameWorld` の `__init__` と `reset()` の二重管理をなくす | 済み。`__init__` が `reset()` を呼ぶ |
| 2 | バリアの描画の3重複をまとめる | 済み。`_draw_boss_barrier` と `_draw_barrier` |
| 3 | 標的の種類ごとの分岐の重複をまとめる | 済み。`_targets_of_kind`、`_find_target`、`_damage_target` |
| 4 | `on_draw` をパスごとのメソッドに分ける | 済み。描くものを `_Scene` に集めてから、メソッドごとに描く |
| 5 | `world.py` をファイルに分ける | 未着手 |
| 6 | 小さな掃除 | 未着手 |

### 1. `__init__` と `reset()`

ステージの配置、`PlayerState` の作成、フラグの初期値が両方に書かれている。片方だけを直すと、リトライしたときだけのバグになる。共通の初期化メソッドに移し、両方から呼ぶ。

- **`_rng` を引く順序を保つ**: クレーター → 月の施設 → `_reset_mission_state` の補給役の撃破数。順序が変わると、同じ `seed` でも別のゲームになる。
- `reset()` は `_rng` を作り直さないので、月の地形はリトライのたびに変わる。今の挙動として保つ。
- `reset()` で作り直さないもの: `rail`、`squadron`、`planet`、`invincible`、視点（`close_view`、`_view_t`）、`camera` の位置、残骸の種類の順番（`_wreck_rng`、`_wreck_variants`）。

### 2. バリアの描画

`on_draw` の中の月のタワー、採掘ボス、八面体の3か所で、面と辺の描画がほぼ同じ。頂点と、どの角が生きているかを渡す1つの関数にする。色、線の太さ、透明度には小さな違いがある（月のタワーのほうが少し濃く、太い）ので、引数として残す。

### 3. 標的の種類ごとの分岐

`_fire_instant_laser`、`_try_missile_hit`、`_try_hit_*` が、「IDで探す → 距離を判定する → ダメージを与える」を種類ごとに繰り返す。標的の検索とダメージの振り分けを共通にする。

- ミサイルの命中の余裕は種類で違う（多くは0.65、岩とポッドは0.70、ボスの本体は0.85）。値を保つ。
- 戦車の中心は `position + normal * 0.55`。
- `_update_projectiles` が種類を調べる順番（ビーコン → 砲台 → 岩 → ボス → 敵 → 戦車）も挙動の一部。

### 4. `on_draw`

描画リストの作成、不透明、ガイド線、半透明、弾、HUD に分ける。描く順番と、OpenGL の状態（ブレンド、深度の書き込み、カリング、ポリゴンオフセット）の切り替えを変えない。`tools/capture.py` の `closest` は `_draw_solids` を差し替えて、その時点の行列を読む。

### 5. `world.py` の分割

1. データクラスと、それだけに使う定数を出す。
2. ステージの配置を作る `_build_*`（約2,500行）を出す。
3. ステージ別の更新処理を `GameWorld` から出す。テストが `world._…` を多く使うので影響が大きい。始める前に、分け方をユーザーに確認する。

1と2はほぼ移動だけで済む。`dswarm.world` から読み込んでいるコード（`main.py`、`simulation.py`、`tools/`、`tests/`）は、移した先から読むように直す。

### 6. 小さな掃除

- 使われていない定数と属性: `PLAYER_SHOT_SPEED`、`STATION_WAVE_COUNT`、`STATION_HATCH_DRONES_PER_HATCH`、`FLEET_GUN_PORT_RADIUS`、`_descent_angle_start`、`descent_enemies`
- テストからしか使われていない関数: `build_pillar_mesh`、`build_crater_wall_mesh`、`build_impact_marker_mesh`、`ray_crater_ridge_intersect`、`compute_strike_beam_geometry`。消すなら、そのテストも一緒に消す。
- `simulation.py` と `tools/` が使う private メソッド（`_is_turret_visible_to_player`、`_is_boss_core_targetable`、`_is_fleet_boss_exposed`）は、公開メソッドにする。

## 3. 挙動が変わっていないことの確認

AGENTS.md の4つのチェックに加えて、変更の前後を比べる。

- **チェックは並行して実行する**。テストは `hatch test -- -n 4` で約45秒（並列なしは約160秒）。作成時点では192件すべて通る。
- **ルール（`world.py`）**: 種を決めた模擬プレイで、`GameWorld` の全属性が前後で一致すること。1では、変更前の `src` を `git archive` で別のフォルダーに出し、全6ステージ・2つの腕前で10秒ごとと `reset()` の前後の状態を比べた。

  **`simulate-player` の出力をそのまま比べてはいけない**。模擬プレイヤーは弾を `id()` で見分けるので（`simulation.py` の `find_threats`）、規則が同じでも、メモリの配置が変わるだけで結果がずれる。比べるときは、`dswarm.simulation.id` を、オブジェクトを保持して通し番号を返す関数に差し替える。
- **描画（`main.py`）**: 決めた時刻の画像が、前後で一致すること。`GameWindow` は種を渡さずに `GameWorld` を作るので、比べるスクリプトの側で種を固定する。実機のゲームパッドは並列で開くと失敗するので、`InputManager._attach_initial_device` を無効にする。バリアは、各ボス戦の、バリアの角が欠けた場面でも比べる。

`hatch check code` の98件と `hatch check fmt` の3件の指摘は、すべて未追跡の `previews/` のもの。追跡しているファイルには指摘がない。

## 4. 見つけたバグの候補（未修正）

- 宇宙と小惑星帯のボス戦では、コースの終わりで手前へ戻るときに、弾や残骸の位置をずらす（`GameWorld.update`）。`voxel_bursts`（補給役の敵が崩れる演出）だけは、ずらす処理がない。戻る瞬間に演出が消えて見えるはず（再現はしていない）。

- 月のタワーのバリアを描いた後だけ、カリング（`GL_CULL_FACE`）が有効のまま残り、続くレーザーの円や影の描画に効く。意図したものではなさそうだが、見た目を変えないために残した（`_draw_boss_barrier`）。
- `test_moon_stage_mini_tanks_patrol_near_plants_and_jolt_ship_harmlessly` は、`seed` を渡さないので、地形によって約11%（種150個のうち16個）で失敗する。照準が戦車に合うことを確かめる終わりの部分。0.1.0 でも同じ種で失敗する。

## 5. 進め方の約束

- やり取りは日本語。項目ごとにコミットし、この資料の「状態」も更新する。
- ファイルを増やしたり動かしたりしたら、AGENTS.md の Repository Layout も更新する。
