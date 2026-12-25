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
| 3 | 標的の種類ごとの分岐の重複をまとめる | 済み。今は `weapons.py` の `_targets_of_kind`、`_find_target` と、`damage.py` の `damage_target` |
| 4 | `on_draw` をパスごとのメソッドに分ける | 済み。描くものを `_Scene` に集めてから、メソッドごとに描く |
| 5 | `world.py` をファイルに分ける | 済み |
| 6 | 小さな掃除 | 済み |
| 7 | 共通の敵・武器・ダメージを `GameWorld` から出す | 済み。`enemies.py`、`weapons.py`、`damage.py`、`poses.py` |
| 8 | `main.py` の長い関数を分ける | 済み。`_draw_tower_strikes` と `GameWindow.__init__` |
| 9 | 月の戦車を、ほかの雑魚敵と同じ `Enemy` として扱う | 済み。`Enemy` の派生クラス `MoonTank`（`kind` は `tank`） |

### 1. `__init__` と `reset()`

ステージの配置、`PlayerState` の作成、フラグの初期値が両方に書かれている。片方だけを直すと、リトライしたときだけのバグになる。共通の初期化メソッドに移し、両方から呼ぶ。

- **`rng` を引く順序を保つ**: クレーター → 月の施設 → `_reset_mission_state` の補給役の撃破数。順序が変わると、同じ `seed` でも別のゲームになる。
- `reset()` は `rng` を作り直さないので、月の地形はリトライのたびに変わる。今の挙動として保つ。
- `reset()` で作り直さないもの: `rail`、`squadron`、`planet`、`invincible`、視点（`close_view`、`_view_t`）、`camera` の位置、残骸の種類の順番（`_wreck_rng`、`_wreck_variants`）。

### 2. バリアの描画

`on_draw` の中の月のタワー、採掘ボス、八面体の3か所で、面と辺の描画がほぼ同じ。頂点と、どの角が生きているかを渡す1つの関数にする。色、線の太さ、透明度には小さな違いがある（月のタワーのほうが少し濃く、太い）ので、引数として残す。

### 3. 標的の種類ごとの分岐

`_fire_instant_laser`、`_try_missile_hit`、`_try_hit_*` が、「IDで探す → 距離を判定する → ダメージを与える」を種類ごとに繰り返す。標的の検索とダメージの振り分けを共通にする。

- ミサイルの命中の余裕は種類で違う（多くは0.65、岩とポッドは0.70、ボスの本体は0.85）。値を保つ。
- 戦車の中心は `position + normal * 0.55`。
- `update_projectiles` が種類を調べる順番（ビーコン → 砲台 → 岩 → ボス → 敵 → 戦車）も挙動の一部。

### 4. `on_draw`

描画リストの作成、不透明、ガイド線、半透明、弾、HUD に分ける。描く順番と、OpenGL の状態（ブレンド、深度の書き込み、カリング、ポリゴンオフセット）の切り替えを変えない。`tools/capture.py` の `closest` は `_draw_solids` を差し替えて、その時点の行列を読む。

### 5. `world.py` の分割

1. 定数を `tuning.py`、データクラスと種類の型を `entities.py` に出した。はじめは定数を使う側に分ける計画だったが、要塞や艦隊の調整値の組が複数のファイルに割れるので、1か所にまとめた。データクラスや関数に依存する値（`CameraView` の各視点など）だけは `world.py` に残る。
2. ステージの配置を作る `build_*` を `placement.py` に出した。ほかのファイルから使うので、名前の先頭の `_` を取った。
   その後、`GameWorld.update` を、進む・操縦する・照準する・攻撃する、などのメソッドに分けた。
3. ステージ固有の規則を `stages/` に出した。ステージごとに `MoonStage` のようなクラスがあり、`world.moon_stage` で使う。

   - 描画や模擬プレイヤーも読む状態は `GameWorld` に残した。そのステージの処理しか使わない状態だけを、ステージのクラスに移した。
   - 6つともいつも作られ、ほかのステージでは何もしない。`reset()` のたびに作り直す（`_create_stages`）ので、状態の初期値は `__init__` に書けばよい。
   - ステージのクラスから使う `GameWorld` のメソッドと、外から使うステージのメソッドは、先頭の `_` を取った。
   - ステージのファイルは `GameWorld` を型だけに使う（実行時に読み込むと循環する）。
   - 複数のステージで使う V 字編隊（`_update_v_formation`）は、`world.py` に残した。共通の敵は、7で `enemies.py` に移した。

- 読み込みの向きは `tuning` ← `entities` ← `placement`・`poses` ← `stages/`・`enemies`・`weapons`・`damage` ← `world` の一方向。
- **名前を移すときは `assets/` も調べる**。Blender のスクリプトも `dswarm` から定数を読むが、テストも型チェックもこれを通らない。移した後は、変更の前後のスクリプトで一時フォルダーに書き出して比べる（1と2では、変えた3本と艦隊の計64ファイルがすべて一致した）。
- リポジトリの `.model` の多くは、変更前のスクリプトで書き出しても一致しない。原因は調べていない。
- 未追跡の `previews/` のスクリプトは、テストや型チェックの対象に入っていない。名前を移したら、残っている2本（`camera_views.py`、`breakup-concepts/list_parts.py`）も動かして確かめる。

### 6. 小さな掃除

使われていない定数と、テストからしか使われていない関数を消した。月の地形とレーザーのテストは、ゲームが使う関数（`raycast_moon_terrain`、`compute_moon_beam_geometry`）で確かめるように直した。`simulation.py` と `tools/` が使う判定（`is_turret_visible_to_player`、`is_boss_core_targetable`、`is_fleet_boss_exposed`）は、公開メソッドにした。

### 7. 共通の敵・武器・ダメージ

`EnemyMotion`（`world.enemy_motion`）、`Weapons`（`world.weapons`）、`Damage`（`world.damage`）に分けた。`world.py` は3,611行から1,844行になった。

- ステージのクラスと違い、状態を持たない。状態はすべて `GameWorld` にあるので、`reset()` でも作り直さない。
- ボスの部位を壊したときと、ボスを倒したときの処理は、ボスごとの分岐をやめ、そのステージのクラスに移した（`apply_damage_to_tower_part`、`destroy_mining_part`、`finish_siege` など）。`damage.py` には、共通の判定と振り分けだけが残る。

### 8. `main.py` の長い関数

レーザーの描画は、線の種類ごとのメソッドと、1本を表す `_Beam` に分けた。`__init__` は、モデル、線や円などの形、HUD を作るメソッドに分けた。

### 9. 月の戦車

`world.moon_tanks` と標的の種類 `moon_tank` をなくし、`world.enemies` に入れた。動きは `EnemyMotion.update_enemies` から `MoonStage.update_tank`、ダメージは `apply_damage_to_enemy` から `MoonStage.apply_damage_to_tank` に渡す。

- `world.enemies` では編隊より前に置く。弾を撃つ順番（`shot_id`）が前と同じになる。
- 発砲の間隔と弾の散り方は `number`（戦車だけの通し番号）で決まる。`enemy_id` は編隊の番号の続きなので、使うと挙動が変わる。
- ほかの雑魚敵と違う点は、前の挙動のまま残した。撃破数（`player.kills`）に入らない、僚機の撃破でも点が半分にならない、体当たりの判定がない、僚機と模擬プレイヤーは狙わない。戦車は照準を乱すだけの最も弱い雑魚敵なので、**ほかの雑魚敵に揃えない**と決めた。

### 次の候補

急ぐものはない。`GameWorld` に残る長いメソッドは `update_player_frame`（140行）、`_respawn_stage_entities`（117行）、`_update_camera`（108行）、`_check_player_collisions`（104行）。`main.py` は `update`（127行）と `_draw_guide_lines`（85行）。`GameWindow` は約2,500行あるので、次に大きく分けるなら描画をパスごとのファイルに出す。

## 3. 挙動が変わっていないことの確認

AGENTS.md の4つのチェックに加えて、変更の前後を比べる。

- **チェックは並行して実行する**。テストは `hatch test -- -n 4` で約45秒（並列なしは約160秒）。193件すべて通る。
- **ルール（`world.py`）**: 種を決めた模擬プレイで、`GameWorld` の全属性が前後で一致すること。1では、変更前の `src` を `git archive` で別のフォルダーに出し、全6ステージ・2つの腕前で10秒ごとと `reset()` の前後の状態を比べた。

  **`simulate-player` の出力をそのまま比べてはいけない**。模擬プレイヤーは弾を `id()` で見分けるので（`simulation.py` の `find_threats`）、規則が同じでも、メモリの配置が変わるだけで結果がずれる。比べるときは、`dswarm.simulation.id` を、オブジェクトを保持して通し番号を返す関数に差し替える。
- **描画（`main.py`）**: 決めた時刻の画像が、前後で一致すること。`GameWindow` は種を渡さずに `GameWorld` を作るので、比べるスクリプトの側で種を固定する。実機のゲームパッドは並列で開くと失敗するので、`InputManager._attach_initial_device` を無効にする。バリアは、各ボス戦の、バリアの角が欠けた場面でも比べる。

`hatch check code` の14件の指摘は、すべて未追跡の `previews/` のスクリプト2本のもの。追跡しているファイルには指摘がなく、`hatch check fmt` の指摘もない。

## 4. 見つけたバグの候補

### 未修正

- `GameWorld._loop_boss_corridor`（宇宙と小惑星帯のボス戦で手前へ戻る処理）は、敵の `last_position` をずらさない。戻った1フレームだけ、測った速度（`Enemy.velocity`）が約7,500 m/s になる（採掘ボスのカニで確認）。ちょうどそのフレームで撃破すると、残骸の飛ぶ向きが変わる。速さは `WRECK_MAX_SPEED` で抑えられるので、ほとんど見えない。

### 修正済み

- 同じ処理で、`voxel_bursts`（補給役の敵が崩れる演出）がずれず、戻る瞬間に宇宙で約227 m、小惑星帯で約374 m 前方へ飛んで消えていた。再現したうえで直し、テストを足した。
- `test_moon_stage_mini_tanks_patrol_near_plants_and_jolt_ship_harmlessly` が約11%の地形で失敗していた。原因はゲームではなくテストで、失敗するのは後半のロックオンの部分。ロックオンの範囲はカメラから円を通る円錐なのに、レティクルを戦車に向けていたため、戦車が横に離れた地形では円から外れた。円を戦車に合わせるように直し、種1,000個ですべて通ることを確かめた。

## 5. 進め方の約束

- やり取りは日本語。項目ごとにコミットし、この資料の「状態」も更新する。
- ファイルを増やしたり動かしたりしたら、AGENTS.md の Repository Layout も更新する。
