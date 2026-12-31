# キャラクター一覧

[English](characters.md) | 日本語

自機・僚機、敵、ボス、艦隊の船の外観と内部名、登場ステージの一覧。行動や HP は [`specification.md`](specification.md) の4章と5章、見た目の説明は2.6と2.7を参照。

- **内部名**: コードで種類を見分ける値。項目ごとに、どの属性の値かを書いた。
- **モデル**: `src/dswarm/assets/` の `.model` ファイルの名前。内部名と違うものがある。
- **画像**: ゲームと同じ描画で、フォグなしで1体ずつ撮ったもの。敵を囲む細い線は、ゲーム中にも出るガイド線。大きさの比率は揃えていない。
- **ステージの順番**: 宇宙 → 小惑星帯 → 月 → 艦隊 → 惑星降下 → 敵拠点（コードでは `space`、`asteroid`、`moon`、`fleet`、`planet`、`stronghold`）。

## 自機と僚機

内部名は `GameWorld` の属性。

| 外観 | 内部名 | 名称 | 登場ステージ | モデル |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/player.png" width="200" alt="自機"> | `player` | 自機 | 全ステージ | `player` |
| <img src="characters/wingman.png" width="200" alt="僚機"> | `wingmen` | 僚機 | 全ステージ | `wingman` |

撃墜時は自機と同じ形状の `player_wreck` を使い、コクピットを含む機首を一体のまま残す。

### 味方の空母（オープニング）

| 外観 | モデル | 特徴 |
| :-: | :-- | :-- |
| <img src="characters/hex_carrier.png" width="200" alt="六角柱型空母"> | `hex_carrier` | 乏しい資源で急造した空母。六角形のドラムの1面おきに、前へ張り出す3枚の甲板がある。残り3面は骨組みのままで、タンクやコンテナを外付けする。甲板の表に番号入りの箱型昇降台と、翼を挟んで走る固定具を備えたカタパルト、裏に帰還用滑走路と格納庫ハッチがある。 |

## 雑魚敵

内部名は `Enemy.kind`。`tank` と `springer` は、専用の状態を持つ派生クラス `MoonTank` と `SpringTrap`。

| 外観 | 内部名 | 名称 | 登場ステージ | モデル |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/fighter.png" width="200" alt="通常編隊機（左右から来る）"> | `flank` | 通常編隊機（左右から来る） | 全ステージ | `fighter` |
| <img src="characters/fighter.png" width="200" alt="通常編隊機（上下から来る）"> | `swoop` | 通常編隊機（上下から来る） | 宇宙・小惑星帯・月・艦隊・惑星降下 | `fighter` |
| <img src="characters/chain.png" width="200" alt="一列に連なる小型機"> | `chain` | 一列に連なる小型機 | 宇宙・小惑星帯・艦隊 | `chain` |
| <img src="characters/charger.png" width="200" alt="突進する敵"> | `charger` | 突進する敵 | 宇宙・小惑星帯・艦隊 | `charger` |
| <img src="characters/spiral.png" width="200" alt="螺旋状に回る輪"> | `spiral` | 螺旋状に回る輪。撃って倒すとミサイルが強化される | 宇宙・小惑星帯・月・艦隊・惑星 | `spiral` |
| <img src="characters/crab.png" width="200" alt="カニ"> | `crab` | カニ | 小惑星帯・艦隊 | `crab` |
| <img src="characters/tank.png" width="200" alt="月の多脚戦車"> | `tank` | 月の多脚戦車 | 月 | `tank` |
| <img src="characters/infantry.png" width="200" alt="屋上の歩兵ロボット"> | `infantry` | 屋上の歩兵ロボット | 月 | `infantry` |
| <img src="characters/springer.png" width="200" alt="蛇腹ガス袋"> | `springer` | 蛇腹ガス袋（上を通ると跳ねる罠） | 月 | `springer` |
| <img src="characters/hatch_drone.png" width="200" alt="小型機"> | `hatch_drone` | 小型機 | 艦隊 | `hatch_drone` |
| <img src="characters/repair_bot.png" width="200" alt="補修ロボット（非武装）"> | `repair_bot` | 補修ロボット（非武装） | 艦隊 | `repair_bot` |
| <img src="characters/bomber.png" width="200" alt="爆撃機"> | `bomber` | 爆撃機 | 惑星降下 | `bomber` |
| <img src="characters/howitzer.png" width="200" alt="自走砲"> | `howitzer` | 自走砲 | 惑星降下 | `howitzer` |
| <img src="characters/hatch_drone.png" width="200" alt="柱の裏で待ち伏せたり、柱の陰から撃ったりする小型機"> | `sentry` | 柱の裏で待ち伏せたり、柱の陰から撃ったりする小型機 | 敵拠点 | `hatch_drone` |

コードには `choke` と `ambush`（どちらも `fighter` を使う）も残っているが、今はどのステージにも出ない。

## 砲台・ビーコン

`Enemy` とは別のデータクラスで、種類を表す `kind` はない。内部名の欄には、クラス名と見分ける属性を書いた。

| 外観 | 内部名 | 名称 | 登場ステージ | モデル |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/turret.png" width="200" alt="砲台（単装）"> | `StationTurret` | 砲台（単装） | 艦隊・惑星降下・敵拠点 | `turret` |
| <img src="characters/small_turret.png" width="200" alt="小型砲台（割れた船の断面）"> | `StationTurret`<br>`is_cut_turret` | 小型砲台（割れた船の断面） | 艦隊 | `small_turret` |
| <img src="characters/crossfire_turret.png" width="200" alt="通路を掃射する強砲台（4分割する船、赤みを帯びる）"> | `StationTurret`<br>`is_crossfire` | 通路を掃射する強砲台（4分割する船、赤みを帯びる） | 艦隊 | `heavy_turret` |
| <img src="characters/heavy_turret.png" width="200" alt="重砲台（3連装）"> | `StationTurret`<br>`is_heavy` | 重砲台（3連装） | 艦隊 | `heavy_turret` |
| <img src="characters/beacon.png" width="200" alt="ビーコン（ボスが射出したものはオレンジ色を帯びる）"> | `Beacon` | ビーコン（ボスが射出したものはオレンジ色を帯びる） | 宇宙 | `beacon` |

## ボス

内部名は `DomeBoss.kind`。敵拠点の3体はどれも `dome` で、`layer_index` で見分ける。

| 外観 | 内部名 | 名称 | 登場ステージ | モデル |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/boss.png" width="200" alt="BEACON CARRIER"> | `beacon_carrier` | `BEACON CARRIER` | 宇宙 | `boss` |
| <img src="characters/asteroid_mining.png" width="200" alt="MINING ASTEROID"> | `asteroid_mining` | `MINING ASTEROID` | 小惑星帯 | `mining_robot`、`mass_driver`（小惑星はコードで生成） |
| <img src="characters/moon_tower.png" width="200" alt="LASER TOWER"> | `moon_tower` | `LASER TOWER` | 月 | `moon_tower` と下の部位 |
| <img src="characters/leech.png" width="200" alt="HULL LEECH"> | `hull_parasite` | `HULL LEECH` | 艦隊 | `leech` |
| <img src="characters/siege_fortress.png" width="200" alt="SIEGE MORTAR"> | `siege_mortar` | `SIEGE MORTAR` | 惑星降下 | `siege_fortress`、`siege_core`、`siege_shutters` と下の部位 |
| <img src="characters/warden.png" width="200" alt="WARDEN SENTINEL（第1層）"> | `dome`<br>`layer_index` = 0 | `WARDEN SENTINEL`（第1層） | 敵拠点 | `warden` |
| <img src="characters/crusher.png" width="200" alt="CRIMSON CRUSHER（第2層）"> | `dome`<br>`layer_index` = 1 | `CRIMSON CRUSHER`（第2層） | 敵拠点 | `crusher` |
| <img src="characters/overmind.png" width="200" alt="OVERMIND CORE（第3層）"> | `dome`<br>`layer_index` = 2 | `OVERMIND CORE`（第3層） | 敵拠点 | `overmind` |

## ボスの部位

内部名は `BossPod.pod_kind`。要塞のコアだけは部位ではなく、`siege_mortar` の本体。

| 外観 | 内部名 | 名称 | 登場ステージ | モデル |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/generator.png" width="200" alt="バリア発生装置"> | `barrier_gen` | バリア発生装置 | 宇宙・小惑星帯・月 | `generator` |
| <img src="characters/mining_robot.png" width="200" alt="採掘ロボット"> | `mining_robot` | 採掘ロボット | 小惑星帯 | `mining_robot` |
| <img src="characters/mass_driver.png" width="200" alt="マスドライバー"> | `mass_driver` | マスドライバー | 小惑星帯 | `mass_driver` |
| <img src="characters/tower_panel.png" width="200" alt="外装パネル"> | `tower_panel` | 外装パネル | 月 | `tower_panel` |
| <img src="characters/tower_pillar.png" width="200" alt="支柱"> | `tower_pillar` | 支柱 | 月 | `tower_pillar` |
| <img src="characters/laser_cannon.png" width="200" alt="レーザー砲"> | `laser_cannon` | レーザー砲 | 月 | `laser_cannon` |
| <img src="characters/siege_mortar.png" width="200" alt="迫撃砲"> | `mortar` | 迫撃砲 | 惑星降下 | `siege_mortar` |
| <img src="characters/siege_reserve.png" width="200" alt="予備の迫撃砲（昇降機に載る）"> | `reserve_mortar` | 予備の迫撃砲（昇降機に載る） | 惑星降下 | `siege_reserve` |
| <img src="characters/siege_core.png" width="200" alt="要塞のコア（装甲が沈むと現れる）"> | （本体） | 要塞のコア（装甲が沈むと現れる） | 惑星降下 | `siege_core` |
| <img src="characters/boss_pod.png" width="200" alt="ポッド"> | `pod` | ポッド | 敵拠点 | `boss_pod` |

## 艦隊の船

船そのものは倒せない。内部名は `StationCylinder.ship_type`。4分割する船は `is_splittable` で見分ける。

| 外観 | 内部名 | 名称 | 登場ステージ | モデル |
| :-: | :-- | :-- | :-- | :-- |
| <img src="characters/gunship.png" width="200" alt="砲艦"> | `gunship` | 砲艦 | 艦隊 | `gunship` |
| <img src="characters/repair_ship.png" width="200" alt="補修船"> | `repair_ship` | 補修船 | 艦隊 | `repair_ship` |
| <img src="characters/mining_ship.png" width="200" alt="採掘母船"> | `mining_ship` | 採掘母船 | 艦隊 | `mining_ship` |
| <img src="characters/carrier.png" width="200" alt="航空母艦"> | `carrier` | 航空母艦 | 艦隊 | `carrier` |
| <img src="characters/ironclad.png" width="200" alt="重装艦"> | `ironclad` | 重装艦 | 艦隊 | `ironclad` |
| <img src="characters/split_ship.png" width="200" alt="4分割する船"> | `is_splittable` | 4分割する船 | 艦隊 | `split_wedge` |

## 画像の撮り直し

モデルを変えたら、次のコマンドで全部の画像を撮り直す。

```bash
env -u WAYLAND_DISPLAY xvfb-run -a -s "-screen 0 1280x720x24" hatch run capture catalog docs/characters
```

種類を足したら、`tools/capture.py` の `CATALOG_MODELS` と、この表と[英語版](characters.md)の表にも足す。
