# D-SWARM

[English](https://github.com/tos-kamiya/d-swarm/blob/main/README.md) | 日本語

ゲームパッドまたはキーボードで遊ぶ3Dレールシューティングゲームです。火星の近くにいる空母から発進し、5機の僚機を率いて全6ステージを戦います。舞台は深宇宙から月の上空、敵の艦隊を経て、惑星の地上、そして地下の拠点へと移ります。レーザーで敵をなぎ払い、最大6つの敵をロックオンし、ボタンを離してミサイルを放ちます。

<p align="center">
  <a href="https://pypi.org/project/d-swarm/">
    <img alt="PyPI version" src="https://img.shields.io/pypi/v/d-swarm" />
  </a>
  <a href="https://pepy.tech/projects/d-swarm">
    <img alt="PyPI downloads" src="https://static.pepy.tech/personalized-badge/d-swarm?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads" />
  </a>
  <a href="https://github.com/tos-kamiya/d-swarm/blob/main/pyproject.toml">
    <img alt="Python 3.10-3.15" src="https://img.shields.io/badge/Python-3.10--3.15-3776AB?logo=python&logoColor=white" />
  </a>
</p>

![オープニングの空母。背後にフォボスと火星](https://raw.githubusercontent.com/tos-kamiya/d-swarm/main/docs/screenshots/opening.png)

| 艦隊 | 惑星 | 敵拠点 |
| --- | --- | --- |
| ![2隻の大型艦の間で迎え撃つ敵機と砲台](https://raw.githubusercontent.com/tos-kamiya/d-swarm/main/docs/screenshots/fleet.png) | ![夜明けのエネルギー塔](https://raw.githubusercontent.com/tos-kamiya/d-swarm/main/docs/screenshots/planet.png) | ![第1の部屋の塔の間にいるボス](https://raw.githubusercontent.com/tos-kamiya/d-swarm/main/docs/screenshots/stronghold.png) |

新しい版での変更点は[リリースノート](https://github.com/tos-kamiya/d-swarm/blob/main/release-notes.md)（英語）をご覧ください。

## 動作環境

- **OS**: Linux。動作を確認しているのは Linux だけです。
- **グラフィックス**: OpenGL 3.3 以降に対応した GPU とドライバー
- **Python**: 3.10 以降
- **操作機器**: スティックが2本あるゲームパッド、またはキーボード

BGM はなく、母艦からの発艦や帰還の場面にも効果音が付きます。
宇宙では自機の音と計器の通知音が聞こえます。大気中や敵拠点の内部では、敵への着弾音や爆発音も聞こえます。

## インストール

[pipx](https://pipx.pypa.io/) でインストールします。

```console
pipx install d-swarm
```

次のコマンドで起動します。

```console
d-swarm
```

更新と削除は次のとおりです。

```console
pipx upgrade d-swarm
pipx uninstall d-swarm
```

## 遊び方

空母からの発進で始まり、全6ステージを順に進みます。最後にエンディングと結果が表示されます。エンディングを見られるのは、最初のステージから通して遊んだときだけです。

オープニングとエンディングは、攻撃ボタンでスキップできます。エンディングでは、始まってから1秒間はボタンを受け付けません。最後の戦闘からボタンを押し続けていても、スキップされません。結果は必ず表示されます。

ステージを指定して、HP 満タン、僚機がそろった状態で始めることもできます。

```console
d-swarm --stage moon
```

| 名前 | ステージ |
| --- | --- |
| `space` | 1: Borderline（広い円形の編隊で飛び、敵のビーコンと戦う） |
| `asteroid` | 2: Asteroids（隕石が行き交う小惑星帯） |
| `moon` | 3: Moon（月面都市の廃墟へ上空から降下し、クレーターの壁に隠れ、遠くのレーザー塔の攻撃を防ぐ） |
| `fleet` | 4: Fleet（回転する戦艦の艦隊） |
| `planet` | 5: Dawn（機体が揺れる大気圏突入、空と地上の敵、重力で曲がる砲弾） |
| `stronghold` | 6: Stronghold（地下の3つの部屋。柱は障害物にも盾にもなる） |

ゲームパッドの操作はデスクトップに認識されないことがあるため、ゲーム中はスクリーンセーバーと画面の自動消灯を抑止します。通常どおり働かせるには `--allow-screensaver` を付けます。

効果音の音量は、ゲーム中に設定画面で変えられ、次回の起動時にも引き継がれます。その回だけ別の音量で遊ぶには、`--volume` に `0` から `100` までの値を指定します。

すべてのオプションは `d-swarm --help` で確認できます。

## 操作方法

- **移動（画面の上下左右）**: 左スティック / `W` `A` `S` `D`
- **斜めに狙う**: 右スティック / 矢印キー / `IJKL`（スティックを倒すと、攻撃しなくても敵をロックオンします。離すと照準は3秒かけて戻り、その間も射程内のロックオンは保たれます）
- **攻撃**: `A` / 右トリガー / `Space` / `Z` / `Enter`（押している間は、照準に入った敵へのレーザーの自動発射と、ミサイルのロックオン。いずれかのボタンを離すと、ほかの攻撃ボタンを押したままでも、ロックオンした敵へ追尾ミサイルを発射）
- **次のステージ / 再挑戦**: ステージのクリア後または失敗後に攻撃ボタン
- **視点の切り替え**: `LB` / `V`（遠い視点は周囲がよく見え、近い視点はロックオンの範囲が広い）
- **ポーズ / 再開**: `Start` / `P`（ウィンドウのフォーカスが外れたときと、コントローラーの接続が切れたときは、自動でポーズします）
- **ポーズ中のメニュー**: スティック、十字ボタン、移動キー、矢印キーのいずれかで選び、攻撃ボタンで決定（`RESUME` でゲームに戻り、`SETTINGS` で設定画面へ。設定画面では左右で音量を変え、`BACK` でポーズ画面に戻る）
- **設定画面を直接開く**: `O`
- **表示などの切り替え**: `1`（距離による霧）/ `2`（自機の真下の印）/ `3`（輪郭の強調）/ `Y`（上下操作の反転）
- **消音**: `M`
- **終了**: `Esc`

### キーボードでの狙い方

左手の `WASD` で移動し、左手の親指で `Space` を押し続けてロックオンし、右手の矢印キーまたは `IJKL` で狙います。狙いキーだけでは照準が動くだけです。ミサイルは、**狙いキーを押したまま `Space` を離して**発射します。先に狙いキーを離すと、照準がすぐに戻り始め、ロックオンが外れることがあります。

斜めに移動しながら斜めに狙って攻撃するには、5つのキーを同時に押す必要があります。キーボードによっては、この組み合わせで一部のキーが認識されないことがあります。

## ルール

- 自機の HP は100です。地形や構造物にぶつかると3、敵の攻撃を受けると12減ります。
- ステージのクリア時に HP が40以上減っていると、僚機1機を使って自機を完全に修理します。
- 敵のおよそ20機に1機は補給物資を運んでいて、白い破線の輪で囲まれています。撃ち落とすと、すぐに HP が5または10回復します。
- ミサイルは最大20発で、残りは HP バーの下の目盛りに表示されます。1秒ごとに1発補充されます。ロックオンできる敵は最大6つで、残りのミサイルの数を超えることはありません。レーザーは無制限です。
- 最後のステージ以外に1機ずつ現れる、単独で回る青い輪を撃って倒すと、青い立方体に砕けてミサイルが強化されます。1回ごとにロックオンできる数が2つ、ミサイルが1発増え、3回まで強化できます。体当たりでは強化されません。撃墜されると、強化はすべて失われます。
- HP と僚機は次のステージに引き継がれます。残っている僚機の数は、HP バーの左の明るい灰色の丸で表示されます。失った分は線だけの丸になります。HP が0になると、僚機が1機編隊を離れ、自機は2秒後に HP 満タンで復帰し、ミサイルも10発補充されます。復帰後3秒間は無敵です。僚機が残っていないときに撃墜されたら、攻撃ボタンで再挑戦できます。HP、僚機、得点はそのステージの開始時に戻ります。

機体、敵、ボスの画像は[キャラクター一覧](https://github.com/tos-kamiya/d-swarm/blob/main/docs/characters_ja-JP.md)をご覧ください。

## Linux でのジョイスティックについて

Linux の evdev デバイス（`/dev/input/event*`）から入力を読み取ります。コントローラーが反応しない場合は、デバイスの権限を確認してください。たとえば、ユーザーを `input` グループに追加するか、udev で `uaccess` が付与されるようにします。

## 開発

プロジェクトの管理には [Hatch](https://hatch.pypa.io/) を使っています。ゲーム本体が依存するのは、描画、ウィンドウ、コントローラー入力を担う [pyglet](https://pyglet.org/)（`>=2.1.0`）と、スクリーンセーバーを抑止する [wakepy](https://wakepy.readthedocs.io/) だけです。Hatch の環境には、ツール用の pillow も入ります。

ゲームの設計と構成は[仕様書](https://github.com/tos-kamiya/d-swarm/blob/main/docs/specification.md)をご覧ください。

リポジトリを取得した場所で、次のように実行します。オプションは末尾に付けます。

```console
hatch run play
hatch run moon-stage           # ほかに space-stage、asteroid-stage、fleet-stage、planet-stage、stronghold-stage
hatch run play --debug         # ゲームの状態、表示設定、フレームレートを表示
hatch run opening              # オープニングだけを再生
hatch run ending --wingmen 3   # エンディングだけを再生（残った僚機の数は0〜5）
hatch run joystick-check       # 接続中のコントローラーとジョイスティックを確認
```

難易度の調整用に、4段階の腕前のプレイヤーをウィンドウなしでシミュレーションできます。

```console
hatch run simulate-player                                  # ステージごとの被ダメージと、その原因の内訳
hatch run simulate-player stage --stage planet --runs 10
hatch run simulate-player campaign --skill average         # 全ステージ（HP と僚機を引き継ぐ）
```

テスト、リント、書式の確認、型チェックは次のとおりです。

```console
hatch test
hatch check code
hatch check fmt
hatch run types:check
```

## ライセンス

D-SWARM は [MIT](https://spdx.org/licenses/MIT.html) ライセンスで配布しています。

## 謝辞

このゲームの開発に力を貸してくれた Claude、Gemini、GPT に感謝します。特に3Dモデルでは Claude に、音響では GPT に、視覚効果/音響効果では Gemini に大きく助けられました。
