# 26.3-pre-1 performance notes

検証対象は Minecraft Java Edition `26.3-pre-1`、pack format `119.0`、
`LFM2.5-1.2B-JP-202606-Q4_0.gguf` です。数値はこのリポジトリのローカル
検証サーバーで 2026-09-04 に測定しました。

## JAR解析から採用した経路

`server-26.3-pre-1.jar` の `ComputeCommand`、`StorageValue`、`Sum`、
`Product`、`Length`、`MacroFunction`、`CommandStorage` を bytecode まで確認しました。

- `compute` は1回の `LootContext` を作り、provider tree をJava内で評価する。
- `sum` / `product` / `length` はJavaループで処理される。256項の計算を
  256本のmcfunctionコマンドへ展開するより、provider treeへ寄せる方がよい。
- storage providerの各leafは毎回 `CommandStorage.get` とNBT path解決を行う。
  同じscaleを32回参照しても共通部分式としては再利用されない。
- `MacroFunction` は直近8展開のLRU cacheを持つ。数百～数千行同じphaseが続く
  行列演算の直接dispatchには適している。

この結果、Minecraftのコマンドを「計算機」として大量実行するのではなく、
コマンドはJava provider評価を起動する境界に限定しています。

## 採用した最適化

### 量子化dotのscale共通化

Q4_0は32要素ブロックのscaleを和の外へ、Q6_Kは全体scaleと16lane scaleを
それぞれ内積部分の外へ出しました。同じstorage leafの再評価を減らします。

256幅providerのstorage leaf数は次の通りです。

| kernel | 変更前 | 変更後 | 削減 |
| --- | ---: | ---: | ---: |
| Q4_0 | 769 | 521 | 32.2% |
| Q6_K | 1281 | 786 | 38.6% |

### 中間scalar NBTの除去

ベクトル出力は、`scalar set compute` と `append from scalar` の2コマンドを、
26.3の `data modify ... append compute` 1コマンドへ置換しました。RMSNorm、
ShortConv、residual、SwiGLU、RoPEで中間NBTの書き戻しと再読込を避けます。

### 量子化行の単一provider化

従来は入力256要素ごとに重みcompoundをstorageへコピーし、`compute`して、
結果を`row_acc`へ書き戻していました。現在はstructure内で量子化blockを行単位に
まとめ、1行分を1つのprovider treeとして評価します。Q4_0の8192幅なら、1行あたり
32回あった`weight`コピー・block削除・`compute`を、それぞれ1回に削減します。

モデル全体では、1トークンあたりの量子化`compute`起動回数が4,571,136回から
473,088回へ減ります。量子化形式や重み値は変更していません。runtime structureの
schemaは2とし、`rows[].blocks[]`レイアウトをmanifestにも記録します。

### Q4_0 quantの事前展開

Q4_0のpacked nibbleは生成時に-8～7のsigned ByteArrayへ展開します。推論時の各要素から
`floor_div`、`floor_mod`、`sub`を除去し、byte値を直接`from_int`へ渡します。
256幅providerのstorage leaf数は521のままですが、shortconv用2048幅providerは
3,075,439 bytesから1,538,175 bytesへ、FFN down用8192幅providerは約半分の
6,194,447 bytesになりました。

圧縮済みruntime structureは721,018,045 bytesから816,827,134 bytesへ増え、
生成済みdatapack全体は902,482,497 bytesです。互換性のない重み表現なのでmanifest
schemaを3とし、`runtime_q4_0_encoding: signed_byte_array`を記録します。

### 重みリストによるchunk境界判定

各行の処理後に重みを`matrix.rows[-1]`からpopしているため、別の`chunk_row`を毎行
incrementする必要はありません。リスト末尾が存在しなくなった時点をchunk境界として
次のstructureへ移るようにし、1トークン473,088行ぶんのinteger provider評価とNBT更新を
削除しました。42行/tickのまま、3000 tickの同じLayer 3 FFN up row 6269到達で
35.45から29.41ms/tickへ短縮しました。続く7000 tickは30.13ms/tick、3000 tickは
31.80ms/tickで、全16層とLM headを通過して次トークン開始まで確認しています。

### phase別の行batch

入力幅2048のQ4_0行は73行/tick、入力幅8192のFFN downとonline argmax付きLM headは
42行/tickに分けました。phase classifierが`batch_steps`を選び、macroから対応する
batch functionを呼ぶため、tick functionへ同じコマンドを数十本直書きせずに済みます。

完全リセットしたBOS推論を73/42設定で最後まで通した10,200 tickの4区間は、45.23、
49.09、50.24、57.77ms/tickでした。実時間を合算した全体平均は49.31ms/tickです。
最後の区間はLM head単体の負荷が高い一方、全体では目標の平均50ms/tick未満です。
出力は固定42行版と同じtoken 3400「え」、logit 7.521915fに一致しました。

固定42行版は完全リセットから13,000 tickでLM head row 9723、さらに3,000 tickで完了し、
各区間32.07、30.35ms/tickでした。通常20 TPSで比較すると、最初の1 tokenに必要な
tick数は約16,000から10,200へ36%減ります。`tick sprint`中はCPU計算律速なので、
実時間そのものはほぼ同じです。

### phaseと重みchunkの直接dispatch

行ごとに全phaseを順番に `execute if data storage` で探索していた処理を、
`function .../$(phase)` のmacro dispatchへ変更しました。重みchunkも最大256分岐の
線形探索を `function .../load/$(chunk)` へ変更しています。

macro呼出しには必ず `with storage lfm:job` を渡します。これがないと追加の行バッチが
実行されず、見かけ上だけtickが軽くなるため、テストで呼出し本数も検査しています。

### 大規模lookup tableの遅延ロード

65,536語彙のtokenizer、Minecraft入力用文字表、RoPE表を `/reload` のload tagから
外しました。入力開始、最初のRoPE選択、最初のtoken復号時にだけmarker structureから
storageへ読み、`loaded:1b` で再読込を防ぎます。通常のreloadではこの大量NBTコピーを
行いません。

初回利用時の一括コピー自体はまだ重いため、将来は表を小さなstructureへ分割して
必要chunkだけ読む余地があります。

### ボスバー更新の分離

進捗ボスバーは推論のtick functionから外し、scheduled functionで10tickごとに更新
します。通常速度では0.5秒間隔の表示を保ちつつ、約30本のscoreboard、storage、
bossbarコマンドを毎推論tickから除外しました。行列providerが支配的な3000 tick計測
では差は測定ノイズ内でしたが、表示内容と推論の到達点が変わらないことを確認しています。

### 生成器の一重化

`compile-model` は全148 tensor、Layer 0～15、tied LM head、tokenizer、RoPEを
ストリーム生成します。実行に使わない汎用 `weights/` 複製は作らず、実行用structure
だけを保持します。行単位レイアウトの生成物は2,291 structureで、固定function/structure
参照切れは0です。

## 実測

同じサーバーでゲームをfreezeし、BOSから `/tick sprint` を実行しました。

| 版 | 行/tick | 区間 | 平均ms/tick | 到達点 |
| --- | ---: | ---: | ---: | --- |
| 旧版 | 32 | 1,000 tick | 36.42 | Layer 1 ShortConv row 703 |
| provider・dispatch最適化 | 32 | 1,000 tick | 23.72 | Layer 1 ShortConv row 735 |
| scoreboard counter試作 | 32 | 1,000 tick | 25.57 | Layer 1 ShortConv row 735 |
| 最終設定 | 42 | 3,000 tick | 27.77 | Layer 3 FFN |
| 行単位provider | 42 | 3,000 tick | 31.12 | Layer 3 FFN up row 6311 |
| 行単位provider | 42 | 5,000 tick | 33.08 | Layer 10 Attention |
| 行単位provider | 42 | 5,000 tick | 30.90 | 1トークン完走、次トークンLayer 0 |
| Q4事前展開 | 42 | 3,000 tick | 18.20 | Layer 3 FFN up row 6269 |
| Q4事前展開 | 42 | 10,000 tick | 19.41 | 1トークン完走、次トークンLayer 0 |
| chunk境界最適化 | 42 | 13,000 tick | 32.07 | LM head row 9723 |
| phase別batch | 73/42 | 10,200 tick | 49.31 | 1トークン完走、token 3400「え」 |

32行同士では、仕事量をほぼ維持しながらtick負荷を約35%削減しました。この時点では
長めの区間で30ms/tickを下回る42行/tickを使っていました。量子化kernel testは
Q4_0、Q2_K、Q3_K、Q6_Kの全4種でMinecraft実値と生成時期待値が一致しました。

行単位provider版は1行の仕事量が大幅に増えたため、ms/tickだけでは旧版との速度を
比較できません。42行/tickのままBOSから13,000 tick以内で1トークンを完走し、
キャッシュへの出力token追加と次token開始まで確認しました。その後、目標を平均
50ms/tickへ変更したため、軽量Q4_0 phaseだけ73へ引き上げています。

Q4事前展開版は同じ42行/tick・同じLayer 3区間で31.12から18.20ms/tickへ41.5%短縮
しました。Q4_0単体kernelは事前展開前と同じ30.796875fに一致します。途中の試験で
最終argmaxが複数値になった原因は、`api/reset`がgeneration/prefill制御状態を消して
いなかったことでした。これらもreset対象へ追加した完全リセット後は、固定42版と
73/42版の両方がtoken 3400、logit 7.521915fで一致しています。

## 棄却した案

Attentionの64要素headを要素ごとにコピーせず、head単位のNBTリストとして
HeadNorm、RoPE、KV cache間を渡す方式を試しました。しかし42行/tickの3000 tickが
30.71ms/tick、続く3000 tickが37.75ms/tickとなり、後者はLayer 7 FFN up row 1959
までしか進みませんでした。大きなリストcompoundのコピーが64個のscalarコピーより
重いため棄却しました。

softmaxのexpを最初の和計算時にNBTリストへ保存し、weighted sumで再利用する方式も
試しました。同じPC負荷中の隣接A/Bでは、再利用ありが36.61ms/tick、再計算する基準版が
35.45ms/tickで、どちらも3000 tick後にLayer 3 FFN up row 6269へ到達しました。
powの再計算削減よりリストへのappendとindexed readが重く、改善がないため棄却しました。
このA/B時は外部CPU負荷により過去の絶対値より遅かったため、絶対値ではなく同じ到達点の
隣接比較だけを採否に使っています。

入力幅2048のQ4_0行を86行/tickまで増やす案は、3000 tickでLayer 7まで進む一方、
72.46ms/tickとなったため棄却しました。65行版の純粋なShortConv区間も48.24ms/tickで、
phaseや同時CPU負荷による揺れが大きいことが分かりました。最終的にはBOSから出力までの
全区間平均で選び、73/42の段階別batchを採用しています。

structure内markerのUUIDを固定し、selectorの代わりにUUIDで直接参照する案も確認しました。
コマンドからUUID指定したmarkerは直接`data get`と`kill`ができますが、`place template`は
structure NBTに保存したUUIDを新しいランダムUUIDへ置換します。実際の重みstructureを
配置して固定UUIDでは見つからないことを確認したため、この経路は利用できません。

gate行とup行を同じtickで交互に評価し、その場でSwiGLUへ流すFFN融合も試作しました。
中間の8192要素配列2本と別SwiGLU走査は消えますが、42融合行/tickでは3000 tickが
47.86ms/tick、26融合行/tickでも30.54ms/tickでした。後者はLayer 4 FFN row 4277まで
進んだものの、非融合版の等価計算量あたり実時間より約40%遅いため棄却しました。
大きなproviderをgate/upで1行ごとに切り替えることと、2つの重みchunkの同時保持が、
連続して同じproviderを評価するホットループより不利だと推定しています。

`row`、`chunk_row`、`chunk` をscoreboardだけで進め、tick末にNBTへ同期する試作は、
同じ到達点で23.72から25.57ms/tickへ7.8%悪化しました。単純なstorage int providerは
十分軽く、scoreboardコマンドと同期の追加コストが上回ったため採用していません。

重みcarrierをmarkerからblock entityへ変える案も未採用です。現在のentity/NBT操作は
1演算ごとではなく2,048 quant blockのchunk境界だけで発生します。block配置・更新・
chunk dirty化が本当に軽いという実測がないため、置換はJFR比較後に判断します。

## 次の候補

- tokenizer、入力文字表、RoPEをchunk化し、初回の巨大NBTコピーもなくす。
- marker structureとblock entity structureのロードを同じpayloadでJFR比較する。
- Q2_K / Q3_Kでもscale参照をまとめられるprovider treeを作り、数値一致と深さを測る。
- LM headとFFN downをさらに分け、全体平均を維持したまま重いphaseの瞬間負荷を均す。
