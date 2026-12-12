# llama.mcfunction

Minecraft Java Edition 26.3 正式版のコンテキスト値プロバイダーを使い、
`LFM2.5-1.2B-JP-202606-Q4_0.gguf` をデータパック内で推論する実験です。
量子化行列と埋め込みは structure 内の marker から読み込み、
推論を進めながら storage にキャッシュします。

## 26.3 正式版での導入

対象はデータパック形式 `121.0`、structure の `DataVersion` は `5023` です。
モデルの manifest は schema 4 です。旧版からの移行時は、重みと関数を含む
パック一式を差し替えてください。同じモデルの schema 3 で保存した行列演算は
再開時に処理中のチャンクを読み直し、計算済みの行を飛ばします。

1. 検証用ワールドの `datapacks/` に、ZIP または生成したフォルダーのどちらか一方を置きます。
2. 専用ディメンション `lfm:runtime` を読み込むため、ワールドを開き直します。
3. OP 権限で `/datapack list enabled` と `/function lfm:api/status` を実行します。
   新規ワールドでは `state:"idle"` が起動完了の目安です。
4. `/function lfm:api/open_chat` で入力画面を開きます。

演算だけを確認する場合は、推論を始める前に `/function lfm:test/run_all` を実行し、
`/data get storage lfm:scratch tests` で4種類の `actual` と `expected` を比較します。
このテストは推論用の作業領域を書き換えるため、再開予定のジョブがある場合は避けてください。

## 配布用データパック

`v*`タグをpushするか、GitHub Actionsの`Build release datapack`を手動実行すると、
固定済みQ4_0モデルからデータパックを完全生成し、ZIPとSHA-256ファイルを
GitHub Releaseへ添付します。生成済みデータパック自体はGitで追跡しません。

## 現在できること

- GGUF の Q4_0 / Q2_K / Q3_K / Q6_K 重みを Minecraft 用 NBT へ変換
- LFM2.5 の全 16 層、short convolution、attention、FFN、RMSNorm を実行
- RoPE と複数トークンの KV cache を使った自己回帰推論
- 65,536 語彙の argmax とトークン文字列への復号
- 文章を公式チャット形式へ整形し、入力トークン列を生成
- 入力列の prefill 後、複数の応答トークンを自動生成
- 実行中ジョブの一時停止、再開、再起動後の recovery

推論は Minecraft サーバー上で行います。`chat-command` が使うローカルの
llama.cpp サーバーは入力の tokenization 専用で、応答生成には使いません。

## 推論の流れ

1. `llmcf compile-model` が GGUF の148テンソルから重みを分割し、関数と
   `context_float_provider`・`context_int_provider` の計算式を生成します。
   Q4_0 と Q6_K の行列はこの段階で符号付きバイトに展開します。
2. `lfm:api/chat` が文字列をトークン列に変換し、`lfm:prefill` に積みます。
   `lfm:tick` は `lfm:job` の処理段階と行番号を見て計算を進めます。
   ジョブはワールドで1つを共有します。
3. 未計算のトークンは埋め込みから全16層（ShortConv 10層、Attention 6層）を通ります。
   各層に SwiGLU FFN があり、行列とベクトルの積は1行につき1回の
   `data modify ... set compute default float` で求めます。
4. 入力が残っていれば、KV キャッシュと畳み込みの状態を引き継いで次の入力へ進みます。
   入力を処理し終えると、LM head が埋め込みと共通の重みで65,536語彙を走査し、
   最大スコアのトークンを復号します。EOS か生成上限に達するまで出力を次の入力にします。

## テスト

```powershell
$env:PYTHONPATH='src'
python -m unittest discover -s tests -q
```

## データパックの構築

```powershell
$env:PYTHONPATH='src'
python -m llmcf.cli compile-model `
  'models\LFM2.5-1.2B-JP-202606-Q4_0.gguf' `
  'dist\LFM2.5-1.2B-JP-202606-Q4_0-datapack' `
  --lock 'model.lock.json'
```

`model.lock.json` の SHA-256 と一致しないモデルは拒否します。

## Minecraft 内だけで文字列を渡す

OP のプレイヤーが次を実行すると入力画面が開きます。「推論開始」を押すと、
入力のトークン化、推論、復号、応答表示までサーバーのデータパック内で進み、
外部の tokenizer は不要です。現在の画面では8トークンを生成します。

```text
/function lfm:api/open_chat
```

コマンドから直接開始する場合は次を実行します。

```text
/function lfm:api/chat {message:"こんにちは",max_tokens:8}
```

入力は可逆な文字単位トークンを優先し、該当トークンがない文字は GPT-2 の
UTF-8 基礎トークンへ分解します。現在の制限は入力 1～64 文字、出力 1～64
トークン、入力と出力の合計 256 トークン以内です。ASCII、かな、漢字、全角文字
など29,283文字を収録しています。引用符とバックスラッシュを含む入力は未対応です。

応答トークンは `[LFM] next token:` としてゲーム内チャットへ順次表示されます。
`open_chat` は表示用タグを自動付与します。コマンドから直接開始する場合は、
表示対象にするプレイヤーが一度だけ次を実行します。

```text
/tag @s add lfm.operator
```

入力の受付状態は次で確認できます。推論の完了は `lfm:api/status` で確認します。

```text
/function lfm:api/input_status
```

## llama.cpp tokenizerを使う互換入力

tokenizer endpoint が `127.0.0.1:8081` で動いている状態で次を実行します。

```powershell
$env:PYTHONPATH='src'
python -m llmcf.cli chat-command 'Hello' --max-tokens 8
```

出力された `function lfm:api/start_prompt {...}` を Minecraft の管理者コンソール
から実行します。`--system '...'` で system message も付けられます。

## 続きの会話ターン

前の応答が EOS まで生成された後、`--append` を指定します。

```powershell
$env:PYTHONPATH='src'
python -m llmcf.cli chat-command '続けて' --max-tokens 8 --append
```

出力される `function lfm:api/append_prompt {...}` は、既存の KV cache と
short convolution state を維持したまま次の user turn を追加します。

## Minecraft 側の操作

```text
function lfm:api/status
function lfm:api/prefill_status
function lfm:api/generation_status
function lfm:api/pause
function lfm:api/resume
function lfm:api/reset
```

実行中にサーバーを再起動するとジョブは `recovered` になります。
ワールド保存後に `function lfm:api/resume` を実行すると、保存済みの層・行・
キャッシュ位置から再開します。

## キャッシュと性能

`lfm:api/status` の `prefix_hits` は、今回のジョブで再利用したトークン数です。
BOS とチャット書式を含み、生成したトークンを次の入力にするときにも増えます。
各位置につき直近に登録した4通りの接頭辞を、モデルの SHA-256 と先頭からの
トークン ID 列で照合します。各項目にはその位置の K/V、ShortConv の状態、
最終層の出力を保存し、次トークンを決定済みならその結果も再利用します。

キャッシュはワールドで共有し、`lfm:api/reset` 後やワールドの再起動後にも使えます。
`lfm_prefix_*` に接頭辞、`lfm_w_*` に重みを保存します。重みは最大16チャンクずつ
別の namespace に分け、初回保存の負荷を抑えるため推論6,000 tickごとに
最大128チャンクを追加します。上限に達した後も未登録の重みを structure から
読んで計算を続けます。ワールド保存時にはキャッシュ分のディスク容量も使います。
モデルの SHA-256 が変わると旧ジョブをリセットし、対応する重みを読み直します。

入力幅2,048の Q4_0 行列と LM head は最大96行/tick、FFN down は最大42行/tick、
Attention の各ヘッドの準備と文脈計算は最大32ステップ/tickで処理します。
未計算のトークンには全層の計算時間がかかります。
無人の検証サーバーでは `/tick sprint` を区切って使い、各区間のあとに状態と保存を
確認してください。

26.3-pre-1 のサーバーJAR解析、採用した最適化、棄却したscoreboard方式、
実測値は [docs/performance.md](docs/performance.md) にまとめています。

テスト成功とデータパックの構造検査は、実サーバー上の生成成功とは別の証拠です。
最終確認では `lfm:job`、`lfm:cache`、`lfm:generation` をライブで検査します。
