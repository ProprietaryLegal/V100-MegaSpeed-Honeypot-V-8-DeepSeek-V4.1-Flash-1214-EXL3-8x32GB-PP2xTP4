# Changelog

## 2027-01-01 · A shorter front page

The front page says what the build is, how to run it and how fast it is. Everything else of it, in the same words, is in [docs/details.md](docs/details.md). `tools/make_pages.py` and `tools/make_model_pages.py` write their parts there. The server, its kernels and the scripts are the ones of December 30.

## 2026-12-30 · Slow Engram reads, and boards below one PCIe switch

- A slow Engram read could stop the cards with Xid 43 after 60 seconds, so the cards now wait beyond the server’s step limit.
- Since December 26 the server refused to start on two boards below one PCIe switch, a pair that `CARDS=auto` prefers (`VLLM_V41_PP_EARLY: ... direct: True` in its log). Now that switch
  stays off there, and such boards hand on from card to card. The published speeds are from two boards that meet through the host.

Run `git pull`, `scripts/stop.sh`, then `scripts/install.sh` to update. *(run on eight cards on December 30: start, a 40,000-token prompt with the drive slowed to 10 MB/s, smoke test; `scripts/install.sh` itself not run again)*

## 2026-12-29: a model folder with links

`scripts/model.sh` put a file that was not the published one aside as `.bad`, also when a link in the model folder led to it. Another build that was using the file no longer found it.
Now such a file stays as it is, and the script says where the link leads.

## 2026-12-29: optional ways to read from SSDs, for machines with little memory

By [SwampMechanism](https://github.com/SwampMechanism) ([#2](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/pull/2)). All are off by default; without them nothing changes.

- `VLLM_V41_ENGRAM_SSD=1` keeps Engram rows it has read and asks the drive for missing ones together. For machines that cannot hold the 110 GB of Engram tables in memory.
- `VLLM_V41_EXL3_SSD=1` checks the expert files while they go to the cards, instead of reading each once for its checksum and once more for the card.
- `scripts/ssd_layout.py` makes a second copy of the model that can lie on up to three drives. It needs 352 GB more room.

How to use them, and what we measured without cards: [RUNNING.md](RUNNING.md#optional-ssd-readers). We have not run them on our cards yet. To pick up the change: `git pull`, `scripts/stop.sh`, then
`scripts/install.sh`. The model files are the same.

## 2026-12-29: no endless wait behind clients that never pause

- **A long prompt beside clients that never pause.** Every newcomer went first, so a long prompt could wait as long as the others went on. Now it lets four newcomers pass, as many as there are chats at
  once. After that one piece of it is read before each further newcomer.
- **Structured output.** Such an answer is still written with no other chat beside it, but now it takes its turn. Before, it went ahead of all who had come earlier, and an ordinary chat waited for as long as such
  requests kept coming.

The speeds stand: up to four chats that start together are read in the same order as before (300 random courses, 39,690 steps, not one different). Tested with the real scheduler and stand-ins for the cards, not on
the cards. To pick up the change: `git pull`, `scripts/stop.sh`, then `scripts/install.sh`. The model files are the same.

## 2026-12-29: a card that stands still

When one card stood still for more than two minutes and then went on, a few wrong words could go out before the server stopped. Now the other cards wait for it as long as the server
runs, and no wrong word goes out: after five minutes without an answer the server ends with an error, as before. Tested with the real server and stand-ins for the cards, not on the cards.

To pick up the change: `git pull`, `scripts/stop.sh`, then `scripts/install.sh`. The model files are the same.

## 2026-12-29: tool calls with slightly wrong tags

- **Tool calls.** A call whose tags the model wrote slightly wrong came back as text or unfinished, and words behind it could be missing. Now the call arrives, and no word is lost. A call that was
  cut off, only quoted in the text, or meant for a tool the request did not offer stays text and is not taken for a real one. Normal calls come as before. Left: a correct call behind a
  broken one in the same block comes as text.
- **A chat with only a system message** gets the header the model expects.
- **A model that lost a file.** `scripts/start.sh` names the file and `scripts/model.sh` fetches it again. Before, `model.sh` still called the model ready.
- **A download that was broken off.** A downloaded file gets its name only when its checksum was right. `scripts/install.sh --convert` afterwards makes the Engram tables also when only
  their small list had come; before, it took them for finished.

To pick up the change: `git pull`, `scripts/stop.sh`, then `scripts/install.sh`. It puts the engine together again and builds the kernel libraries anew. The model files are the same.

## 2026-12-29: several chats writing code

The several-chats table now has code beside law: three chats of 128,000 tokens write 597.8 tokens a second together. The head picture, the chart and the first sentence show the code figures.
The program is the same as on December 28. The new code figures were measured with the coarse head off, all older figures with it on.

## 2026-12-28: the coarse head is off

`VLLM_V41_GUESS6` is no longer set. It makes a writing round 0.071 ms shorter, but its guesses are kept less often: the same 31,200 words,
104 greedy answers, took 11,257 rounds with it and 11,084 without, so writing took 0.92 % longer. The words were the same. The speeds in the README were
measured with it on. The kernel and its file stay in the package. To pick up the change: `git pull`, then start the server again.

## 2026-12-28: new name

This build is now the **V100 Megaspeed Honeypot V-8**; the number is the number of cards. It was called Volta 8X AmPLIfy. GitHub leads old links and old clones to the new address; the code, the settings and the model files are the same.
The page on Hugging Face has the new name too, and old downloads go on.

## 2026-12-27: `scripts/install.sh --convert` works again

The conversion read 6 MB of names, shapes and tables from a model page whose publisher replaced the files on December 27. They are now in this
repository. The converted files are the same, byte for byte, and an install without `--convert` was not affected. Reported by u/Realistic_Gap_5871.

## 2026-12-26: 79 kernel libraries, half of the experts in the model's own format

- **Experts.** 7,449 of the 15,360 run in the format DeepSeek published them in. Of the other 7,911, in EXL3, 7,204 are our own encodings. The model
  files are new; `scripts/model.sh` fetches them ([RUNNING.md](RUNNING.md#the-weights)).
- **The quantization has a page.** [docs/quantization.md](docs/quantization.md), the model's page on Hugging Face, and the programs our own experts were encoded and packed with
  ([`convert/experts`](convert/experts/)).
- **Kernels.** 59 new libraries in [`kernels/`](kernels): the six rows of a writing round, prompt blocks, sums between the cards, the hand-off
  between the boards, the drafter.
- **Two shortcuts that can change an answer.** Past 16,384 tokens the later index layers search only the shortlist of layer 20, as the published model does
  (`VLLM_V41_INDEX_BLOCKS`), and near a prompt's end the last layers compute only the last rows (`VLLM_V41_LAST_ROWS=512`). What each does to the answers:
  [docs/what-worked.md](docs/what-worked.md).
- **Guesses.** The drafter ranks the words with a small table of its own (`coarse-head/` of the model, `VLLM_V41_GUESS6`) and reads exact scores for the leaders
  only. That changes how many guesses are kept, not the probabilities of the text.
- **Long reads.** While one long prompt is read alone, the second board computes the attention of the first board's layers (`VLLM_V41_READ_HALF`).
- **Sampled answers.** The five guesses of a round are judged together (`VLLM_V41_BLOCK_CHECK`), so that more of them stay. The text still follows the
  model's own distribution. Greedy answers do not go this way.
- **Long chats.** The web server keeps what it made of a chat's earlier messages and reads, checks and renders only the new ones (`VLLM_V41_KEPT_CHAT`,
  on `/v1/messages`).
- **Short prompts.** `VLLM_V41_NON_BOS_GUARD` ends the broken answers to a bare "Hi".
- **A stop while the model loads** now ends the server at once. Before, the engine swallowed it and the stop took ten minutes.
- `install.sh --convert` makes the dense weights, the drafter and the Engram tables; the experts are downloaded in every case.

- **Figures.** Speed and memory were measured anew: [docs/measurements.md](docs/measurements.md). Both now come from `docs/speed.json` by one program.

## 2026-12-25: the repository is complete and installs itself

The first release published this build's changes without the engine they belong to, so nobody could run it. Now it holds everything:

- [`engine/src`](engine/src), the whole engine; no kit has to be applied to anything.
- [`kernels/`](kernels), the source of all 20 kernel libraries with one table of flags and one program that builds them.
- [`convert/`](convert), from two public checkpoints to the files the server reads. Of the larger one only 123 GB of 429 are fetched.
- [`scripts/`](scripts) and [`config/`](config): check, compiler, build, download, conversion, start, stop, smoke test, and
  `install.sh` for all of them.
- [RUNNING.md](RUNNING.md) is written anew for the scripts.

No kernel or switch changed, so the published figures stand as they were measured. This form has not been run on the cards yet.

The build moved into the repository that held **Volta sPLIt**, our build of November for DeepSeek-V4.1-Flash-1017, which it replaces. That one is kept on the
branch [volta-split-1017](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017).

## 2026-12-21: first release

DeepSeek-V4.1-Flash-1214 with EXL3 routed experts on eight V100s: the kit, the packer, five kernel sources, the settings and
the measurements of the same day.
