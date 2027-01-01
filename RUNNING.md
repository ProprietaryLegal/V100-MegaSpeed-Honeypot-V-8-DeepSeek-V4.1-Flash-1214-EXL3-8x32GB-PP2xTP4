# Running it

Before the December 30, 2026 fix, slow Engram reads could trip a 60-second timer and stop the server with Xid 43, and the server did not start on two boards below one PCIe switch.
Run `git pull`, `scripts/stop.sh`, then `scripts/install.sh` to update. *(run on eight cards on December 30: start, a 40,000-token prompt with the drive slowed to 10 MB/s, smoke test; `scripts/install.sh` itself not run again)*

“Timed out waiting for a reply” means a step exceeded the server’s limit (900 seconds, `config/engine.env`). Move the model to an NVMe drive or increase `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` there.

Everything the server needs is in this repository or is fetched by its scripts from a public address, with a fixed version and a
checksum. Work in a folder of the clone; nothing is installed outside it except the Ubuntu packages.

```sh
sudo apt-get update && sudo apt-get install -y git
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4 honeypot-v-8
cd honeypot-v-8
sudo apt-get install -y $(cat config/apt-packages.txt)
cp config/settings.env.example config/settings.env     # folders, port, cards: change what you need
scripts/install.sh                                     # every step below, one after the other, to an answering server
```

`install.sh` can be stopped at any time and started again; a finished step is not done twice. A download that breaks off now and then
can be left to itself: `until scripts/model.sh; do sleep 60; done`. The same by hand:

| Step | What it does | Needs |
|---|---|---|
| `scripts/check.sh` | says what this machine has and what is missing: programs, driver, cards and their NVLink boards, memory, drive. Once the engine is built it also tries the copies between the cards and says which switches of `config/engine.env` do not go together. Changes nothing | |
| `scripts/toolchain.sh` | NVIDIA's compiler, CUDA 12.8, 12.6 and 12.4, from NVIDIA's archives into the build folder. No root | 1.9 GB download |
| `scripts/build.sh` | the Python environment (every package by hash), the engine from [`engine/src`](engine/src), the 79 kernel libraries from [`kernels/`](kernels) | 6 GB download, 4 GB of memory for each of `JOBS` compilers, no card |
| `scripts/model.sh` | the model: the files of [this build's page](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4), and from [the twelve-card build's](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4) the experts in the model's own format, by byte range. Everything is checked | 352 GB download |
| `scripts/weights.sh`, only with `install.sh --convert` | the original weights without the experts, every file and every part checked | 123 GB download |
| `scripts/convert.sh`, only with `install.sh --convert` | the dense weights, the drafter and the Engram tables, made from the original weights; `model.sh` then fetches only the experts | no card |
| `scripts/start.sh` | starts the server and waits until it answers; if it was started before, only waits. Ctrl-C while it loads ends it | eight free cards |
| `scripts/smoke.sh` | six questions with known answers | |
| `scripts/stop.sh` | ends the server and waits until its processes are gone | |

Each script stops with one plain line if something it needs is missing.

**How long a start takes.** On our machine, on 2026-12-26, the very first start answered after 8 minutes 20 seconds: none of the model files was in memory, and the server made 444 small card
programs, which it keeps in `~/.triton/cache`. The second start answered after 6 minutes 37 seconds. It made no program again, but 79 of the 85 GB of expert files had to be read from the drive once more, because other
work had pushed them out of memory. A start with all files still in memory was not timed.

## What you need

- **Eight Tesla V100-SXM2 with 32 GB** on two NVLink boards of four. PCIe cards, 16 GB cards and boards with missing links do
  not work; the check says which. Good cooling: we stop a run at 80 C.
- **Linux on x86_64**, Ubuntu 24.04 for the package names above.
- **An NVIDIA driver from 550 to 580**, with its proprietary kernel modules (Ubuntu: `nvidia-driver-580`); the open ones (`nvidia-driver-580-open`) do
  not know the V100. 580 is the last series that supports it. No CUDA has to be installed.
- **64 GiB of memory.** Our machine has 1 TB, and what the server does not use holds the Engram file in the page cache; less was
  not tried.
- **Drive space**: 30 GB for the build, 352 GB for the model. `--convert` needs another 123 GB until the original
  weights are deleted. The model belongs on NVMe: the server reads its Engram table from there while it answers. Before this fix, our four-card build on a hard drive
  answered short questions and ended at the first long prompt. `scripts/check.sh` asks Linux what the drive is. In a virtual machine and behind some RAID
  controllers an SSD can pass for a hard drive: `MODEL_ON_SSD=1 scripts/install.sh` goes on.

While the server loads, `scripts/start.sh` reads the files in `parts/` (85 GB) into memory, six at a time, if 1.3 times their size is
available; it says so in one line, and with less it leaves the reading to the server.

## Settings

[`config/settings.env`](config/settings.env.example) holds what differs from machine to machine: folders, address, port, the cards,
the memory limit of a card, the number of compilers. The two other files are the build itself and normally stay as they are:

- [`config/serve.yaml.in`](config/serve.yaml.in): two stages of four cards, 20 layers each, four requests at once, 524,288 tokens of
  context each, DSpark with five guesses, thinking on unless a request says `"chat_template_kwargs": {"thinking": false}`.
- [`config/engine.env`](config/engine.env): the engine's switches. Most name one kernel or one step; the settings were tested together.
  After a change run `scripts/check.sh --quick`: it names a switch that lacks another one.
  Leave `VLLM_V41_STORE` and `VLLM_V41_MULTI_ROWS` off: the loader refuses EXL3 with either.
- [`config/official-experts.json`](config/official-experts.json): the experts that run in the model's own format.

The server listens on `127.0.0.1:8000` and has no password. If you open it to a network, put something in front that asks for one.

### Optional SSD readers

These two switches are independent and off by default. Rebuild the engine and libraries with `scripts/build.sh` after
updating the sources. Put the switches in `config/engine.env`, **not** in the calling shell (`scripts/engine_env.sh`
clears inherited `VLLM_*` variables). On a fresh install leave them off through `scripts/install.sh`, which starts
its own server. Stop it with `scripts/stop.sh` before changing the settings or the file permissions below. Run
`scripts/check.sh --quick`, then `scripts/start.sh` and `scripts/smoke.sh`.

- `VLLM_V41_ENGRAM_SSD=1` needs `VLLM_V41_ENGRAM_QUICK=1`. Use an immutable `engram.bin`: stop the server, finish
  downloading or converting it, then remove the file's write bits (`chmod a-w /path/to/model/engram.bin`). Do not
  replace or edit it while serving. `check.sh` and `start.sh` check the mode, not just whether the current user can
  write the file. `MODEL_ON_SSD=1` only overrides the drive-type check. For six-token rounds the reader
  remembers up to 131,072 rows per table (under 39 MiB total for the two banks) and overlaps misses. A complete
  mapping still wins; the separate chunk reader and other request sizes are unchanged. This is for machines that
  cannot keep the whole table in memory. It does not guarantee fewer physical reads. To compare the two unmapped
  readers, change the existing `VLLM_V41_ENGRAM_MAPPED=1` to `0` **in both runs**. Otherwise check the log: a
  successful mapping takes precedence even when the SSD switch is on.
- `VLLM_V41_EXL3_SSD=1` needs split banks (`VLLM_V41_EXL3_SPLIT=yp` in this build). The workers stream the packed
  words to the cards while verifying the files, instead of first reading the whole file for its digest. The separate
  six-reader warm-up stands down for the entire start. The workers automatically use the ordinary loader for layers
  that still need experts removed. Look for `VLLM_V41_EXL3_SSD TP=` in `server.log` for the number of layers streamed
  per rank, including zero. Each streaming rank reuses four 16 MiB pinned buffers. Its 176 MiB read-ahead window
  can cross into the next file on the same stage. The end of a split read can hint the next layer's selected
  native records (skipping holes) or its split file. When the native read finishes, the worker hints the split
  file before uploading the records and releases the CPU array after that upload. Hints are optional, not a
  reservation of RAM. No inference kernels change. Streaming may not help with warm files.

To revert, remove the added line, restore the previous mapping setting if changed, and restart. No checkpoint
conversion is needed. The scripts never change the permissions of `engram.bin` for you. For a comparison, keep
clocks, power limits and the model fixed. Report time to `/health` and drive bytes separately from decode latency,
and distinguish new inputs from repeats. The published speed tables do not measure these switches.

What we measured without cards, on one NVMe drive, on 2026-12-29: a round whose 144 rows all had to come from the drive took 1.1 to 1.2 ms
instead of 2.1 to 2.3, rows asked for again 0.02 ms instead of 0.15, new rows that lay in memory as long as before. Eight processes read
17.9 GB of split files in 5.8 to 6.1 s instead of 7.8 to 8.1 with the warm-up beside them. What a running server gains we have not measured.

### Optional serving copy on one or more SSDs

Neither switch requires a copy. To avoid gathering native records from sparse files, `scripts/ssd_layout.py`
can also make a **separate copy** with only the selected records, in index order. The original sparse files
already have holes: shorter files do not imply the same saving in disk space. Allow for a second model.

Stop the server and finish `scripts/model.sh` first. Use the existing `MODEL_DIR` as the source. Choose new
folders under mounted, writable parents. For example, on Linux, as the user that will run the server:

```sh
python3.12 -I scripts/ssd_layout.py models/converted /mnt/first/v8 --pp1 /mnt/second/v8 --engram /mnt/optane/v8
```

This only prints the space needed. Repeat with `--apply` to copy and verify against this checkout's SHA-256
lists. The first folder holds layers 0–19 and the dense weights (~124.4 GB); `--pp1` takes layers 20–39 and the
drafter (~116.4 GB); `--engram` takes the table and its JSON (~110.6 GB). Omit either option to keep those
files on the first drive. Files placed elsewhere are linked by absolute path. Keep all mounts in place.

Only after success, set `MODEL_DIR=/mnt/first/v8` in `config/settings.env`. Run `scripts/check.sh --quick`,
`scripts/start.sh` and `scripts/smoke.sh`. Startup checks the metadata and file lengths, not another full copy;
workers still check the expert digests. Do not edit a serving copy. To undo, stop the server and restore the
original `MODEL_DIR`. If interrupted or a file is lost, use fresh destination names rather than downloading
into the partial copy. The tool never moves or deletes the original files.

What we measured without cards on 2026-12-29, with 20.1 GB of our real expert files, native and split, eight processes, nothing in memory:
9.1 s as shipped, 6.8 with `VLLM_V41_EXL3_SSD=1`, 6.0 with a copy on the same drive as well, 5.7 with that copy on two drives. These are the best
of seven laps on a machine that did other work; from lap to lap the times differed more than the last three do. On one drive expect little.

## The cards

`scripts/cards.py` finds the two boards by their NVLink connections and prints the eight cards in stage order; `CARDS=` in the
settings overrides it. The first stage does most of the work in a long read, so name the board with the better cooling first.
The four cards of a stage add up their results over NVLink many times in every layer, in half precision, so their order is part of
the arithmetic; the script keeps the bus order.

Between the boards data goes over PCIe. Two things there can go wrong, and `scripts/check.sh` tries them once the engine is built:

- **Access control on PCIe bridges (ACS redirect) or an IOMMU** can make a direct copy between two cards hang. Switch them off in
  the BIOS or start Linux with `iommu=off`.
- **Direct copies between cards behind two different PCIe root ports** lost words on our machine, without any error. So
  `NCCL_P2P_LEVEL=PXB` in `config/engine.env` allows direct copies only below one switch and sends the rest through host memory.
  `NVL` is the careful setting: only NVLink is direct.

Power and clocks are yours to set. The published speeds were measured at 230 W on the first four cards, 185 W on the other four, with the memory clock at
1,053 MHz on all eight cards (stock is 877).

## The weights

| File in `MODEL_DIR` | What | Made with |
|---|---|---|
| `parts/`, `experts/` | 7,911 experts in EXL3, 160 files, one for each layer and card, in `parts/`: each expert in four parts, one a card. `experts/` has the two lists | [exllamav3](https://github.com/turboderp-org/exllamav3) and our packer: 7,204 encoded by us from the original weights, 707 taken from [Avifenesh](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) at `982bd4a3`. The packer puts the bits in another order and changes none |
| `official/` | 7,449 experts as DeepSeek published them, 160 files with holes where the others would be: a listing shows 289 GB, the drive holds 140 GB | [`convert/official.py`](convert/official.py) fetches their bytes from the page of our twelve-card build, which runs all experts in this form |
| `engram.bin` | the Engram tables: codes and scales side by side in rows of 144 bytes, nothing rounded | [`convert/engram.py`](convert/engram.py) |
| `dense.gguf` | the other weights of the 40 layers: Q8_0 and Q5_K by ggml's own quantizer, the rest exact | [`convert/dense.py`](convert/dense.py) |
| `coarse-head/` | a small table made from the drafter's own output head and public texts. It ranks the words of a guess, and only the leaders get their exact score from the head. It changes how many guesses are kept, not the probabilities of the text; 55 MB. Not used since 2026-12-28: it cost more rounds than it saved time ([CHANGELOG](CHANGELOG.md)) | [`convert/coarse_head.py`](convert/coarse_head.py), from the output head and from states of the drafter that you record yourself; the file's own states are not published, because they lie beside texts |
| `drafter/` | the drafter's shards as they are, with a configuration of their own | [`convert/drafter.py`](convert/drafter.py) |

Every file is compared with a sha256 of this repository when it is downloaded, and the engine checks the experts again at every start.

`engram.bin`, `dense.gguf` and `drafter/` can also be made on your machine: `scripts/install.sh --convert` downloads 123 GB of
[LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4) at `cfb4d6fa` and gives the same
bytes. The tokenizer, the names and shapes in `dense.gguf` and four small integer tables come from a published GGUF of the model's sister release. They
are in this repository (`config/template.gguf.xz`), without any weight. The experts are downloaded in every case; how ours were encoded, and with which programs: [`convert/experts`](convert/experts/).

Every card of a stage holds about a quarter of each expert. The cards of a stage get the same number of bytes, and experts that public text asks for
often are spread.

## Before you trust it

Read a long prompt twice and compare the answers: greedy, on an idle server, they should be the same. Fill all four slots once and watch the fullest card. Stop on a new Xid line in the
kernel log, an ECC error or 80 C.

## If something goes wrong

If a kernel fails to build, gives wrong answers or runs slowly, see [LLM-README.md](LLM-README.md).

- `build/logs/` holds the log of each build step, `build/run/server.log` the server's.
- A start that ends with "out of memory" on a card: something else uses that card, or `CARD_LIMIT_MIB` is higher than your driver leaves free.
- A build that was stopped goes on where it was. After a `git pull`: `scripts/stop.sh`, then `scripts/install.sh`; it builds what changed.
  If you have the model of before 2026-12-26, delete `experts/` in `MODEL_DIR` first; the other files stay.
  To start over, delete `build/venv` for the Python packages, `build/engine` and `build/wheel` for the engine, `build/kernels` for the kernel libraries, and run `scripts/build.sh`.
- A kernel library is missing or was built for another torch: delete `build/kernels` and run `scripts/build.sh` again.

The kit of the first release has [its own page](kit/EXL3-8CARD-over-PP3KIT23/README.md), with the programs that check the EXL3 kernels
on one card.
