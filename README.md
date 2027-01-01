# V100 Megaspeed Honeypot V-8: DeepSeek V4.1 Flash on eight V100s

![V100 Megaspeed Honeypot V-8, DeepSeek V4.1 Flash on eight V100s: at 128K it reads 11,457 tokens a second, writes 319 on code in one chat and 598 in three, and begins to answer a next turn after 0.33 seconds](docs/img/banner.png)

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

DeepSeek-V4.1-Flash-1214 on two boards of four used Tesla V100s, with all 15,360 routed experts in card memory: 7,449 in the model's own 4 bits, 7,911 in EXL3 at 2.4 bits on average, in [a quantization of our own](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4). It holds four chats of 524,288 tokens, uses DeepSeek's drafter, and answers over an OpenAI-compatible API.

## Run it

```sh
sudo apt-get update && sudo apt-get install -y git          # Ubuntu 24.04
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4 honeypot-v-8
cd honeypot-v-8
sudo apt-get install -y $(cat config/apt-packages.txt)
scripts/install.sh                                          # check, compiler, server, model, start, smoke test
```

It builds the server and its 79 kernel libraries, downloads the model (352 GB), checks every file, starts and asks itself six questions.

<a id="what-it-needs"></a>You need eight V100-SXM2 32 GB on two NVLink boards of four, 64 GiB of memory, 382 GB on an SSD, best an NVMe, and an NVIDIA driver from 550 to 580. [All it needs](docs/details.md#what-it-needs) · [Each step, settings, and what to do when something fails](RUNNING.md)

## Speed

| Prompt | Reads | Writes code | Writes prose | First word after |
|---|---:|---:|---:|---:|
| 1K | 3,544 | 327 | 188 | 0.29 s |
| 61K | 10,694 | 314 | 181 | 5.75 s |
| 128K | 11,457 | 319 | 183 | 11.2 s |

Tokens a second, one chat, temperature 0, 185 to 230 W a card, December 26, 2026. Three chats of 128K write 598 of code together (December 29). [Every figure, and how it was measured](docs/details.md#speed).

<a id="quality"></a>It puts the same word first as the model with every expert in full 95.2 times in 100. [How that was measured](docs/details.md#quality).

## Good to know

- **Installed before December 30, 2026?** Run `git pull`, `scripts/stop.sh`, then `scripts/install.sh`: a long prompt could stop the server when the drive was slow. [More](docs/details.md#run-it).
- A chat goes on from its end. Changing the last question reads the whole chat again.
- No benchmark set for the quality of its answers was run, and no hours of serving under load.
- With more memory in the computer, [V-8 FP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4) keeps every expert in full on the same eight cards, on our own engine.

## More

[Details](docs/details.md) · [The quantization](docs/quantization.md) · [Measurements](docs/measurements.md) · [What worked](docs/what-worked.md) · [Porting a kernel](LLM-README.md) · [Changes](CHANGELOG.md) · [How we built it](https://proprietarylegal.github.io/volta-v100-research/posts/volta-8x-amplify.html)

DeepSeek on other numbers of cards: [V-12](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4) and [V-4](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4).

Until December 25, 2026 this repository held **Volta sPLIt**, our build for DeepSeek's October model, now on [its own branch](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/tree/volta-split-1017).

## Work with PLI Labs

[PLI Labs](https://proprietarylegal.ai/labs.html) is the open research arm of Proprietary Legal Intelligence, which builds
AI around an organization's own work product and runs it privately on hardware it owns. For private, on-prem LLM
serving of your own, from the hardware to the measured stack: [proprietarylegal.ai](https://proprietarylegal.ai).

## Credits and licence

The server is PLI Labs' copy of [1Cat-vLLM](https://github.com/1CatAI/1CatRT/tree/release/v1.6) by 1CatAI, the fork of [vLLM](https://github.com/vllm-project/vllm) for these cards, with kernels and changes of our own; its whole source is in [`engine/src`](engine/src). Engine files keep the licence of both (Apache-2.0); original documentation and code are [Apache-2.0](LICENSE) too ([NOTICE](NOTICE)). The EXL3 kernels derive from philbert440's Volta implementation. Thanks to DeepSeek, Avifenesh, turboderp (exllamav3), 1CatAI, dnv2003 (v100-skinny), NVIDIA (CUTLASS) and the vLLM project. Every source: [CREDITS.md](CREDITS.md).
