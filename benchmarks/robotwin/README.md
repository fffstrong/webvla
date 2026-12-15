# Web-VLA on RoboTwin 2.0 Benchmark (50 Bimanual Tasks)

Official RoboTwin 2.0 Standard Track (`50 tasks × 50 demo_clean = 2,500` trajectories, pure RGB without depth, `instruction_type = unseen`) evaluation results and leaderboard reproduction guide for **Web-VLA**.

## Overall Results (`10,000` Closed-Loop SAPIEN Trials)

| Profile | Scene / Model Seed | Successes / Trials | Success Rate |
| :--- | :---: | ---: | ---: |
| **Clean (`demo_clean`)** | `S0 / M45` | `4,255 / 5,000` | **85.10%** |
| **Randomized (`demo_randomized`)** | `S0 / M44` | `3,811 / 5,000` | **76.22%** |
| **Average** | — | **`8,066 / 10,000`** | **80.66%** |

- **Per-task 50-task breakdown:** [Markdown](evaluation_results.md) · [JSON](evaluation_results.json) · [CSV](evaluation_results.csv)

## Standalone Leaderboard Reproduction Suite & Checkpoints

To keep the main [`fffstrong/webvla`](https://github.com/fffstrong/webvla) repository focused on downstream SFT and inference from the foundation weights, the standalone RoboTwin 2.0 `demo_clean` converter, 8-GPU SFT recipe, and official `XPolicyLab` leaderboard adapter (`policy/Web_VLA/`) are maintained in the dedicated benchmark repository:

- **Technical Report (PDF & Markdown):** [`Web_VLA_Technical_Report.pdf`](https://github.com/fffstrong/webvla-robotwin/blob/main/technical_report/Web_VLA_Technical_Report.pdf) · [`TECHNICAL_REPORT.md`](https://github.com/fffstrong/webvla-robotwin/blob/main/technical_report/TECHNICAL_REPORT.md)
- **RoboTwin 2.0 Code & XPolicyLab Adapter:** [`https://github.com/fffstrong/webvla-robotwin`](https://github.com/fffstrong/webvla-robotwin)
- **RoboTwin 2.0 Checkpoints (`sft_before/` & `sft_after/`):** [`https://huggingface.co/fffstrong/weights`](https://huggingface.co/fffstrong/weights)
