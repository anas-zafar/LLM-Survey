# Large Language Models: A Comprehensive Survey of Applications, Challenges, Limitations, and Future Prospects

**Revised December 2026.** Model and product information in the paper is verified against primary sources up to an evidence cutoff of **15 December 2026**.

This repository accompanies our survey of large language models (LLMs). The survey covers the history, architecture, training and post-training of LLMs; retrieval-augmented generation, function calling and the Model Context Protocol; agentic systems and human oversight; evaluation; applications across ten domains; and technical, security, societal and environmental limitations. It introduces the **capability-to-deployment (C2D) framework**, which links what an LLM-based system is built from to the evidence and human oversight that a given level of autonomy requires.

![Graphical abstract: the C2D framework in three steps](Images/Graphical_abstract_C2D.png)

- **Preprint:** https://www.techrxiv.org/doi/full/10.36227/techrxiv.23589741.v3 (earlier version)
- **Supplementary File S1 (benchmark provenance):** [Supplementary/Benchmark_Provenance_Supplement.pdf](Supplementary/Benchmark_Provenance_Supplement.pdf)

## Contents

- [What is new in the December 2026 revision](#what-is-new-in-the-december-2026-revision)
- [The capability-to-deployment (C2D) framework](#the-capability-to-deployment-c2d-framework)
- [Organization of the survey](#organization-of-the-survey)
- [Types of language modeling](#types-of-language-modeling)
- [Timeline of LLMs](#timeline-of-llms)
- [Frontier systems, 2025-2026](#frontier-systems-2025-2026)
- [Benchmark comparison](#benchmark-comparison)
- [List of LLMs](#list-of-llms)
- [Key developments by year](#key-developments-by-year)
- [Model organization summary](#model-organization-summary)
- [Repository contents](#repository-contents)
- [Citation](#citation)

## What is new in the December 2026 revision

- A **capability-to-deployment (C2D) framework** with a decision matrix that applies it to eleven deployment scenarios across ten application domains.
- An explicit **positioning against ten recent LLM surveys**, with the rubric and the version assessed for each.
- A section on **review methodology, scope and evidence cutoff**.
- New sections on **post-training, alignment and test-time compute** (SFT, RLHF, DPO, GRPO, reinforcement learning with verifiable rewards) and on **retrieval-augmented generation, function calling and the Model Context Protocol**.
- A section on **agentic systems, autonomy and human oversight**, including human-in-the-loop and human-on-the-loop architectures and concrete guardrails.
- A section on **evaluation**, with separate metrics for text and image generation and a **benchmark table reconstructed from primary sources** (provenance in Supplementary File S1).
- Dedicated application subsections on **law, politics and the public sector, marketing and customer service, and journalism**, alongside medicine, education, finance, media and entertainment, and engineering.
- The duplicated tool sections and the section on deprecated ChatGPT plugins were removed; plugins are now described as a historical stage of tool use.
- All schematic figures were redrawn as vector graphics.

## The capability-to-deployment (C2D) framework

![The C2D framework](Images/Fig3_C2D_framework.png)

The framework is a literature-informed conceptual synthesis. It is **illustrative, not an empirically calibrated safety standard**. It has four elements.

**1. Layers.** An LLM-based system is decomposed into layers, each needing its own evidence:

| Layer | What it covers |
|---|---|
| L1 Foundation model | Backbone, pre-training data and scale, context window, modalities |
| L2 Behavior shaping | Supervised fine-tuning, preference optimization, reinforcement learning, test-time reasoning |
| L3 Grounding and action | Retrieval-augmented generation, function calling and MCP tools, code execution, memory |
| L4 Orchestration and autonomy | Planning loops, persistent workspaces, multi-agent coordination, human-in-the-loop and human-on-the-loop controls |
| L5 Deployment context | Consequence severity, reversibility, regulation, professional duties, accountability |
| L6 Assurance evidence | The evaluation and monitoring evidence required at each layer |

**2. System types.** Six configurations, from foundation models (type 1) and reasoning-enhanced configurations (2) through tool-augmented assistants (3), agentic execution environments (4) and multi-agent orchestration systems (5) to autonomous or semi-autonomous development platforms (6).

**3. Risk-dependent autonomy.** Task risk is characterized along eight dimensions (consequence severity, reversibility, verifiability, model uncertainty in the domain, tool permissions, potential for error propagation, regulatory and professional obligations, and the availability and effectiveness of human oversight) and bounds the maximum autonomy mode:

| Mode | Name | Oversight |
|---|---|---|
| X | Expert-only use | Output is one input to the judgment of an accountable expert |
| A1 | Assistive copilot | A human decides on every output; no actions with external effects |
| A2 | Verified output | A human checks sources or computations |
| A3 | Supervised agent | Approval for each consequential action |
| A4 | Monitored autonomy | Sandbox or scoped limits, rollback and a kill switch |

The modes describe deployment authority, not model capability: a more capable model does not by itself justify more autonomy.

**4. Layer-specific assurance evidence.** The evidence required accumulates with autonomy, from task accuracy and calibration at every mode, to grounding, tool-permission and prompt-injection tests, to end-to-end trajectory tests and prospective domain validation, with monitoring feeding back to lower the permitted mode.

## Organization of the survey

![Roadmap of the survey](Images/Fig2_survey_roadmap.png)

| # | Section |
|---|---|
| 1 | Introduction |
| 2 | Review methodology, scope and evidence cutoff |
| 3 | The capability-to-deployment (C2D) framework |
| 4 | Foundations: generative AI, LLM architectures and model families |
| 5 | Development lifecycle, post-training, alignment, reasoning and prompting |
| 6 | Retrieval augmentation, tool use and the Model Context Protocol |
| 7 | Agentic systems, autonomy and human oversight |
| 8 | Evaluation and benchmarking |
| 9 | Task taxonomy, LLM-based assistants and generative tools |
| 10 | Applications of large language models |
| 11 | Challenges and limitations of large language models |
| 12 | Responsible deployment and governance |
| 13 | Discussion, open questions and future directions |
| 14 | Conclusion |

## Types of language modeling

![Types of language modeling](Images/Fig1_types_of_language_modeling.png)

Statistical, conventional machine-learning, neural and Transformer-based approaches. The groupings overlap, since Transformer-based models are themselves deep neural networks. Model and platform names are illustrative examples as of 15 December 2026, not a complete list.

## Timeline of LLMs

![Timeline of model families and agentic systems](Images/Fig4_model_timeline.png)

The earlier timeline figure from the first version of the survey is kept at [`Images/evolutionv1.2.PNG.jpeg`](Images/evolutionv1.2.PNG.jpeg).

## Frontier systems, 2025-2026

Selected frontier LLM-based systems released between February 2025 and December 2026, by C2D system type (1 foundation model; 2 reasoning-enhanced configuration; 3 tool-augmented assistant; 4 agentic execution environment; 5 multi-agent orchestration system; 6 autonomous or semi-autonomous development platform). Capabilities are **as described by the developers**; the descriptions were checked against official pages on 15 December 2026. The list is illustrative, not exhaustive. Sources are cited in Table 5 of the paper.

| System | Developer | First release | Type | Main capabilities (vendor-reported) | Oversight-relevant features |
|---|---|---|---|---|---|
| GPT-6 family (Astra, Sol, Terra, Luna); GPT-6.3 Astra | OpenAI | Sep 2026; 6.3 Astra Dec 2026 | 1-2 | Tiers with per-request reasoning effort; 1.05M-token context; computer use; persistent mode for multi-hour work | System card reports reduced chain-of-thought monitorability and occasional out-of-scope actions |
| Claude Opus 5.5; Fable 5.2 and Mythos 5.2 | Anthropic | Sep 2026; Nov 2026 | 1-2 | Adaptive thinking with effort levels; 1M-token context; long-running agentic coding | Mythos restricted to verified organizations; server-side compaction |
| Gemini 4 family | Google | Sep 2026 | 1-2 | Thinking levels; 1M-token context; planner-executor pairing in Antigravity | Chain-of-thought and action monitoring with the ability to stop execution (Argon) |
| DeepSeek-V4 (Pro, Flash); V4.1-Flash | DeepSeek | Apr 2026 | 1-2 | Open weights under the MIT license; MoE (1.6T total, 49B active parameters for Pro); 1M-token context; effort levels | Local deployment possible |
| Qwen3.5 and Qwen3.8; Qwen4-Max | Alibaba | Feb 2026; Nov 2026 | 1-3 | Natively multimodal; built-in tool use in the hosted Qwen3.5-Plus; Qwen3.5 and Qwen3.8 open weights; Qwen4-Max API-only | - |
| gpt-oss-120b and -20b | OpenAI | Aug 2025 | 1-2 | Open-weight reasoning models under Apache 2.0 | Local deployment possible |
| ChatGPT agent | OpenAI | Jul 2025 | 3-4 | Visual and text browser, terminal and connectors on a virtual computer | Asks permission before consequential actions; user can take over the browser |
| Codex | OpenAI | May 2025 | 5-6 | Parallel software tasks in cloud sandboxes; CLI and IDE; subagents and MCP | Isolated sandbox per task; returns terminal logs and test results for review; approval settings |
| Claude Code | Anthropic | Feb 2025 (preview) | 5-6 | Reads codebases, edits files and runs commands; lead agent coordinates subagents; MCP | Permission modes; persistent project instructions; hooks |
| Antigravity | Google | Nov 2025; 2.0 May 2026 | 5-6 | Manager for parallel asynchronous agents across editor, terminal and browser | Reviewable artifacts (plans, screenshots, recordings); users comment without stopping the agent |

## Benchmark comparison

The benchmark comparison in the paper (Table 6) was reconstructed from primary sources only: developer technical reports, model or system cards, official launch pages, official evaluation repositories and peer-reviewed papers. Third-party leaderboards were not used. The table has three panels:

- **Panel A:** foundation models of 2023-2024 on the classic benchmarks.
- **Panel B:** reasoning models of 2024-2026 on reasoning and knowledge benchmarks without tools.
- **Panel C:** tool-assisted reasoning results and SWE-bench Verified, an agentic software-engineering evaluation that measures a system (model, scaffold and environment), not unassisted reasoning.

Values not reported in the primary sources are shown as "NR". For each value, [Supplementary File S1](Supplementary/Benchmark_Provenance_Supplement.pdf) records the exact model version, benchmark subset, metric, number of shots, reasoning setting, tool access and source location, and flags contamination disclosed by developers.

We no longer list headline scores in this README, because numbers taken out of their protocol are easy to misread. Please use Table 6 and Supplementary File S1.

## List of LLMs

A reference list of 88 model families from 2019 to 2026 with checkpoints, papers, sizes, context lengths and licences. The 2026 entries use the sources cited in the paper; where a developer does not publish a value, the cell points to the source instead of guessing. Entries were compiled over several versions of this repository; check the linked source before relying on a value.

| Language Model | Organization | Release Date | Checkpoints | Paper/Blog | Params (B) | Context Length | Licence | Try it |
|---|---|---|---|---|---|---|---|---|
| **2026 models (to 15 December)** |
| GPT-6 family (Astra, Sol, Terra, Luna) | OpenAI | 2026/09 (GPT-6.3 Astra 2026/12) | [OpenAI models](https://developers.openai.com/api/docs/models) | [GPT-6 Astra: A New Generation of Intelligence](https://openai.com/index/gpt-6-astra/), [Introducing GPT-6.3 Astra](https://openai.com/index/introducing-gpt-6-3-astra/) | Undisclosed | 1.05M tokens | Proprietary | [ChatGPT](https://chatgpt.com/) |
| Claude Opus 5.5 | Anthropic | 2026/09 | [Claude models](https://platform.claude.com/docs/en/about-claude/models/overview) | [Introducing Claude Opus 5.5](https://www.anthropic.com/news/claude-opus-5-5) | Undisclosed | 1M tokens | Proprietary | [Claude.ai](https://claude.ai/) |
| Claude Fable 5.2 / Mythos 5.2 | Anthropic | 2026/11 | [Claude models](https://platform.claude.com/docs/en/about-claude/models/overview) | [Claude Mythos](https://www.anthropic.com/claude/mythos) | Undisclosed | 1M tokens | Proprietary (Mythos restricted to verified organizations) | [Claude.ai](https://claude.ai/) |
| Gemini 4 family (Argon, Carbon, Neon, Hydrogen) | Google | 2026/09 | [Gemini models](https://aistudio.google.com/docs/models) | [Gemini 4 Argon: our next era of frontier intelligence](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-argon/) | Undisclosed | 1M tokens | Proprietary | [Gemini](https://gemini.google.com/) |
| Qwen4-Max | Alibaba | 2026/11 | API only | [Qwen4-Max: New AI Teammate for Work, Creativity, and Discovery](https://www.alibabacloud.com/blog/qwen4-max-new-ai-teammate-for-work-creativity-and-discovery_603783) | Undisclosed | See blog | Proprietary (API only) | [Qwen Chat](https://chat.qwen.ai/) |
| DeepSeek-V4.1-Flash | DeepSeek | 2026/09 | [DeepSeek on Hugging Face](https://huggingface.co/deepseek-ai) | [Introducing DeepSeek-V4.1-Flash](https://www.deepseek.com/en/news/deepseek-v4-1-flash/) | See release note | See release note | MIT | [DeepSeek Chat](https://chat.deepseek.com/) |
| Qwen3.8 | Alibaba | 2026/08 | [Qwen on Hugging Face](https://huggingface.co/Qwen) | [Alibaba Unveils Qwen3.8-27B and Releases Weights of Qwen3.8 Flagship Model](https://www.alibabacloud.com/blog/603463) | 27B; flagship 2.4T total (95B active) | See blog | Open weights (see model card) | [Qwen Chat](https://chat.qwen.ai/) |
| DeepSeek-V4 (Pro, Flash) | DeepSeek | 2026/04 | [DeepSeek on Hugging Face](https://huggingface.co/deepseek-ai) | [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) | Pro: 1.6T total (49B active); Flash: 284B total (13B active) | 1M tokens | MIT | [DeepSeek Chat](https://chat.deepseek.com/) |
| GPT-5.4 | OpenAI | 2026/03 | [OpenAI models](https://developers.openai.com/api/docs/models) | [Introducing GPT-5.4](https://openai.com/index/introducing-gpt-5-4/) | Undisclosed | About 1M tokens | Proprietary | [ChatGPT](https://chatgpt.com/) |
| Qwen3.5 | Alibaba | 2026/02 | [Qwen on Hugging Face](https://huggingface.co/Qwen) | [Qwen3.5: Towards Native Multimodal Agents](https://www.alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894) | See blog | See blog | Open weights (see model card) | [Qwen Chat](https://chat.qwen.ai/) |
| Claude Opus 4.6 / Sonnet 4.6 | Anthropic | 2026/02 | [Claude models](https://platform.claude.com/docs/en/about-claude/models/overview) | [Introducing Claude Opus 4.6](https://www.anthropic.com/news/claude-opus-4-6), [Introducing Claude Sonnet 4.6](https://www.anthropic.com/news/claude-sonnet-4-6) | Undisclosed | See model page | Proprietary | [Claude.ai](https://claude.ai/) |
| Gemini 3.1 Pro | Google | 2026/02 | [Gemini models](https://aistudio.google.com/docs/models) | [Gemini 3.1 Pro Model Card](https://deepmind.google/models/model-cards/gemini-3-1-pro/) | Undisclosed | See model card | Proprietary | [Gemini](https://gemini.google.com/) |
| **2025 models** |
| Grok 3 / Grok 3 Mini | xAI | 2025/02 | [Grok 3](https://x.ai/), [Grok 3 Mini](https://x.ai/) | [Grok 3 Beta — The Age of Reasoning Agents](https://x.ai/news/grok-3) | 314 active (1M+ total) / Smaller variant | 1M tokens | Proprietary | [xAI Platform](https://grok.com) |
| Llama 4 Scout | Meta | 2025/04 | [Llama 4 Scout](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E) | [The Llama 4 herd: The beginning of a new era](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) | 17B active (109B total) | 10M tokens | [Llama 4 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama4/LICENSE) | [HuggingFace](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E) |
| Llama 4 Maverick | Meta | 2025/04 | [Llama 4 Maverick](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E) | [The Llama 4 herd](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) | 17B active (400B total) | 1M tokens | [Llama 4 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama4/LICENSE) | [HuggingFace](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E) |
| Llama 4 Behemoth | Meta | 2025/04 (Training) | [In Training](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) | [The Llama 4 herd](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) | 288B active (~2T total) | TBD | TBD | TBD |
| Qwen 3 Family | Alibaba | 2025/04 | [Qwen 3 Family](https://huggingface.co/collections/Qwen/qwen3-6633ebacb5c0a53ce76e1089) | [Alibaba unveils Qwen3](https://techcrunch.com/2025/04/28/alibaba-unveils-qwen-3-a-family-of-hybrid-ai-reasoning-models/) | 0.6B - 235B (22B active) | 32K - 131K tokens | Apache 2.0 | [Qwen Chat](https://chat.qwen.ai/) |
| DeepSeek-R1 Family | DeepSeek | 2025/01-05 | [DeepSeek-R1](https://huggingface.co/deepseek-ai/DeepSeek-R1), [R1-Zero](https://huggingface.co/deepseek-ai/DeepSeek-R1-Zero), [R1-0528](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528) | [DeepSeek-R1: Incentivizing Reasoning Capability](https://arxiv.org/abs/2501.12948) | 37B active (671B total) | 128K tokens | MIT | [DeepSeek Platform](https://chat.deepseek.com/) |
| o3 / o3-mini / o4-mini | OpenAI | 2025/01-04 | [o3](https://platform.openai.com/docs/models/o3), [o3-mini](https://platform.openai.com/docs/models/o3-mini), [o4-mini](https://platform.openai.com/docs/models/o4-mini) | [Introducing OpenAI o3 and o4-mini](https://openai.com/index/introducing-o3-and-o4-mini/) | Undisclosed | 200K tokens | Proprietary | [ChatGPT](https://chat.openai.com/) |
| Claude 4 (Sonnet & Opus) | Anthropic | 2025/05 | [Claude Sonnet 4](https://docs.anthropic.com/en/docs/about-claude/models/overview), [Claude Opus 4](https://docs.anthropic.com/en/docs/about-claude/models/overview) | [Introducing Claude 4](https://www.anthropic.com/news/claude-4) | Undisclosed | 200K tokens | Proprietary | [Claude.ai](https://claude.ai/) |
| Claude 3.7 Sonnet | Anthropic | 2025/02 | [Claude 3.7 Sonnet](https://docs.anthropic.com/en/docs/about-claude/models) | [Claude 3.7 Sonnet](https://www.anthropic.com/news/claude-3-7-sonnet) | Undisclosed | 200K tokens | Proprietary | [Claude.ai](https://claude.ai/) |
| Gemini 2.5 Family | Google | 2025/03-06 | [Gemini 2.5 Pro](https://ai.google.dev/gemini-api/docs/models), [2.5 Flash](https://ai.google.dev/gemini-api/docs/models), [2.5 Flash-Lite](https://ai.google.dev/gemini-api/docs/models) | [Gemini 2.5: Our newest Gemini model with thinking](https://blog.google/technology/google-deepmind/gemini-model-thinking-updates-march-2025/) | Undisclosed | 1M tokens | Proprietary | [Gemini](https://gemini.google.com/) |
| **2024 models** |
| GPT-4o / GPT-4o mini | OpenAI | 2024/05-07 | [GPT-4o](https://platform.openai.com/docs/models/gpt-4o), [GPT-4o mini](https://platform.openai.com/docs/models/gpt-4o-mini) | [Hello GPT-4o](https://openai.com/index/hello-gpt-4o/), [GPT-4o mini: advancing cost-efficient intelligence](https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence/) | Undisclosed | 128K tokens | Proprietary | [ChatGPT](https://chat.openai.com/) |
| o1 / o1-mini | OpenAI | 2024/09 | [o1](https://platform.openai.com/docs/models/o1), [o1-mini](https://platform.openai.com/docs/models/o1) | [Learning to Reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) | Undisclosed | 200K / 128K tokens | Proprietary | [ChatGPT](https://chat.openai.com/) |
| Claude 3 Family | Anthropic | 2024/03 | [Claude 3 Haiku](https://docs.anthropic.com/en/docs/about-claude/models), [Claude 3 Sonnet](https://docs.anthropic.com/en/docs/about-claude/models), [Claude 3 Opus](https://docs.anthropic.com/en/docs/about-claude/models) | [Introducing the next generation of Claude](https://www.anthropic.com/news/claude-3-family) | Undisclosed | 200K tokens | Proprietary | [Claude.ai](https://claude.ai/) |
| Claude 3.5 Sonnet | Anthropic | 2024/06 | [Claude 3.5 Sonnet](https://docs.anthropic.com/en/docs/about-claude/models) | [Claude 3.5 Sonnet](https://www.anthropic.com/news/claude-3-5-sonnet) | Undisclosed | 200K tokens | Proprietary | [Claude.ai](https://claude.ai/) |
| Gemini 1.5 Pro / Flash | Google | 2024/02-05 | [Gemini 1.5 Pro](https://ai.google.dev/models/gemini), [Gemini 1.5 Flash](https://ai.google.dev/models/gemini) | [Our next-generation model: Gemini 1.5](https://blog.google/technology/ai/google-gemini-next-generation-model-february-2024/) | Undisclosed | 1M-2M / 1M tokens | Proprietary | [Gemini](https://gemini.google.com/) |
| Gemini 2.0 Flash | Google | 2024/12 | [Gemini 2.0 Flash](https://ai.google.dev/gemini-api/docs/models) | [Gemini 2.0 Flash](https://blog.google/technology/google-deepmind/gemini-2-0-flash-multimodal/) | Undisclosed | 1M tokens | Proprietary | [Gemini](https://gemini.google.com/) |
| Gemma 2 | Google | 2024/06 | [Gemma 2 Family](https://huggingface.co/collections/google/gemma-2-release-667d6600fd5220e7b967f315) | [Gemma 2: Improving Open Language Models at a Practical Size](https://blog.google/technology/developers/google-gemma-2/) | 9B, 27B | 8K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/google/gemma-2-9b) |
| Llama 3 Family | Meta | 2024/04 | [Llama 3 Weights](https://ai.meta.com/resources/models-and-libraries/llama-downloads/) | [Introducing Meta Llama 3](https://ai.meta.com/blog/meta-llama-3/) | 8B, 70B | 8K tokens | [Custom](https://github.com/facebookresearch/llama/blob/main/LICENSE) | [HuggingChat](https://huggingface.co/chat/) |
| Llama 3.1 | Meta | 2024/07 | [Llama 3.1 Weights](https://ai.meta.com/resources/models-and-libraries/llama-downloads/) | [The Llama 3 Herd of Models](https://ai.meta.com/research/publications/the-llama-3-herd-of-models/) | 8B, 70B, 405B | 128K tokens | [Custom](https://github.com/facebookresearch/llama/blob/main/LICENSE) | [HuggingChat](https://huggingface.co/chat/) |
| Llama 3.2 | Meta | 2024/09 | [Llama 3.2 Models](https://huggingface.co/collections/meta-llama/llama-32-66f448ffc8c32f949b04c8cf) | [Llama 3.2: Revolutionizing edge AI and vision with open, customizable models](https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/) | 1B, 3B, 11B, 90B | 128K tokens | [Custom](https://github.com/facebookresearch/llama/blob/main/LICENSE) | [HuggingChat](https://huggingface.co/chat/) |
| Llama 3.3 | Meta | 2024/12 | [Llama 3.3 70B](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) | [Llama 3.3 70B](https://ai.meta.com/blog/llama-3-3-70b/) | 70B | 128K tokens | [Custom](https://github.com/facebookresearch/llama/blob/main/LICENSE) | [HuggingChat](https://huggingface.co/chat/) |
| Phi-3 Family | Microsoft | 2024/04-08 | [Phi-3 Mini](https://huggingface.co/microsoft/Phi-3-mini-128k-instruct), [Phi-3 Small](https://huggingface.co/microsoft/Phi-3-small-128k-instruct), [Phi-3 Medium](https://huggingface.co/microsoft/Phi-3-medium-128k-instruct), [Phi-3.5 Mini](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) | [Phi-3 Technical Report](https://arxiv.org/abs/2404.14219) | 3.8B - 14B | 4K-128K tokens | MIT | [Azure AI Studio](https://azure.microsoft.com/en-us/products/ai-studio/) |
| IBM Granite 3.0 / 3.1 | IBM | 2024/10-12 | [Granite 3.0](https://huggingface.co/collections/ibm-granite/granite-3-0-language-models-6752fa54b3b2f429c4c3be6c), [Granite 3.1](https://huggingface.co/collections/ibm-granite/granite-3-1-language-models-67699e6bb51fb7e8b35fd7e7) | [IBM Introduces Granite 3.0](https://newsroom.ibm.com/2024-10-21-ibm-introduces-granite-3-0-high-performing-ai-models-built-for-business) | 2B, 8B | 4K / 128K tokens | Apache 2.0 | [IBM watsonx](https://www.ibm.com/watsonx) |
| Command R / R+ | Cohere | 2024/03-04 | [Command R](https://huggingface.co/CohereForAI/c4ai-command-r-v01), [Command R+](https://huggingface.co/CohereForAI/c4ai-command-r-plus) | [Command R: Cohere's scalable generative model](https://cohere.com/blog/command-r) | 35B / 104B | 128K tokens | CC BY-NC 4.0 | [Cohere Platform](https://cohere.com/) |
| DeepSeek-V3 Family | DeepSeek | 2024/12-2025/03 | [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [DeepSeek-V3-0324](https://huggingface.co/deepseek-ai/DeepSeek-V3-0324) | [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) | 37B active (671B total) | 128K tokens | MIT | [DeepSeek Platform](https://chat.deepseek.com/) |
| Qwen 2.5 Family | Alibaba | 2024/09-2025/01 | [Qwen 2.5 Family](https://huggingface.co/collections/Qwen/qwen25-66e81a666513e518adb90d9e); Qwen2.5-Max (API only) | [Qwen2.5: A Party of Foundation Models](https://qwenlm.github.io/blog/qwen2.5/) | 0.5B - 72B / Undisclosed | 32K-128K tokens | Apache 2.0 / Proprietary | [Qwen Chat](https://chat.qwen.ai/) |
| QwQ-32B | Alibaba | 2024/11 | [QwQ-32B-Preview](https://huggingface.co/Qwen/QwQ-32B-Preview) | [QwQ-32B Technical Report](https://arxiv.org/abs/2411.20213) | 32B | 32K tokens | Apache 2.0 | [Qwen Chat](https://chat.qwen.ai/) |
| Mistral Family | Mistral AI | 2023/09-2025/05 | [Mistral-7B](https://huggingface.co/mistralai/Mistral-7B-v0.1), [Mistral Large 2](https://huggingface.co/mistralai/Mistral-Large-Instruct-2407), [Mistral Medium](https://mistral.ai/) | [Mistral 7B](https://mistral.ai/news/announcing-mistral-7b/) | 7B - 123B / Undisclosed | 4K-128K tokens | Apache 2.0 / Proprietary | [Mistral Platform](https://chat.mistral.ai/) |
| **Earlier models (2021-2023)** |
| GPT-4 / GPT-4 Turbo | OpenAI | 2023/03-2023/11 | [API Access](https://platform.openai.com/docs/models/gpt-4) | [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774) | Undisclosed | 8K-128K tokens | Proprietary | [ChatGPT](https://chat.openai.com/) |
| LLaMA 2 | Meta | 2023/07 | [LLaMA 2 Weights](https://ai.meta.com/resources/models-and-libraries/llama-downloads/) | [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288) | 7B - 70B | 4K tokens | [Custom](https://github.com/facebookresearch/llama/blob/main/LICENSE) | [HuggingChat](https://huggingface.co/blog/llama2#demo) |
| PaLM 2 | Google | 2023/05 | [PaLM 2](https://ai.google/discover/palm2/) | [PaLM 2 Technical Report](https://ai.google/static/documents/palm2techreport.pdf) | Undisclosed | 8K tokens | Proprietary | [Bard](https://bard.google.com/) |
| Bard | Google | 2023/03 | [Bard](https://bard.google.com/) | [Bard: An experiment by Google](https://blog.google/technology/ai/bard-google-ai-search-updates/) | Undisclosed | 8K tokens | Proprietary | [Bard](https://bard.google.com/) |
| Chinchilla | DeepMind | 2022/03 | [Chinchilla](https://www.deepmind.com/publications/training-compute-optimal-large-language-models) | [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) | 70B | 2K tokens | Proprietary | [Research Only] |
| Sparrow | DeepMind | 2022/09 | [Sparrow](http://arxiv.org/abs/2209.14375v1) | [Improving alignment of dialogue agents via targeted human judgements](http://arxiv.org/abs/2209.14375v1) | 70B | 4K tokens | Proprietary | [Research Only] |
| Gopher | DeepMind | 2021/12 | [Gopher](https://www.deepmind.com/blog/language-modelling-at-scale-gopher-ethical-considerations-and-retrieval) | [Scaling Language Models: Methods, Analysis & Insights from Training Gopher](https://arxiv.org/abs/2112.11446) | 280B | 2K tokens | Proprietary | [Research Only] |
| YaLM | Yandex | 2022/06 | [YaLM 100B](https://github.com/yandex/YaLM-100B) | [YaLM 100B](https://github.com/yandex/YaLM-100B) | 100B | 2K tokens | Apache 2.0 | [GitHub](https://github.com/yandex/YaLM-100B) |
| OPT | Meta | 2022/05 | [OPT Family](https://github.com/facebookresearch/metaseq/tree/main/projects/OPT) | [OPT: Open Pre-trained Transformer Language Models](https://arxiv.org/abs/2205.01068) | 0.125B - 175B | 2K tokens | MIT | [HuggingFace](https://huggingface.co/facebook/opt-66b) |
| BLOOM | BigScience | 2022/11 | [BLOOM](https://huggingface.co/bigscience/bloom) | [BLOOM: A 176B-Parameter Open-Access Multilingual Language Model](https://arxiv.org/abs/2211.05100) | 176B | 2K tokens | [OpenRAIL-M v1](https://huggingface.co/spaces/bigcode/bigcode-model-license-agreement) | [HuggingFace](https://huggingface.co/bigscience/bloom) |
| Jurassic-1 / Jurassic-2 | AI21 Labs | 2021/08 / 2023/03 | [AI21 Studio](https://www.ai21.com/studio) | [Jurassic-1: Technical Details And Evaluation](https://uploads-ssl.webflow.com/60fd4503684b466578c0d307/61138924626a6981ee09caf6_jurassic_tech_paper.pdf) | 178B | 2K / 8K tokens | Proprietary | [AI21 Studio](https://www.ai21.com/studio) |
| Anthropic LM (v4-s3) | Anthropic | 2022/12 | [Anthropic LM](https://www.anthropic.com/) | [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) | 52B | 4K tokens | Proprietary | [Research Only] |
| GLaM | Google | 2021/12 | [GLaM](https://ai.googleblog.com/2021/12/more-efficient-in-context-learning-with.html) | [GLaM: Efficient Scaling of Language Models with Mixture-of-Experts](https://arxiv.org/abs/2112.06905) | 1.2T (64B active) | 2K tokens | Proprietary | [Research Only] |
| GPT-J / GPT-NeoX | EleutherAI | 2021/06 / 2022/04 | [GPT-J-6B](https://github.com/kingoflolz/mesh-transformer-jax/#gpt-j-6b), [GPT-NeoX-20B](https://huggingface.co/EleutherAI/gpt-neox-20b) | [GPT-J-6B: 6B JAX-Based Transformer](https://arankomatsuzaki.wordpress.com/2021/06/04/gpt-j/) | 6B / 20B | 2K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/EleutherAI/gpt-j-6b) |
| Minerva | Google | 2022/06 | [Minerva](https://arxiv.org/abs/2206.14858) | [Solving Quantitative Reasoning Problems with Language Models](https://arxiv.org/abs/2206.14858) | 540B | 2K tokens | Proprietary | [Research Only] |
| Galactica | Meta | 2022/11 | [Galactica](https://github.com/paperswithcode/galai) | [Galactica: A Large Language Model for Science](https://arxiv.org/abs/2211.09085) | 120B | 2K tokens | Apache 2.0 | [Removed] |
| Vicuna | LMSYS | 2023/03 | [Vicuna](https://github.com/lm-sys/FastChat) | [Vicuna: An Open-Source Chatbot Impressing GPT-4](https://lmsys.org/blog/2023-03-30-vicuna/) | 7B, 13B, 33B | 2K tokens | Custom | [FastChat](https://github.com/lm-sys/FastChat) |
| Alpaca | Stanford | 2023/03 | [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) | [Stanford Alpaca: An Instruction-following LLaMA Model](https://github.com/tatsu-lab/stanford_alpaca) | 7B | 2K tokens | Custom | [GitHub](https://github.com/tatsu-lab/stanford_alpaca) |
| **Code-specialized models** |
| Code Llama | Meta | 2023/08 | [Code Llama Models](https://github.com/facebookresearch/codellama) | [Code Llama: Open Foundation Models for Code](https://ai.meta.com/research/publications/code-llama-open-foundation-models-for-code/) | 7B - 34B | 4K tokens | [Custom](https://github.com/facebookresearch/llama/blob/main/LICENSE) | [HuggingChat](https://huggingface.co/blog/codellama) |
| StarCoder / StarChat | BigCode | 2023/05 | [StarCoder](https://huggingface.co/bigcode/starcoder), [StarChat](https://huggingface.co/HuggingFaceH4/starchat-alpha) | [StarCoder: A State-of-the-Art LLM for Code](https://huggingface.co/blog/starcoder) | 1.1B - 16B | 8K tokens | [OpenRAIL-M v1](https://huggingface.co/spaces/bigcode/bigcode-model-license-agreement) | [HuggingFace](https://huggingface.co/bigcode/starcoder) |
| CodeGen2 / CodeGen2.5 | Salesforce | 2023/04-07 | [CodeGen2](https://github.com/salesforce/CodeGen2), [CodeGen2.5](https://huggingface.co/Salesforce/codegen25-7b-multi) | [CodeGen2: Lessons for Training LLMs on Programming and Natural Languages](https://arxiv.org/abs/2305.02309) | 1B - 16B | 2K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/Salesforce/codegen25-7b-multi) |
| CodeT5+ | Salesforce | 2023/05 | [CodeT5+](https://github.com/salesforce/CodeT5/tree/main/CodeT5+) | [CodeT5+: Open Code Large Language Models for Code Understanding and Generation](https://arxiv.org/abs/2305.07922) | 0.22B - 16B | 512 tokens | BSD-3-Clause | [GitHub](https://github.com/salesforce/CodeT5/tree/main/CodeT5+) |
| Replit Code | Replit | 2023/05 | [replit-code-v1-3b](https://huggingface.co/replit/replit-code-v1-3b) | [Training a SOTA Code LLM in 1 week](https://www.latent.space/p/reza-shabani) | 2.7B | Infinity (ALiBi) | CC BY-SA-4.0 | [HuggingFace](https://huggingface.co/replit/replit-code-v1-3b) |
| SantaCoder | BigCode | 2023/01 | [SantaCoder](https://huggingface.co/bigcode/santacoder) | [SantaCoder: don't reach for the stars!](https://arxiv.org/abs/2301.03988) | 1.1B | 2K tokens | [OpenRAIL-M v1](https://huggingface.co/spaces/bigcode/bigcode-model-license-agreement) | [HuggingFace](https://huggingface.co/bigcode/santacoder) |
| DeciCoder | Deci AI | 2023/08 | [DeciCoder-1B](https://huggingface.co/Deci/DeciCoder-1b) | [Introducing DeciCoder: The New Gold Standard in Efficient and Accurate Code Generation](https://deci.ai/blog/decicoder-efficient-and-accurate-code-generation-llm/) | 1.1B | 2K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/spaces/Deci/DeciCoder-Demo) |
| **Additional historical models** |
| T5 / Flan-T5 | Google | 2019/10 | [T5 & Flan-T5](https://github.com/google-research/t5x/blob/main/docs/models.md#flan-t5-checkpoints) | [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://github.com/google-research/text-to-text-transfer-transformer) | 0.06B - 11B | 512 tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/google/flan-t5-xxl) |
| UL2 / Flan-UL2 | Google | 2022/10 | [UL2 & Flan-UL2](https://github.com/google-research/google-research/tree/master/ul2#checkpoints) | [UL2 20B: An Open Source Unified Language Learner](https://ai.googleblog.com/2022/10/ul2-20b-open-source-unified-language.html) | 20B | 512-2K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/google/flan-ul2) |
| InstructGPT | OpenAI | 2022/03 | [API Access](https://openai.com/blog/instruction-following/) | [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) | 1.3B - 175B | 2K tokens | Proprietary | [OpenAI API] |
| ChatGPT | OpenAI | 2022/11 | [API Access](https://openai.com/blog/chatgpt/) | [ChatGPT: Optimizing Language Models for Dialogue](https://openai.com/blog/chatgpt/) | Undisclosed | 4K tokens | Proprietary | [ChatGPT](https://chat.openai.com/) |
| Pythia | EleutherAI | 2023/04 | [Pythia 70M - 12B](https://github.com/EleutherAI/pythia) | [Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling](https://arxiv.org/abs/2304.01373) | 0.07B - 12B | 2K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/EleutherAI/pythia-12b) |
| Dolly | Databricks | 2023/04 | [dolly-v2-12b](https://huggingface.co/databricks/dolly-v2-12b) | [Free Dolly: Introducing the World's First Truly Open Instruction-Tuned LLM](https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm) | 3B, 7B, 12B | 2K tokens | MIT | [HuggingFace](https://huggingface.co/databricks/dolly-v2-12b) |
| RedPajama-INCITE | Together | 2023/05 | [RedPajama-INCITE](https://huggingface.co/togethercomputer) | [Releasing 3B and 7B RedPajama-INCITE family of models](https://www.together.xyz/blog/redpajama-models-v1) | 3B - 7B | 2K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/togethercomputer/RedPajama-INCITE-Instruct-7B-v0.1) |
| Falcon | TII | 2023/05 | [Falcon-180B](https://huggingface.co/tiiuae/falcon-180B), [Falcon-40B](https://huggingface.co/tiiuae/falcon-40b), [Falcon-7B](https://huggingface.co/tiiuae/falcon-7b) | [The RefinedWeb Dataset for Falcon LLM](https://arxiv.org/abs/2306.01116) | 7B, 40B, 180B | 2K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/tiiuae/falcon-7b) |
| MPT Family | MosaicML | 2023/05-06 | [MPT-7B](https://huggingface.co/mosaicml/mpt-7b), [MPT-30B](https://huggingface.co/mosaicml/mpt-30b) | [Introducing MPT-7B](https://www.mosaicml.com/blog/mpt-7b) | 7B, 30B | 2K-8K tokens | Apache 2.0 | [MosaicML](https://www.mosaicml.com/) |
| OpenLLaMA | OpenLM Research | 2023/05 | [OpenLLaMA Models](https://huggingface.co/openlm-research) | [OpenLLaMA: An Open Reproduction of LLaMA](https://github.com/openlm-research/open_llama) | 3B, 7B, 13B | 2K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/openlm-research/open_llama_7b) |
| h2oGPT | H2O.ai | 2023/05 | [h2oGPT](https://github.com/h2oai/h2ogpt) | [Building the World's Best Open-Source Large Language Model](https://h2o.ai/blog/building-the-worlds-best-open-source-large-language-model-h2o-ais-journey/) | 12B - 20B | 256-2K tokens | Apache 2.0 | [h2oGPT](https://gpt.h2o.ai/) |
| FastChat-T5 | LMSYS | 2023/04 | [fastchat-t5-3b-v1.0](https://huggingface.co/lmsys/fastchat-t5-3b-v1.0) | [FastChat-T5: Compact and Commercial-friendly Chatbot](https://twitter.com/lmsysorg/status/1652037026705985537) | 3B | 512 tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/lmsys/fastchat-t5-3b-v1.0) |
| StableLM | Stability AI | 2023/04 | [StableLM-Alpha](https://github.com/Stability-AI/StableLM) | [Stability AI Launches StableLM Suite](https://stability.ai/blog/stability-ai-launches-the-first-of-its-stablelm-suite-of-language-models) | 3B - 65B | 4K tokens | CC BY-SA-4.0 | [HuggingFace](https://huggingface.co/stabilityai/stablelm-base-alpha-7b) |
| Koala | UC Berkeley | 2023/04 | [Koala](https://bair.berkeley.edu/blog/2023/04/03/koala/) | [Koala: A Dialogue Model for Academic Research](https://bair.berkeley.edu/blog/2023/04/03/koala/) | 13B | 4K tokens | Custom | [BAIR](https://bair.berkeley.edu/blog/2023/04/03/koala/) |
| OpenHermes | Nous Research | 2023/09 | [OpenHermes-7B](https://huggingface.co/teknium/OpenHermes-7B), [OpenHermes-13B](https://huggingface.co/teknium/OpenHermes-13B) | [Nous Research OpenHermes](https://nousresearch.com/) | 7B, 13B | 4K tokens | MIT | [HuggingFace](https://huggingface.co/teknium/OpenHermes-13B) |
| SOLAR | Upstage | 2023/12 | [Solar-10.7B](https://huggingface.co/upstage/SOLAR-10.7B-v1.0) | [SOLAR 10.7B: Scaling Large Language Models with Simple yet Effective Depth Up-scaling](https://arxiv.org/abs/2312.15166) | 10.7B | 4K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/upstage/SOLAR-10.7B-v1.0) |
| Phi-2 | Microsoft | 2023/12 | [phi-2](https://huggingface.co/microsoft/phi-2) | [Phi-2: The surprising power of small language models](https://www.microsoft.com/en-us/research/blog/phi-2-the-surprising-power-of-small-language-models/) | 2.7B | 2K tokens | MIT | [HuggingFace](https://huggingface.co/microsoft/phi-2) |
| OpenLM | MLFoundations | 2023/09 | [OpenLM 1B](https://huggingface.co/mlfoundations/open_lm_1B), [OpenLM 7B](https://huggingface.co/mlfoundations/open_lm_7B_1.25T) | [Open LM: a minimal but performative language modeling repository](https://github.com/mlfoundations/open_lm) | 1B, 7B | 2K tokens | MIT | [HuggingFace](https://huggingface.co/mlfoundations/open_lm_7B_1.25T) |
| RWKV | BlinkDL | 2021/08 | [RWKV Models](https://github.com/BlinkDL/RWKV-LM) | [The RWKV Language Model](https://github.com/BlinkDL/RWKV-LM) | 0.1B - 14B | Infinite (RNN) | Apache 2.0 | [HuggingFace](https://huggingface.co/BlinkDL/rwkv-4-world-7b) |
| DLite | AI Squared | 2023/05 | [dlite-v2-1_5b](https://huggingface.co/aisquared/dlite-v2-1_5b) | [Announcing DLite V2: Lightweight, Open LLMs](https://medium.com/ai-squared/announcing-dlite-v2-lightweight-open-llms-that-can-run-anywhere-a852e5978c6e) | 0.124B - 1.5B | 1K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/aisquared/dlite-v2-1_5b) |
| Open Assistant | LAION | 2023/03 | [OA-Pythia-12B](https://huggingface.co/OpenAssistant/pythia-12b-sft-v8-7k-steps) | [Democratizing Large Language Model Alignment](https://arxiv.org/abs/2304.07327) | 12B | 2K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/OpenAssistant/pythia-12b-sft-v8-7k-steps) |
| Cerebras-GPT | Cerebras | 2023/03 | [Cerebras-GPT](https://huggingface.co/cerebras) | [Cerebras-GPT: A Family of Open, Compute-efficient, Large Language Models](https://arxiv.org/abs/2304.03208) | 0.111B - 13B | 2K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/cerebras/Cerebras-GPT-13B) |
| XGen | Salesforce | 2023/06 | [XGen-7B-8K-Base](https://huggingface.co/Salesforce/xgen-7b-8k-base) | [Long Sequence Modeling with XGen](https://blog.salesforceairesearch.com/xgen/) | 7B | 8K tokens | Apache 2.0 | [HuggingFace](https://huggingface.co/Salesforce/xgen-7b-8k-base) |

## Key developments by year

### 2022: Foundation era
- **ChatGPT** brought conversational LLMs to a mass audience.
- **InstructGPT** introduced instruction following with human feedback.
- Large proprietary models dominated (GPT-3, PaLM, Chinchilla).

### 2023: Open-weight models arrive
- **LLaMA** started a wave of open-weight releases.
- **Claude** was released, trained with Constitutional AI.
- Code-specialized models emerged (Code Llama, StarCoder), and smaller efficient models followed (Phi, Mistral).
- **ChatGPT plugins** (March 2023) were an early consumer form of tool use, later superseded by custom GPTs and the GPT Store.

### 2024: Multimodality and reasoning
- **GPT-4o** (May) combined text, vision and audio; **o1** (September) introduced models that reason at length before answering.
- **Claude 3** (March), **Claude 3.5 Sonnet** (June) and an upgraded Claude 3.5 Sonnet (October).
- **Gemini 1.5 Pro** offered context windows of up to two million tokens; **Gemini 2.0 Flash** followed in December.
- **Llama 3**, **Llama 3.1** (including a 405B model), **Llama 3.2** and **Llama 3.3**.
- **Phi-3**, **Gemma 2**, **IBM Granite 3.0** and **Cohere Command R / R+**.
- The **Model Context Protocol (MCP)** was introduced by Anthropic in November 2024.

### 2025: Reasoning models and agents
- **DeepSeek-R1** showed that large-scale reinforcement learning can elicit long chains of reasoning in an open-weight model.
- **Claude 3.7 Sonnet** and the preview of **Claude Code** (February); **Claude 4** (May); **Claude Opus 4.5**.
- **o3** and **o4-mini** (April); **GPT-5** (7 August), which combined a fast model, a deeper reasoning model and a router; **gpt-oss** open-weight reasoning models (August).
- **Gemini 2.5** and **Gemini 3 Pro**; **Llama 4** with a mixture-of-experts architecture; **Qwen 3** hybrid reasoning models; **Grok 3**.
- Agentic products: **Codex** (May), **ChatGPT agent** (July) and **Antigravity** (November).
- MCP was adopted across vendors and donated to the Agentic AI Foundation under the Linux Foundation (December).

### 2026: Frontier systems with oversight features (to 15 December)
- **Qwen3.5** (February), followed by **Qwen3.8**, both open-weight, and the API-only **Qwen4-Max** (November).
- **GPT-5.4** (March) extended context windows to about one million tokens.
- **DeepSeek-V4** (April), open-weight, followed by **DeepSeek-V4.1-Flash**.
- **Antigravity 2.0** (May).
- OpenAI's Assistants API was shut down (August) in favor of the Responses API and Agents SDK.
- **GPT-6** (tiers Astra, Sol, Terra and Luna), **Claude Opus 5.5** and **Gemini 4** (September); **Claude Fable 5.2** and **Mythos 5.2** (November).
- **Cursor** became part of SpaceX (August) and was renamed **Grok Build** (November).

### Trends
1. **Reasoning models and test-time compute.** Models reason at length before answering, with selectable effort.
2. **Large context windows.** Context windows of about one million tokens are common among frontier models.
3. **Mixture-of-experts architectures.** Only a subset of parameters is active per token.
4. **Open-weight reasoning models.** DeepSeek-R1, Qwen and gpt-oss made reasoning models available for local deployment.
5. **Tool use and standard protocols.** Function calling and MCP are the main mechanisms through which LLMs act on external systems.
6. **Agentic systems with guardrails.** Approval gates, sandboxing, budgets, reviewable artifacts and monitoring accompany longer autonomous operation.

## Model organization summary

### By organization

**Proprietary (API or product):**
- **OpenAI**: GPT-6 family (Astra, Sol, Terra, Luna), GPT-5, GPT-4o, GPT-4, o1, o3, o4-mini, ChatGPT, InstructGPT
- **Anthropic**: Claude Opus 5.5, Claude Fable 5.2 and Mythos 5.2, Claude 4, Claude 3.x
- **Google/DeepMind**: Gemini 4, Gemini 3, Gemini 2.x, Gemini 1.5, PaLM 2, Bard, Chinchilla, Sparrow, Gopher, GLaM, Minerva
- **Alibaba**: Qwen4-Max
- **xAI**: Grok 3, Grok 3 Mini
- **AI21 Labs**: Jurassic-1, Jurassic-2

**Open-weight (licences vary; see the table):**
- **Meta**: Llama 4, Llama 3.x, Llama 2, OPT, Code Llama, Galactica
- **Alibaba**: Qwen3.8, Qwen3.5, Qwen 3, Qwen 2.5, QwQ-32B
- **DeepSeek**: DeepSeek-V4.1-Flash, DeepSeek-V4, DeepSeek-R1, DeepSeek-V3
- **OpenAI**: gpt-oss-120b and -20b
- **Mistral AI**: Mistral 7B, Mistral Large 2 (some Mistral models are API-only)
- **Microsoft**: Phi-3 family, Phi-2
- **IBM**: Granite 3.0, Granite 3.1
- **Google**: Gemma 2, T5, UL2
- **Cohere**: Command R, Command R+ (non-commercial licence)
- **TII**: Falcon
- **BigScience**: BLOOM
- **EleutherAI**: GPT-J, GPT-NeoX, Pythia
- **BigCode**: StarCoder, StarChat, SantaCoder
- **Salesforce**: CodeGen2, CodeT5+, XGen
- **Upstage**: SOLAR

**Academic and community:**
- **LMSYS**: Vicuna, FastChat-T5
- **Stanford**: Alpaca
- **UC Berkeley**: Koala
- **LAION**: Open Assistant
- **OpenLM Research**: OpenLLaMA
- **MLFoundations**: OpenLM

**Other companies:**
- **Yandex**: YaLM
- **Replit**: Replit Code
- **H2O.ai**: h2oGPT
- **Databricks**: Dolly
- **Together**: RedPajama-INCITE
- **MosaicML**: MPT family
- **Stability AI**: StableLM
- **Nous Research**: OpenHermes
- **Cerebras**: Cerebras-GPT
- **Deci AI**: DeciCoder
- **AI Squared**: DLite
- **BlinkDL**: RWKV

### By system type

**Reasoning models:** OpenAI o1, o3, o4-mini, GPT-5 and GPT-6; DeepSeek-R1 and DeepSeek-V4; Alibaba QwQ-32B and Qwen 3 and later; Google Gemini 2.5 and later; Anthropic Claude with extended or adaptive thinking; OpenAI gpt-oss.

**Assistants:** ChatGPT, Claude, the Gemini app, Microsoft Copilot and Perplexity (compared in Table 7 of the paper).

**Agentic platforms built on LLMs:** Codex, Claude Code, Antigravity, ChatGPT agent, and Grok Build (formerly Cursor).

**Code-specialized models:** Code Llama, StarCoder, SantaCoder, CodeGen2, CodeT5+, Replit Code, DeciCoder.

**Small and efficient models:** Phi-3 family, Phi-2, Gemma 2, DLite, SOLAR.

## Repository contents

| Folder | Contents |
|---|---|
| `Images/` | Figures from the paper (`Fig1`-`Fig4`, graphical abstract) and figures from earlier versions |
| `Supplementary/` | Supplementary File S1: benchmark provenance records |
| `Papers/` | Selected model papers |
| `Codes/`, `Prompts/` | Example code and prompt screenshots from the first version of the survey |

Contributions are welcome: open an issue or a pull request with a primary source for any model, date or number you add or correct.

## Citation

If you find our survey useful for your research, please cite the preprint. We will add the journal reference when the revised article is published.

```bibtex
@article{hadi2024large,
  title={Large language models: a comprehensive survey of its applications, challenges, limitations, and future prospects},
  author={Hadi, Muhammad Usman and Al Tashi, Qasem and Shah, Abbas and Qureshi, Rizwan and Muneer, Amgad and Irfan, Muhammad and Zafar, Anas and Shaikh, Muhammad Bilal and Akhtar, Naveed and Wu, Jia and others},
  journal={Authorea Preprints},
  year={2024},
  publisher={Authorea}
}
```

---

*Last updated: December 2026 (evidence cutoff 15 December 2026)*
