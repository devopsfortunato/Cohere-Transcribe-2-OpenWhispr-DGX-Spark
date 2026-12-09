# Credits

This repository is a self-contained serving recipe, OpenWhispr integration toolkit, and verification harness. Almost everything that makes it work was built by others. Its own work is licensed under the Apache License, Version 2.0 ([`LICENSE`](LICENSE)).

## Model

- **[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)** and **[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)** by Cohere and Cohere Labs: the 450M (Nano) and 2.0B open-weight speech recognition models (14 languages, language detection, `clean` and `verbatim` transcripts, native 10 ms word timestamps). Apache-2.0.
- **[`handy-computer/transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp)** and **[`handy-computer/cohere-transcribe-2.0-gguf`](https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf)**: native C++/CUDA/Metal GGUF runtime and reference BF16 GGUF used to build and benchmark the selective mixed-precision and standard quantizations in [`devopsfortunato/cohere-transcribe-2.0-GGUF`](https://huggingface.co/devopsfortunato/cohere-transcribe-2.0-GGUF).
- **[Hugging Face `transformers`](https://github.com/huggingface/transformers)**: the native `CohereAsrV2ForConditionalGeneration` implementation, the processor (`apply_transcription_request`, `align_word_timestamps`) and the audio utilities used by the server. Apache-2.0.

## Client

- **[OpenWhispr](https://github.com/OpenWhispr/openwhispr)** by the OpenWhispr contributors: the desktop voice dictation, live meeting note recording (with local AEC and speaker separation), local semantic search (MiniLM + Qdrant), and CLI bridge application.

## Optional Integrations

- **[LiteLLM](https://github.com/BerriAI/litellm)**: optional OpenAI-compatible gateway; an example entry for `cohere-transcribe-2-nano` is in `litellm/cohere-transcribe-entry.yaml`.
- Any OpenAI-compatible local LLM server for note generation, such as [Ollama](https://ollama.com), [vLLM](https://github.com/vllm-project/vllm), [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`), or [LM Studio](https://lmstudio.ai).

## Runtime & Container

- **NVIDIA**: the [PyTorch container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch) (`nvcr.io/nvidia/pytorch:26.07-py3`) the image is based on.
- **Hugging Face `transformers`**, **FastAPI**, **Uvicorn**, **FFmpeg**, and **libsndfile**: audio decoding, batching, and HTTP serving inside the container.
