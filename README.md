### Biyong Liu (刘必勇 / `liubiyongge`)

**Systems Engineer bridging Distributed Storage Engines & LLM Inference Systems.**  
系统工程师：从分布式数据库存储内核（OceanBase / LSM-Tree / ZNS SSD）走向大模型推理引擎、GPU 算子与自进化推理系统（SGLang / Triton / CUDA）。

Modern LLM serving is increasingly bounded by two systems walls: the **Memory / KV-Cache / Storage Wall** and the **Verification Cost Wall** in automated kernel and engine optimization. My work sits at this intersection—applying low-level storage, caching, and distributed systems discipline to high-throughput inference engines and GPU kernels.

---

### Focus Areas

- **LLM Serving & KV-Cache Systems:** Prefix caching & eviction (`SGLang` RadixCache / HiCache), Prefill-Decode disaggregation, Pipeline/Expert/Context Parallelism (PP / EP / TP / PCP / DCP), MLA attention backends, CUDA Graph capture.
- **GPU Kernels & Automated Optimization:** OpenAI Triton & CUDA kernel fusion, Nsight Compute Roofline / Warp Stall / HBM bandwidth analysis, verification-driven self-evolving inference engines & kernel harnesses (`FlashInfer-Bench`).
- **Distributed Storage & Database Internals:** LSM-tree compaction & ZNS SSD GC co-design, distributed database bulk/direct load storage pipelines, RDMA networking, Raft consensus.

---

### Selected Open-Source & Proof of Work

- **[sgl-project/sglang#18843](https://github.com/sgl-project/sglang/pull/18843)** *(Merged)* — Implemented **SLRU eviction policy** and fixed a `RadixCache` `hit_count` bug in SGLang, bringing storage/cache eviction mechanics to LLM KV-cache serving under RAG and batch-scan workloads. Also authored fused OpenAI Triton kernels (`RMSNorm + interleaved RoPE`) for SGLang-Diffusion DiT models.
- **[oceanbase/oceanbase](https://github.com/oceanbase/oceanbase/commits?author=liubiyongge)** *(34 merged production C++ commits)* — Core contributor to OceanBase's Direct Load & Incremental Direct Load storage engine (`ObDirectLoad*`, `ObTableLoad*`, `delete_insert_engine`, heap table local unique index support, CLOG macro block tooling, storage GC & concurrency fixes).
- **[liubiyongge/Triton-Tutorial](https://github.com/liubiyongge/Triton-Tutorial)** — Open-source, bilingual (EN/CN) interactive GPU programming & LeetCode-style practice platform for OpenAI Triton (Vue + Monaco Editor + FastAPI sandboxed GPU execution).
- **[liubiyongge/BlockDB](https://github.com/liubiyongge/BlockDB)** & **[eraft-io/eraft#158](https://github.com/eraft-io/eraft/pull/158)** — Block-grained LSM-tree compaction engine with YCSB support; contributor & org member in `eraft-io` (C++20 CI & storage utilities).

---

### Selected Publications

- **LifetimeKV: Narrowing the Lifetime Gap of SSTs in LSMT-Based KV Stores for ZNS SSDs** — *Biyong Liu* (1st Author), Yuan Xia, Xueliang Wei, Wei Tong. **IEEE ICCD 2023** (CCF-B). [[DOI](https://doi.org/10.1109/iccd58817.2023.00053)] — Reduced ZNS GC data migration by 71% and increased throughput by 108% vs. RocksDB.
- **ZNSKV: Reducing Data Migration in LSMT-Based KV Stores on ZNS SSDs** — Denghui Wu, *Biyong Liu* (2nd Author), Wei Zhao, Wei Tong. **IEEE ICCD 2022** (CCF-B). [[DOI](https://doi.org/10.1109/iccd56317.2022.00067)] — Reduced write amplification by 34%, boosted throughput by 32%, and improved space utilization by 1.7x.

*(M.S. in Computer Architecture, HUST WNLO Data Storage and Application Lab, 2024; B.E. in Network Engineering, Rank #1, Nanchang University, 2021; ASC19 Student Supercomputer Challenge 2nd Prize.)*

---

### Technical Writing

I write deep-dive systems notes on GPU performance engineering and distributed LLM inference on Zhihu (**[悟悠](https://www.zhihu.com/people/liu-bi-yong-84)**, 28 original articles) and on my personal site (**[liubiyongge.github.io](https://liubiyongge.github.io)**):

- **GPU Kernel & Nsight Compute Series (12 parts):** Roofline modeling, theoretical vs. measured HBM traffic, execution-time data budgeting, `silu_and_mul` & `RMSNorm` profiling, locating `Long Scoreboard` stalls to instructions, Warp Stalls, Occupancy & ILP latency hiding, coalesced memory & shared-memory transpose.
- **SGLang & Distributed Serving Series (14 parts):** CUDA Graph in Prefill/Decode, DP/TP/PP/EP/PCP/DCP sharding taxonomy, MLA explicit KV reconstruction vs. implicit Q absorption, Prefill PP scheduling & Skip-Softmax TTFT optimization, MoE runner/A2A backend selection, and PD-disaggregated Decode resource allocation.

---

### Connect

Always open to exchanging notes with engineers and researchers working on **SGLang / LLM serving, KV-cache storage tiering, Triton/CUDA kernels, or verification-driven self-evolving inference systems**.

- Website: [liubiyongge.github.io](https://liubiyongge.github.io)
- X (Twitter): [@liubiyongge](https://x.com/liubiyongge)
- Zhihu: [悟悠 (liu-bi-yong-84)](https://www.zhihu.com/people/liu-bi-yong-84)
- Email: `liubiyongge@163.com`
