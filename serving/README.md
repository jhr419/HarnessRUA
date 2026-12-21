# 本地模型回接

计划提供 vLLM 和 SGLang 启动配置。先在独立环境加载微调后的 Qwen 多模态权重，启用兼容 Chat Completions 和图像输入的服务。按服务实际值设置 OPENAI_BASE_URL（含 /v1）、MODEL_NAME、OPENAI_API_KEY，运行 harness-rua --llm-backend api --check-llm。通过后按相同清单、初态和感知模式比较延迟、吞吐与原生成功率。此目录尚未提供模型或部署脚本。
