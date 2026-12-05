"""
知析 ZhiXi v3.0 — 核心配置模块（Pydantic v2 SettingsConfigDict 规范版）
"""
import os

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置（自动大小写无关映射同名环境变量）"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM Provider 选择
    llm_provider: str = Field(default="dashscope")  # dashscope | spark | maas

    # DashScope / OpenAI 兼容 LLM 配置
    openai_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("DASHSCOPE_API_KEY", "OPENAI_API_KEY"),
    )
    openai_base_url: str = Field(default="https://api.openai.com/v1")
    llm_model: str = Field(default="gpt-4-turbo")
    embedding_model: str = Field(default="text-embedding-3-small")

    # 讯飞星火 Spark 配置
    spark_api_key: str = Field(default="")
    spark_base_url: str = Field(default="https://spark-api-open.xf-yun.com/v2")
    spark_model: str = Field(default="spark-x")

    # 华为云 ModelArts Studio (MaaS) 配置
    huawei_maas_api_key: str = Field(default="")
    huawei_maas_base_url: str = Field(default="")
    huawei_maas_model: str = Field(default="")

    # 华为云 DCS Redis / OBS / OCR / SIS / 小艺云 A2A 配置
    redis_url: str = Field(default="")
    huawei_obs_ak: str = Field(default="")
    huawei_obs_sk: str = Field(default="")
    huawei_obs_endpoint: str = Field(default="")
    huawei_obs_bucket: str = Field(default="")
    huawei_ocr_project_id: str = Field(default="")
    huawei_ocr_endpoint: str = Field(default="")
    huawei_sis_project_id: str = Field(default="")
    huawei_sis_endpoint: str = Field(default="")
    harmony_agent_bearer_token: str = Field(default="")
    celia_agent_id: str = Field(default="")

    # 演示模式开关（控制是否允许 demo_session / demo_* 免登录演示）
    demo_mode_enabled: bool = Field(default=True)

    # DashScope ASR
    dashscope_base_url: str = Field(default="https://dashscope.aliyuncs.com/api/v1")
    asr_model: str = Field(default="paraformer-v2")
    asr_timeout: int = Field(default=600)
    asr_model_local: str = Field(default="paraformer-realtime-v2")
    asr_input_format: str = Field(default="pcm")

    # 应用配置
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    debug: bool = Field(default=True)

    # 数据库
    database_url: str = Field(default="sqlite+aiosqlite:///./data/bilimind.db")

    # ChromaDB
    chroma_persist_directory: str = Field(default="./data/chroma_db")

    # 知识图谱
    graph_persist_path: str = Field(default="./data/graph.json")

    # 知识抽取
    extraction_min_confidence: float = Field(default=0.3)
    tree_min_confidence: float = Field(default=0.4)
    extraction_segment_merge_seconds: float = Field(default=30.0)
    max_compile_duration: int = Field(default=36000)

    # 轻量模型
    ml_artifact_dir: str = Field(
        default="./data/models",
        validation_alias=AliasChoices("MODEL_ARTIFACT_DIR", "ML_ARTIFACT_DIR"),
    )
    evidence_ranker_model_path: str = Field(default="./data/models/evidence_ranker.json")
    organizer_classifier_model_path: str = Field(default="./data/models/organizer_classifier.json")
    evidence_ranker_enabled: bool = Field(default=True)
    organizer_classifier_enabled: bool = Field(default=True)

    # 记忆系统 (Memory System)
    memory_short_term_hours: float = Field(default=24.0)
    memory_consolidation_threshold: int = Field(default=3)
    memory_working_capacity: int = Field(default=7)
    memory_decay_base_rate: float = Field(default=0.15)
    memory_semantic_merge_threshold: float = Field(default=0.82)
    memory_conflict_threshold: float = Field(default=0.65)
    memory_ebbinghaus_enabled: bool = Field(default=True)


# 全局配置实例
settings = Settings()


def ensure_directories():
    """确保必要的目录存在"""
    dirs = [
        "data",
        settings.chroma_persist_directory,
        settings.ml_artifact_dir,
        "logs",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
