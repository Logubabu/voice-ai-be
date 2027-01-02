"""Application constants shared across Mithra Voice AI backend."""

from enum import StrEnum


class UserRole(StrEnum):
    """Supported SaaS roles."""

    SUPER_ADMIN = "super_admin"
    ADMIN = "admin"
    CLIENT = "client"
    USER = "user"


ROLE_HIERARCHY: dict[str, int] = {
    UserRole.USER: 1,
    UserRole.CLIENT: 2,
    UserRole.ADMIN: 3,
    UserRole.SUPER_ADMIN: 4,
}


class ConversationStatus(StrEnum):
    """Lifecycle status for a voice or chat conversation."""

    ACTIVE = "active"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class DocumentStatus(StrEnum):
    """Lifecycle status for knowledge-base document ingestion."""

    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class ToolType(StrEnum):
    """Supported agent tool types."""

    KNOWLEDGE_SEARCH = "knowledge_search"
    WEB_SEARCH = "web_search"
    DOCUMENT_SEARCH = "document_search"
    REST_API = "rest_api"
    RESTRICTED_DB_QUERY = "restricted_db_query"
    CUSTOM_FUNCTION = "custom_function"


class PaymentProviderName(StrEnum):
    """Supported optional payment gateways."""

    RAZORPAY = "razorpay"
    STRIPE = "stripe"


class LLMProviderName(StrEnum):
    """Supported LLM providers."""

    OLLAMA = "ollama"
    OPENAI = "openai"
    GEMINI = "gemini"
    GROQ = "groq"
    CEREBRAS = "cerebras"
    HUGGINGFACE = "huggingface"
    OPENROUTER = "openrouter"
    OPENAI_COMPATIBLE = "openai_compatible"


class STTProviderName(StrEnum):
    """Supported STT providers."""

    FASTER_WHISPER = "faster_whisper"
    TINY_ASR = "tiny_asr"
    WHISPER_CPP = "whisper_cpp"
    SHERPA_ONNX = "sherpa_onnx"
    VOSK = "vosk"
    MOONSHINE = "moonshine"
    QWEN3_ASR = "qwen3_asr"
    OPENAI = "openai"
    DEEPGRAM = "deepgram"
    SARVAM = "sarvam"
    GROQ = "groq"


class TTSProviderName(StrEnum):
    """Supported TTS providers."""

    PIPER = "piper"
    OMNI_VOICE = "omni_voice"
    QWEN3_TTS = "qwen3_tts"
    CHATTERBOX = "chatterbox"
    KOKORO_82M = "kokoro_82m"
    COSYVOICE_3 = "cosyvoice_3"
    POCKET_TTS = "pocket_tts"
    FS_TTS = "fs_tts"
    ELEVENLABS = "elevenlabs"
    OPENAI = "openai"
    SARVAM = "sarvam"
    CARTESIA = "cartesia"


class FeatureCode(StrEnum):
    """Individually assignable platform feature permissions."""

    TELECALLING = "telecalling"
    TELECALLING_INCOMING = "telecalling.incoming"
    TELECALLING_OUTGOING = "telecalling.outgoing"
    VOICE_TO_TEXT = "voice_to_text"
    EMBEDDING = "embedding"
    LLM_TEXT = "llm.text"
    LLM_RESPONSE = "llm.response"
    RAG_RETRIEVAL = "rag.retrieval"
    TEXT_TO_VOICE = "text_to_voice"
    VOICE_BRIDGE = "voice_bridge"
    CRM = "crm"
    APPOINTMENTS = "appointments"
    UPTIME_WEBSITE = "uptime.website"
    UPTIME_API = "uptime.api"


ALL_FEATURE_CODES: tuple[str, ...] = tuple(f.value for f in FeatureCode)


class UsageCategory(StrEnum):
    """Independent usage metering & subscription categories (embedding & LLM separated)."""

    TELECALLING = "telecalling"
    VOICE_TO_TEXT = "voice_to_text"
    EMBEDDING = "embedding"
    LLM = "llm"
    TEXT_TO_VOICE = "text_to_voice"


class EntitlementStatus(StrEnum):
    """Lifecycle status for API keys, entitlements, and subscriptions."""

    ACTIVE = "active"
    PENDING = "pending"
    TRIAL = "trial"
    EXPIRED = "expired"
    SUSPENDED = "suspended"
    REVOKED = "revoked"
    EXHAUSTED = "exhausted"


class PlanType(StrEnum):
    """Subscription plan tiers."""

    FREE = "free"
    TRIAL = "trial"
    CUSTOM = "custom"
    PAID = "paid"


class BillingCycle(StrEnum):
    """Subscription billing/reset cycles."""

    MONTHLY = "monthly"
    ANNUAL = "annual"
    CUSTOM = "custom"


class SearchProviderName(StrEnum):
    """Supported web search providers."""

    SEARXNG = "searxng"
    DISABLED = "disabled"


class EmbeddingProviderName(StrEnum):
    """Supported embedding providers."""

    LOCAL = "local"
    OPENAI = "openai"


PAID_LLM_PROVIDERS: frozenset[str] = frozenset(
    {
        LLMProviderName.OPENAI,
        LLMProviderName.GEMINI,
        LLMProviderName.GROQ,
        LLMProviderName.CEREBRAS,
        LLMProviderName.HUGGINGFACE,
        LLMProviderName.OPENROUTER,
    }
)
PAID_STT_PROVIDERS: frozenset[str] = frozenset(
    {STTProviderName.OPENAI, STTProviderName.DEEPGRAM, STTProviderName.SARVAM, STTProviderName.GROQ}
)
PAID_TTS_PROVIDERS: frozenset[str] = frozenset(
    {
        TTSProviderName.ELEVENLABS,
        TTSProviderName.OPENAI,
        TTSProviderName.SARVAM,
        TTSProviderName.CARTESIA,
    }
)
PAID_EMBEDDING_PROVIDERS: frozenset[str] = frozenset({EmbeddingProviderName.OPENAI})

ALLOWED_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".docx", ".txt", ".csv", ".xlsx", ".json", ".md", ".html"}
)

ACCESS_COOKIE_NAME = "mithra_access_token"
REFRESH_COOKIE_NAME = "mithra_refresh_token"
API_KEY_PREFIX = "mth_"
API_KEY_DISPLAY_LEN = 12
DEFAULT_PAGE_SIZE = 20
MAX_PAGE_SIZE = 100
DEFAULT_FREE_MAX_AGENTS = 25
DEFAULT_FREE_MAX_MONTHLY_MINUTES = 10_000
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
