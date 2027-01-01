"""ORM model registry ensuring Alembic and Base.metadata discover every table."""

from app.models.agent import Agent, AgentConfiguration, Tool, ToolExecutionLog
from app.models.conversation import Conversation, ConversationMessage
from app.models.crm import Appointment, CrmContact
from app.models.entitlements import (
    ApiKeyAccessLog,
    EntitlementAssignment,
    FeaturePermission,
    SubscriptionPlan,
    SystemSetting,
    UsageAggregate,
    UsageEvent,
)
from app.models.identity import (
    Organization,
    OrganizationMember,
    Permission,
    Role,
    User,
    UserInvitation,
    UserSession,
)
from app.models.knowledge import Document, DocumentChunk, KnowledgeBase
from app.models.platform import (
    ApiKey,
    AuditLog,
    Integration,
    Payment,
    ProviderConfiguration,
    Subscription,
)
from app.models.telecalling import CallCampaign, CallContact, CallRecord, CallSummary
from app.models.uptime import (
    Incident,
    IncidentUpdate,
    MonitoredService,
    MonitoringResult,
    NotificationChannel,
    NotificationDelivery,
    StatusPage,
)
from app.models.voice_bridge import BusinessProfile

__all__ = [
    "Agent",
    "AgentConfiguration",
    "ApiKey",
    "ApiKeyAccessLog",
    "Appointment",
    "AuditLog",
    "BusinessProfile",
    "CallCampaign",
    "CallContact",
    "CallRecord",
    "CallSummary",
    "Conversation",
    "ConversationMessage",
    "CrmContact",
    "Document",
    "DocumentChunk",
    "EntitlementAssignment",
    "FeaturePermission",
    "Incident",
    "IncidentUpdate",
    "Integration",
    "KnowledgeBase",
    "MonitoredService",
    "MonitoringResult",
    "NotificationChannel",
    "NotificationDelivery",
    "Organization",
    "OrganizationMember",
    "Payment",
    "Permission",
    "ProviderConfiguration",
    "Role",
    "StatusPage",
    "Subscription",
    "SubscriptionPlan",
    "SystemSetting",
    "Tool",
    "ToolExecutionLog",
    "UsageAggregate",
    "UsageEvent",
    "User",
    "UserInvitation",
    "UserSession",
]
