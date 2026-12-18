"""Minimal request identity for sandbox ownership and role checks.

Development bridge only. Production must place verified identity in front of the
API and disable dev auth. No client-supplied role values are trusted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated

from fastapi import Depends, Header

from app.core.config import Settings, get_settings
from app.core.errors import AuthenticationError, ForbiddenError

ROLE_ADMIN = "admin"
ROLE_CURATOR = "curator"
ROLE_AUDITOR = "auditor"


@dataclass(frozen=True)
class Principal:
    user_id: str
    roles: frozenset[str] = field(default_factory=frozenset)

    def has_role(self, role: str) -> bool:
        return role in self.roles


def _split_ids(raw: str) -> set[str]:
    return {part.strip() for part in raw.split(",") if part.strip()}


def resolve_roles(*, user_id: str, settings: Settings) -> frozenset[str]:
    # Dev-only server-side role mapping. Unknown identities get no roles.
    if settings.is_production or not settings.dev_auth_enabled:
        return frozenset()
    roles: set[str] = set()
    if user_id in _split_ids(settings.dev_admin_user_ids):
        roles.add(ROLE_ADMIN)
    if user_id in _split_ids(settings.dev_curator_user_ids):
        roles.add(ROLE_CURATOR)
    if user_id in _split_ids(settings.dev_auditor_user_ids):
        roles.add(ROLE_AUDITOR)
    return frozenset(roles)


async def get_principal(
    settings: Annotated[Settings, Depends(get_settings)],
    x_user_id: Annotated[str | None, Header(alias="X-User-ID")] = None,
) -> Principal:
    raw = (x_user_id or "").strip()
    if raw:
        if len(raw) > 255:
            raise AuthenticationError("The authenticated user identifier is invalid.")
        user_id = raw
    elif settings.auth_required:
        raise AuthenticationError("Authentication is required for this endpoint.")
    else:
        user_id = settings.default_user_id
    return Principal(user_id=user_id, roles=resolve_roles(user_id=user_id, settings=settings))


def require_any_role(*roles: str):
    allowed = frozenset(roles)

    async def _dep(
        principal: Annotated[Principal, Depends(get_principal)],
    ) -> Principal:
        if not allowed:
            return principal
        if not (principal.roles & allowed):
            raise ForbiddenError("You do not have permission to access this resource.")
        return principal

    return _dep
