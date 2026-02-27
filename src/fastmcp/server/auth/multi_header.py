"""Multi-header authentication: multiple identities from different headers on the same request.

Use when you need to require one token (e.g. service) and optionally another (e.g. end-user),
and expose a composite identity to tools and middleware.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from mcp.server.auth.middleware.auth_context import AuthContextMiddleware
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser as SDKAuthenticatedUser
from mcp.server.auth.provider import AccessToken
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware
from starlette.authentication import AuthCredentials, AuthenticationBackend
from starlette.requests import HTTPConnection
from starlette.routing import Route

from fastmcp.server.auth.auth import AuthProvider
from fastmcp.utilities.logging import get_logger

logger = get_logger(__name__)


@dataclass
class HeaderAuth:
    """Configuration for one header-based identity in multi-header auth."""

    header_name: str
    verifier: object  # TokenVerifier protocol: verify_token(token) -> AccessToken | None
    required: bool = True


def _extract_bearer(header_name: str, conn: HTTPConnection) -> str | None:
    key = next(
        (k for k in conn.headers if k.lower() == header_name.lower()),
        None,
    )
    if not key:
        return None
    value = conn.headers.get(key)
    if not value or not value.lower().startswith("bearer "):
        return None
    return value[7:].strip()


class MultiIdentityUser(SDKAuthenticatedUser):
    """User with multiple verified identities from different headers.

    Subclasses the SDK's AuthenticatedUser so RequireAuthMiddleware and
    AuthContextMiddleware accept it. The primary token (first in the dict)
    is used for .access_token and .scopes for backward compatibility.
    """

    def __init__(self, tokens: dict[str, AccessToken]) -> None:
        if not tokens:
            raise ValueError("MultiIdentityUser requires at least one token")
        primary = next(iter(tokens.values()))
        super().__init__(primary)
        self.tokens = tokens

    def get_token(self, name: str) -> AccessToken | None:
        return self.tokens.get(name)

    @property
    def has_token(self) -> dict[str, bool]:
        return {name: True for name in self.tokens}


class MultiHeaderAuthBackend(AuthenticationBackend):
    """Starlette backend that reads multiple headers, verifies each, and builds MultiIdentityUser."""

    def __init__(self, headers: dict[str, HeaderAuth]) -> None:
        self._headers = headers

    async def authenticate(self, conn: HTTPConnection) -> tuple[AuthCredentials, MultiIdentityUser] | None:
        tokens: dict[str, AccessToken] = {}
        for name, header_auth in self._headers.items():
            token_str = _extract_bearer(header_auth.header_name, conn)
            if token_str:
                result = await header_auth.verifier.verify_token(token_str)
                if result is None:
                    logger.debug("MultiHeaderAuthBackend: token present but invalid for %r", name)
                    return None
                if result.expires_at is not None and result.expires_at < int(time.time()):
                    logger.debug("MultiHeaderAuthBackend: token expired for %r", name)
                    return None
                tokens[name] = result
            elif header_auth.required:
                logger.debug("MultiHeaderAuthBackend: required header %r missing", name)
                return None

        if not tokens:
            return None

        user = MultiIdentityUser(tokens)
        scopes: list[str] = []
        for t in tokens.values():
            scopes.extend(getattr(t, "scopes", []) or [])
        return AuthCredentials(scopes), user


class MultiHeaderAuthProvider(AuthProvider):
    """Auth provider that verifies multiple headers and builds a MultiIdentityUser.

    Optionally delegates OAuth routes and well-known discovery to an inner
    provider (e.g. OAuthProxy) when the user token comes from OAuth.
    """

    def __init__(
        self,
        headers: dict[str, HeaderAuth],
        oauth_provider: AuthProvider | None = None,
        base_url: str | None = None,
        required_scopes: list[str] | None = None,
        **kwargs: object,
    ) -> None:
        if not headers:
            raise ValueError("MultiHeaderAuthProvider requires at least one header")
        first = next(iter(headers.values()))
        if base_url is None and hasattr(first.verifier, "base_url"):
            base_url = getattr(first.verifier, "base_url", None)
        if required_scopes is None and hasattr(first.verifier, "required_scopes"):
            required_scopes = getattr(first.verifier, "required_scopes", None)
        super().__init__(base_url=base_url, required_scopes=required_scopes or [], **kwargs)
        self._headers = headers
        self._oauth_provider = oauth_provider

    async def verify_token(self, token: str) -> AccessToken | None:
        if self._oauth_provider is not None:
            return await self._oauth_provider.verify_token(token)
        first = next(iter(self._headers.values()))
        return await first.verifier.verify_token(token)

    def get_middleware(self) -> list:
        return [
            Middleware(
                AuthenticationMiddleware,  # type: ignore[arg-type]
                backend=MultiHeaderAuthBackend(self._headers),
            ),
            Middleware(AuthContextMiddleware),  # type: ignore[arg-type]
        ]

    def get_routes(self, mcp_path: str | None = None) -> list[Route]:
        if self._oauth_provider is not None:
            return self._oauth_provider.get_routes(mcp_path)
        return []

    def get_well_known_routes(self, mcp_path: str | None = None) -> list[Route]:
        if self._oauth_provider is not None:
            return self._oauth_provider.get_well_known_routes(mcp_path)
        return []
