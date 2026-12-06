"""Server-side identities for isolated sessions using synthetic fixtures."""
from dataclasses import dataclass, field
from types import MappingProxyType
from uuid import uuid4


DEMO_CUSTOMERS = MappingProxyType({
    "Demo customer A · booking B001245": "C00752",
    "Demo customer B · booking B000001": "C01151",
})
DEFAULT_DEMO_CUSTOMER = next(iter(DEMO_CUSTOMERS))


@dataclass(frozen=True)
class DemoIdentity:
    profile: str
    _session_id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False)

    def __post_init__(self):
        if self.profile not in DEMO_CUSTOMERS:
            raise ValueError("Choose one of the synthetic demo profiles.")

    @property
    def customer_id(self):
        return DEMO_CUSTOMERS[self.profile]

    @property
    def owner_id(self):
        return f"{self.customer_id}:{self._session_id}"
